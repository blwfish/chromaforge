//! User-trained detectors in the session (phase 1): twelve `detector.*` commands over named
//! linear heads on the shared CLIP index.
//!
//! - A detector is trained on labelled photos whose embeddings the index already holds (`ml.index` puts them there; a
//!   photo that is not indexed is counted, never embedded here), saved by name as numbers only, and applied to a scope
//!   (folder, collection, ids) to give a ranking that is held in memory. `detector.show` puts the ranking in the grid
//!   (a transient view, `Filter.ordered_only`); `detector.commit` ("Save as Collection") is the only write to the
//!   catalog.
//! - Jobs run on a queue of their own (one worker, CPU only, no activity row of the shared queue), so neither indexing
//!   nor `ml.pause` touches them. Each job holds an `mlDetect` activity row for as long as it runs; the closure owns the
//!   row's guard. Every command drains this queue (and only this queue) after validating its parameters, so a headless
//!   caller polling `status` sees a finished job without `ml.pump`.
//! - Files: `files` (names, formats, the write protocol, trash). The pure fit and metrics are `lcc_ml::detector`.
//! - Refusals of every command but `commit` are results (`{refused: true, fault, message}`), parameter-shape errors and
//!   `commit`'s refusals are command errors: see the spec's section 5.
//!
//! Split over `ml_detect.rs` (state, jobs, `fit`/`refit`/`apply`/`status`/`discard`), `ml_detect_manage.rs` (`list`,
//! `info`, `remove`, `rename`) and `ml_detect_view.rs` (`show`, `commit`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use lcc_catalog::{Flag, PhotoId};
use lcc_ml::detector::{self as det, Frame};
use lcc_ml::{Config, Ctx, Job, JobError, Outcome, Preference, Priority, Queue};
use serde_json::{Map, Value, json};

use crate::activity::{Cancel, TaskGuard};
use crate::cmd::bad;
use crate::{AiModel, DetectorFault, DetectorWarning, EngineError, Session};

#[path = "ml_detect_files.rs"]
pub(crate) mod files;
#[path = "ml_detect_manage.rs"]
mod manage;
#[path = "ml_detect_view.rs"]
mod view;

use files::{ClassCounts, DetectorFile, FeatureSet, LabelFile};

#[cfg(test)]
pub(crate) use files::LABELS_DIR;

/// The activity row's kind and its two labels.
pub(crate) const ROW_KIND: &str = "mlDetect";
const FIT_ROW_LABEL: &str = "Training detector";
const APPLY_ROW_LABEL: &str = "Scoring with detector";
/// The only feature set of phase 1: the CLIP vector the shared index stores.
const FEATURE_SET: &str = "clip";
/// What the stored vectors' preprocessing is (the tag does not carry it): the preview edge and the develop settings.
/// A change to either makes every vector stale without the tag saying so, so a detector records it (spec 4.2).
pub(crate) const PIPELINE_VERSION: &str = "preview512-default-develop-v1";
/// `wait: true` blocks at most this long from the command's start.
const WAIT_MS: u64 = 50_000;
/// Photos one `apply` scores, and keyword writes one `commit` makes.
const MAX_SCOPE: usize = 100_000;
const MAX_KEYWORD_PHOTOS: usize = 10_000;
/// Job records kept.
const JOBS_KEPT: usize = 20;
/// Photos scored between progress updates.
const PROGRESS_EVERY: usize = 512;

/// The caps a test lowers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub max_scope: usize,
    pub max_keyword_photos: usize,
    pub wait_ms: u64,
    pub fit: det::Limits,
    pub jobs_kept: usize,
    pub max_trash_entries: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_scope: MAX_SCOPE,
            max_keyword_photos: MAX_KEYWORD_PHOTOS,
            wait_ms: WAIT_MS,
            fit: det::Limits::default(),
            jobs_kept: JOBS_KEPT,
            max_trash_entries: files::MAX_TRASH_ENTRIES,
        }
    }
}

/// Seams for outcomes real operations cannot produce (spec 5.4).
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct Seams {
    /// Fail the fit job's write at this step of the protocol.
    pub fail_write: Option<files::WriteStep>,
    /// The next job panics in its closure.
    pub panic_in_job: bool,
    /// Read `threaded` as false after the next submit.
    pub no_worker: bool,
    /// The next fit job reaches the point of no return, sets the first flag and waits for the second.
    pub ponr_gate: Option<(Arc<AtomicBool>, Arc<AtomicBool>)>,
    /// The next fit job holds in its progress callback after the first fit: sets the first flag, waits for the second.
    pub mid_fit_gate: Option<(Arc<AtomicBool>, Arc<AtomicBool>)>,
    /// The next `commit` finds the catalog refusing its batch.
    pub fail_commit: bool,
}

// ---------------------------------------------------------------------------------------------------------------
// Replies

/// How a command ends other than with its result: a command error, or a refusal (a result for every command but
/// `commit`).
pub(crate) enum Out {
    Error(EngineError),
    Refused { fault: DetectorFault, message: String, details: Option<Value> },
}

impl From<EngineError> for Out {
    fn from(e: EngineError) -> Out {
        Out::Error(e)
    }
}

pub(crate) fn refuse(fault: DetectorFault, message: impl Into<String>) -> Out {
    Out::Refused { fault, message: message.into(), details: None }
}

pub(crate) fn refuse_with(fault: DetectorFault, message: impl Into<String>, details: Value) -> Out {
    Out::Refused { fault, message: message.into(), details: Some(details) }
}

/// A result: refusals are `{refused: true, fault, message, details?}`, everything else carries `refused: false`.
pub(crate) fn finish(r: Result<Value, Out>) -> crate::Result<Value> {
    match r {
        Ok(mut v) => {
            if let Some(o) = v.as_object_mut() {
                o.insert("refused".into(), json!(false));
            }
            Ok(v)
        }
        Err(Out::Error(e)) => Err(e),
        Err(Out::Refused { fault, message, details }) => {
            let mut v = json!({"refused": true, "fault": fault.as_str(), "message": message});
            if let (Some(d), Some(o)) = (details, v.as_object_mut()) {
                o.insert("details".into(), d);
            }
            Ok(v)
        }
    }
}

/// `commit`'s ending: its refusals stay command errors carrying the typed fault.
pub(crate) fn finish_command(r: Result<Value, Out>) -> crate::Result<Value> {
    match r {
        Ok(v) => Ok(v),
        Err(Out::Error(e)) => Err(e),
        Err(Out::Refused { fault, message, .. }) => Err(EngineError::Detector { fault, message: format!("{}: {message}", fault.as_str()) }),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Parameters

/// The object `p` is (null counts as `{}`), with every key checked against `allowed`: a misspelled name is rejected.
pub(crate) fn params<'a>(p: &'a Value, cmd: &str, allowed: &[&str]) -> Result<&'a Map<String, Value>, Out> {
    static EMPTY: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new();
    let m = match p {
        Value::Null => EMPTY.get_or_init(Map::new),
        Value::Object(m) => m,
        _ => return Err(bad(cmd, "the parameters are an object").into()),
    };
    if let Some(k) = m.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(bad(cmd, format!("unknown parameter `{k}` (known: {})", allowed.join(", "))).into());
    }
    Ok(m)
}

fn opt_bool(m: &Map<String, Value>, k: &str, cmd: &str) -> Result<Option<bool>, Out> {
    match m.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(bad(cmd, format!("`{k}` is true or false")).into()),
    }
}

pub(crate) fn opt_u64(m: &Map<String, Value>, k: &str, cmd: &str) -> Result<Option<u64>, Out> {
    match m.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| bad(cmd, format!("`{k}` is a whole number, 0 or more")).into()),
    }
}

/// A number strictly between 0 and 1.
pub(crate) fn opt_unit(m: &Map<String, Value>, k: &str, cmd: &str) -> Result<Option<f64>, Out> {
    match m.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if x > 0.0 && x < 1.0 => Ok(Some(x)),
            _ => Err(bad(cmd, format!("`{k}` is a number above 0 and below 1")).into()),
        },
    }
}

pub(crate) fn req_name(m: &Map<String, Value>, k: &str, cmd: &str) -> Result<String, Out> {
    match m.get(k) {
        Some(Value::String(s)) => files::valid_name(s).map_err(|why| bad(cmd, format!("`{k}`: {why}")).into()),
        _ => Err(bad(cmd, format!("missing `{k}` (a detector name)")).into()),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// State

/// What a job hands back, typed (spec 4.7): its own failures are `Fault`, so `Outcome::Failed` means a panic and
/// nothing else.
pub(crate) enum DetectOutput {
    Fit(Box<FitDone>),
    Apply(Box<ApplyDone>),
    Fault { fault: DetectorFault, message: String, details: Option<Value> },
}

pub(crate) struct FitDone {
    pub report: Value,
    pub warnings: Vec<DetectorWarning>,
}

pub(crate) struct ApplyDone {
    pub ranked: Vec<Ranked>,
    /// Photos dropped by `excludeTrained` (`None`: not asked, or the library has no label file).
    pub excluded_trained: Option<usize>,
    /// Photos whose vector gave no finite score (counted, never ranked).
    pub unscorable: usize,
}

/// One scored photo of a held ranking.
#[derive(Clone, Debug)]
pub(crate) struct Ranked {
    pub id: PhotoId,
    pub z: f64,
    pub trained: Option<bool>,
    pub near_trained: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Fit,
    Refit,
    Apply,
}

impl Kind {
    fn as_str(self) -> &'static str {
        match self {
            Kind::Fit => "fit",
            Kind::Refit => "refit",
            Kind::Apply => "apply",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JobState {
    Waiting,
    Done,
    Failed,
    Cancelled,
}

#[derive(Default)]
pub(crate) struct Progress {
    done: AtomicU64,
    total: AtomicU64,
}

pub(crate) struct JobRecord {
    pub id: u64,
    pub kind: Kind,
    pub detector: String,
    pub key: String,
    pub state: JobState,
    started: Arc<AtomicBool>,
    progress: Arc<Progress>,
    pub counts: Value,
    pub warnings: Vec<DetectorWarning>,
    pub error: Option<(DetectorFault, String, Option<Value>)>,
    /// A fit's report, or an apply's summary (no ranking: that is held in the slot).
    pub result: Option<Value>,
    pub task_id: u64,
    cancel: Arc<AtomicBool>,
    pub library: Arc<()>,
    pub tag: String,
    pub result_replaced: bool,
    pub result_discarded: bool,
}

/// The latest finished `apply`, stamped with the library and feature tag it was made under.
pub(crate) struct HeldApply {
    pub job: u64,
    pub detector: String,
    pub library: Arc<()>,
    pub tag: String,
    pub ranked: Vec<Ranked>,
    /// The display score of every ranked photo, made once with the ranking, for the grid's badges.
    pub scores: Arc<HashMap<PhotoId, f64>>,
}

#[derive(Default)]
pub(crate) struct State {
    queue: Option<Queue<DetectOutput>>,
    next_job: u64,
    pub(crate) jobs: VecDeque<JobRecord>,
    pub(crate) apply_slot: Option<HeldApply>,
    /// The job whose report is the held fit result.
    pub(crate) fit_slot: Option<u64>,
    pub(crate) limits: Limits,
    #[cfg(test)]
    pub(crate) seams: Seams,
}

impl State {
    /// The seam's write failure for the next job (always `None` outside tests).
    fn fail_write_seam(&mut self) -> Option<files::WriteStep> {
        #[cfg(test)]
        return self.seams.fail_write.take();
        #[cfg(not(test))]
        None
    }

    pub(crate) fn record(&self, job: u64) -> Option<&JobRecord> {
        self.jobs.iter().find(|r| r.id == job)
    }

    fn record_mut(&mut self, job: u64) -> Option<&mut JobRecord> {
        self.jobs.iter_mut().find(|r| r.id == job)
    }

    /// The job that has not finished, if any (one at a time).
    pub(crate) fn in_flight(&self) -> Option<&JobRecord> {
        self.jobs.iter().find(|r| r.state == JobState::Waiting)
    }

    /// Whether a detector job is waiting or running.
    pub(crate) fn busy(&self) -> bool {
        self.in_flight().is_some()
    }

    #[cfg(test)]
    pub(crate) fn queue(&self) -> Option<&Queue<DetectOutput>> {
        self.queue.as_ref()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The session's side

impl Session {
    /// The detector queue: one worker, the CPU, no row of the shared queue, made on the first real submit.
    pub(crate) fn detect_queue(&mut self) -> &Queue<DetectOutput> {
        self.ml.detect.queue.get_or_insert_with(|| {
            Queue::new(Config { preference: Preference::Cpu, ..Config::default() }, Box::new(|| Err("detectors run on the CPU".to_string())), None)
        })
    }

    /// The models folder, or `ModelsFolderUnset`.
    pub(crate) fn detect_models_dir(&self) -> Result<PathBuf, Out> {
        self.ml_models_dir
            .clone()
            .ok_or_else(|| refuse(DetectorFault::ModelsFolderUnset, "no AI models folder is configured, so there is nowhere to keep detectors"))
    }

    /// This library's folder when it is on disk.
    pub(crate) fn detect_library_dir(&self) -> Option<PathBuf> {
        self.library.as_ref().filter(|l| l.on_disk).map(|l| l.dir.clone())
    }

    /// The active CLIP model for fit and apply: `ModelMissing` when there is none; the store attached.
    fn detect_active(&mut self, cmd: &'static str) -> Result<crate::ml::ActiveModel, Out> {
        match self.ml_attach_store() {
            Ok(m) => Ok(m),
            Err(why) => {
                if self.ml_models_dir.is_some() && self.selected_ml_model().is_none() {
                    Err(EngineError::ModelMissing { model: AiModel::Clip, msg: bad(cmd, why).to_string() }.into())
                } else {
                    Err(bad(cmd, why).into())
                }
            }
        }
    }

    /// The active model's tag without loading anything, `None` when there is no model.
    pub(crate) fn detect_active_tag(&mut self) -> Option<String> {
        self.ml_active_model().ok().map(|m| m.tag)
    }

    fn detect_now(&self) -> String {
        (self.clock)()
    }

    /// A fresh id for a fit: unique across fits, never reused.
    fn detect_fit_id(&self, name: &str) -> String {
        use sha2::{Digest, Sha256};
        static N: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let mut h = Sha256::new();
        h.update(name.as_bytes());
        h.update(nanos.to_le_bytes());
        h.update(N.fetch_add(1, Ordering::Relaxed).to_le_bytes());
        h.update(std::process::id().to_le_bytes());
        h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
    }

    // ---- draining

    /// Finished jobs of the detector queue (and only that queue) into their records; a cancelled row stops its queued job.
    pub(crate) fn drain_detect(&mut self) {
        let waiting: Vec<(String, bool)> = self
            .ml
            .detect
            .jobs
            .iter()
            .filter(|r| r.state == JobState::Waiting)
            .map(|r| (r.key.clone(), r.cancel.load(Ordering::Relaxed) && !r.started.load(Ordering::Relaxed)))
            .collect();
        let Some(q) = self.ml.detect.queue.as_ref() else { return };
        for (key, cancel_queued) in &waiting {
            if *cancel_queued {
                q.cancel(key);
            }
        }
        // the status is read before the drain: a job popped but not yet marked running has no device, so it is busy
        let status = q.status();
        let finished = q.drain();
        let mut seen: HashSet<String> = HashSet::new();
        for f in finished {
            seen.insert(f.key.clone());
            self.detect_finished(f.key, f.outcome);
        }
        let lost: Vec<u64> = self
            .ml
            .detect
            .jobs
            .iter()
            .filter(|r| r.state == JobState::Waiting && !seen.contains(&r.key))
            .filter(|r| status.running.as_deref() != Some(r.key.as_str()) && status.pending == 0 && status.device.is_some())
            .map(|r| r.id)
            .collect();
        for id in lost {
            self.detect_fail(id, DetectorFault::Lost, "the job is gone from the queue without a result".into(), None);
        }
    }

    fn detect_fail(&mut self, job: u64, fault: DetectorFault, message: String, details: Option<Value>) {
        if let Some(r) = self.ml.detect.record_mut(job) {
            r.state = JobState::Failed;
            r.error = Some((fault, message, details));
        }
    }

    fn detect_finished(&mut self, key: String, outcome: Outcome<DetectOutput>) {
        let Some(job) = self.ml.detect.jobs.iter().find(|r| r.key == key && r.state == JobState::Waiting).map(|r| r.id) else { return };
        match outcome {
            Outcome::Cancelled => {
                if let Some(r) = self.ml.detect.record_mut(job) {
                    r.state = JobState::Cancelled;
                }
            }
            Outcome::Failed(why) => self.detect_fail(job, DetectorFault::JobCrashed, why, None),
            Outcome::Done(DetectOutput::Fault { fault, message, details }) => self.detect_fail(job, fault, message, details),
            Outcome::Done(DetectOutput::Fit(done)) => {
                let (library, tag) = self.ml.detect.record(job).map(|r| (Arc::clone(&r.library), r.tag.clone())).unzip();
                let mut warnings = done.warnings.clone();
                if library.is_some_and(|l| !Arc::ptr_eq(&l, &self.library_identity)) {
                    warnings.push(DetectorWarning::LibraryChangedDuringJob);
                }
                if tag.is_some_and(|t| self.detect_active_tag().as_deref() != Some(t.as_str())) {
                    warnings.push(DetectorWarning::ModelChangedDuringJob);
                }
                if let Some(old) = self.ml.detect.fit_slot.replace(job) {
                    self.detect_result_gone(old, false);
                }
                if let Some(r) = self.ml.detect.record_mut(job) {
                    r.state = JobState::Done;
                    r.warnings = warnings;
                    r.result = Some(done.report.clone());
                }
            }
            Outcome::Done(DetectOutput::Apply(done)) => {
                let Some((library, tag, detector)) = self.ml.detect.record(job).map(|r| (Arc::clone(&r.library), r.tag.clone(), r.detector.clone()))
                else {
                    return;
                };
                if !Arc::ptr_eq(&library, &self.library_identity) {
                    return self.detect_fail(
                        job,
                        DetectorFault::LibraryChanged,
                        "the library was changed while the detector was scoring".into(),
                        None,
                    );
                }
                if self.detect_active_tag().as_deref() != Some(tag.as_str()) {
                    return self.detect_fail(
                        job,
                        DetectorFault::ModelChanged,
                        "another AI model was selected while the detector was scoring".into(),
                        None,
                    );
                }
                let (excluded, unscorable) = (done.excluded_trained, done.unscorable);
                let scores = Arc::new(done.ranked.iter().map(|r| (r.id, jobs::score_of(r.z))).collect());
                let held = HeldApply { job, detector, library, tag, ranked: done.ranked, scores };
                if let Some(old) = self.ml.detect.apply_slot.replace(held) {
                    self.detect_result_gone(old.job, false);
                }
                if let Some(r) = self.ml.detect.record_mut(job) {
                    r.state = JobState::Done;
                    // `scored` was counted before the job ran: a vector that gave no finite score is moved out of it
                    if let Some(c) = r.counts.as_object_mut() {
                        let scored = c.get("scored").and_then(Value::as_u64).unwrap_or(0).saturating_sub(unscorable as u64);
                        c.insert("scored".into(), json!(scored));
                        c.insert("notScorable".into(), json!(unscorable));
                    }
                    r.result = excluded.map(|n| json!({"excludedTrained": n}));
                }
            }
        }
    }

    /// A job's held result was replaced (`discarded` false) or discarded: its record keeps the state, not the result.
    fn detect_result_gone(&mut self, job: u64, discarded: bool) {
        if let Some(r) = self.ml.detect.record_mut(job) {
            r.result = None;
            if discarded {
                r.result_discarded = true;
            } else {
                r.result_replaced = true;
            }
        }
    }

    fn detect_trim_jobs(&mut self) {
        let keep = self.ml.detect.limits.jobs_kept;
        while self.ml.detect.jobs.len() > keep {
            let Some(pos) = self.ml.detect.jobs.iter().position(|r| r.state != JobState::Waiting) else { break };
            self.ml.detect.jobs.remove(pos);
        }
    }

    // ---- submitting

    /// Registers `record`'s job on the queue; refuses `NoWorker` (after cancelling the job, so nothing ever runs inline).
    fn detect_submit(&mut self, mut record: JobRecord, job: Job<DetectOutput>) -> Result<u64, Out> {
        let id = record.id;
        let key = record.key.clone();
        record.state = JobState::Waiting;
        self.ml.detect.jobs.push_back(record);
        let submitted = self.detect_queue().submit(job);
        if let Err(e) = submitted {
            self.ml.detect.jobs.retain(|r| r.id != id);
            return Err(refuse(DetectorFault::NoWorker, format!("the detector queue refused the job: {e}")));
        }
        #[allow(unused_mut)]
        let mut threaded = self.detect_queue().status().threaded;
        #[cfg(test)]
        if std::mem::take(&mut self.ml.detect.seams.no_worker) {
            threaded = false;
        }
        if !threaded {
            if let Some(q) = self.ml.detect.queue.as_ref() {
                q.cancel(&key);
                let _ = q.drain();
            }
            self.ml.detect.jobs.retain(|r| r.id != id);
            return Err(refuse(DetectorFault::NoWorker, "the detector worker could not start; nothing was run"));
        }
        self.detect_trim_jobs();
        Ok(id)
    }

    /// The common part of a new record: id, key, row. The closure takes the guard.
    fn detect_new_record(
        &mut self,
        kind: Kind,
        detector: &str,
        tag: &str,
        total: u64,
    ) -> (JobRecord, TaskGuard, Arc<AtomicBool>, Arc<Progress>, Arc<AtomicBool>) {
        self.ml.detect.next_job += 1;
        let id = self.ml.detect.next_job;
        let label = if kind == Kind::Apply { APPLY_ROW_LABEL } else { FIT_ROW_LABEL };
        let guard = self.activity.start(ROW_KIND, label, Cancel::Yes);
        guard.detail(detector);
        guard.progress(0, total);
        let cancel = guard.cancel_flag().unwrap_or_default();
        let started = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(Progress { done: AtomicU64::new(0), total: AtomicU64::new(total) });
        let rec = JobRecord {
            id,
            kind,
            detector: detector.to_string(),
            key: format!("detect:{id}"),
            state: JobState::Waiting,
            started: Arc::clone(&started),
            progress: Arc::clone(&progress),
            counts: Value::Null,
            warnings: Vec::new(),
            error: None,
            result: None,
            task_id: guard.id(),
            cancel: Arc::clone(&cancel),
            library: Arc::clone(&self.library_identity),
            tag: tag.to_string(),
            result_replaced: false,
            result_discarded: false,
        };
        (rec, guard, cancel, progress, started)
    }

    /// After a submit: `wait` blocks until the job ends or the wait budget (from `started`) runs out, then the status.
    fn detect_after_submit(&mut self, job: u64, wait: bool, started: web_time::Instant) -> Value {
        if wait {
            let budget = Duration::from_millis(self.ml.detect.limits.wait_ms);
            loop {
                self.drain_detect();
                let done = self.ml.detect.record(job).is_none_or(|r| r.state != JobState::Waiting);
                if done || started.elapsed() >= budget {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            return self.detect_status_value(job, None, 0, 0);
        }
        json!({"job": job, "state": self.ml.detect.record(job).map_or("queued", |r| state_name(r)), "taskId": self.ml.detect.record(job).map(|r| r.task_id)})
    }

    // ---- sources (spec 4.4, 4.5)
}

/// A class's accounting (4.5): `requested` is the sum of `featurised`, `notIndexed`, `skippedLocal`, `skippedDeleted`,
/// `unknownIds`, `duplicates` and `changedFingerprint`. `notIndexed` is a photo whose label is good and has no vector yet; `changedFingerprint` is a
/// saved label (a refit) whose photo is no longer the content it was made on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClassTally {
    pub requested: usize,
    pub featurised: usize,
    pub not_indexed: usize,
    pub skipped_local: usize,
    pub skipped_deleted: usize,
    pub unknown_ids: usize,
    pub duplicates: usize,
    pub changed_fingerprint: usize,
}

impl ClassTally {
    pub(crate) fn json(&self) -> Value {
        json!({
            "requested": self.requested,
            "featurised": self.featurised,
            "notIndexed": self.not_indexed,
            "skippedLocal": self.skipped_local,
            "skippedDeleted": self.skipped_deleted,
            "unknownIds": self.unknown_ids,
            "duplicates": self.duplicates,
            "changedFingerprint": self.changed_fingerprint,
        })
    }
}

pub(crate) fn state_name(r: &JobRecord) -> &'static str {
    match r.state {
        JobState::Done => "done",
        JobState::Failed => "failed",
        JobState::Cancelled => "cancelled",
        JobState::Waiting => {
            if r.started.load(Ordering::Relaxed) {
                "running"
            } else {
                "queued"
            }
        }
    }
}

// The scope and source resolution, fit, refit, apply, status and discard follow in `ml_detect_jobs.rs`.
#[path = "ml_detect_jobs.rs"]
mod jobs;

#[cfg(test)]
#[path = "tests_ml_detect.rs"]
mod tests;
