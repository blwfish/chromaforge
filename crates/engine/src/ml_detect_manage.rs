//! `detector.list`, `detector.info`, `detector.remove`, `detector.rename` and `detector.emptyTrash`: the saved detectors
//! in the models folder and this library's label files. None of them loads a model: tags come from the cached manifests, so they work with no
//! CLIP model installed (spec criterion 17b). `remove` and `rename` only move
//! files to a `trash/` folder; `emptyTrash`, run on request with `confirm: true`, is the one thing that deletes them.

use super::*;
use files::{DetectorFile, FileError};

fn summary(f: &DetectorFile, file: &Path, active_tag: Option<&str>, labels: bool) -> Value {
    let tag = f.feature_sets.first().map(|s| s.tag.clone()).unwrap_or_default();
    let stale_reason = match active_tag {
        None => None,
        Some(a) if a != tag => Some("tag"),
        Some(_) if f.pipeline_version != PIPELINE_VERSION => Some("pipeline"),
        Some(_) => None,
    };
    json!({
        "name": f.name,
        "file": file.display().to_string(),
        "fitId": f.fit_id,
        "created": f.created,
        "restricted": f.restricted,
        "stale": active_tag.map(|_| stale_reason.is_some()),
        "staleReason": stale_reason,
        "tag": tag,
        "pipelineVersion": f.pipeline_version,
        "dim": f.head.dim(),
        "lambda": f.head.lambda,
        "classCounts": serde_json::to_value(&f.class_counts).unwrap_or(Value::Null),
        "trainingRatio": f.training_ratio,
        "seed": f.seed,
        "meanAp": f.report.get("mean").and_then(|m| m.get("ap")).cloned().unwrap_or(Value::Null),
        "labels": labels,
    })
}

impl Session {
    fn detect_has_labels(&self, name: &str) -> bool {
        self.detect_library_dir().is_some_and(|d| files::labels_path(&d, name).is_file())
    }

    /// The detector files of the models folder: `detector-*.json` regular files (the `trash/` folder is not listed).
    fn detect_scan(&self, models: &Path) -> Vec<PathBuf> {
        let Ok(rd) = std::fs::read_dir(models) else { return Vec::new() };
        let mut out: Vec<PathBuf> = rd
            .flatten()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .map(|e| e.path())
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(files::DETECTOR_PREFIX) && n.ends_with(".json")))
            .collect();
        out.sort();
        out
    }

    /// `detector.list`.
    pub(crate) fn detector_list(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_list_inner(p))
    }

    fn detector_list_inner(&mut self, p: &Value) -> Result<Value, Out> {
        params(p, "detector.list", &[])?;
        self.drain_detect();
        let models = self.detect_models_dir()?;
        let active = self.detect_active_tag();
        let (mut detectors, mut skipped) = (Vec::new(), Vec::new());
        for path in self.detect_scan(&models) {
            match files::read_detector(&path) {
                Ok(f) => {
                    let labels = self.detect_has_labels(&f.name);
                    detectors.push(summary(&f, &path, active.as_deref(), labels));
                }
                Err(FileError::Bad(why)) => {
                    skipped.push(json!({"file": path.display().to_string(), "fault": DetectorFault::BadFile.as_str(), "message": why}))
                }
                Err(FileError::Missing) => {}
            }
        }
        Ok(json!({"detectors": detectors, "skipped": skipped, "activeTag": active, "pipelineVersion": PIPELINE_VERSION}))
    }

    /// `detector.info {name}`: the full report.
    pub(crate) fn detector_info(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_info_inner(p))
    }

    fn detector_info_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.info";
        let m = params(p, C, &["name"])?;
        let name = req_name(m, "name", C)?;
        self.drain_detect();
        let models = self.detect_models_dir()?;
        let active = self.detect_active_tag();
        let path = files::detector_path(&models, &name);
        let f = match files::read_detector(&path) {
            Ok(f) => f,
            Err(FileError::Missing) => return Err(refuse(DetectorFault::NoSuchDetector, format!("no detector named `{name}`"))),
            Err(FileError::Bad(why)) => return Err(refuse(DetectorFault::BadFile, why)),
        };
        let labels = match self.detect_library_dir().map(|d| files::read_labels(&files::labels_path(&d, &name))) {
            None => json!({"present": false, "reason": "this library is not on disk"}),
            Some(Ok(l)) => {
                json!({"present": true, "fitIdMatches": l.fit_id == f.fit_id, "positives": l.positives.len(), "negatives": l.negatives.len(), "restricted": l.restricted})
            }
            Some(Err(FileError::Missing)) => json!({"present": false}),
            Some(Err(FileError::Bad(why))) => json!({"present": true, "fault": DetectorFault::BadFile.as_str(), "message": why}),
        };
        let has = labels.get("present").and_then(Value::as_bool).unwrap_or(false);
        Ok(json!({"detector": summary(&f, &path, active.as_deref(), has), "restricted": f.restricted, "report": f.report, "labels": labels}))
    }

    /// Whether a detector job on `name` is waiting or running.
    fn detect_job_on(&self, name: &str) -> bool {
        self.ml.detect.in_flight().is_some_and(|r| files::name_key(&r.detector) == files::name_key(name))
    }

    fn detect_stamp(&self) -> String {
        files::trash_stamp(chrono::Utc::now())
    }

    /// `detector.emptyTrash {confirm: true}`: permanently deletes what `remove` and `rename` moved to the trash of the
    /// models folder and of this library's labels. Other libraries' label trash is theirs.
    pub(crate) fn detector_empty_trash(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_empty_trash_inner(p))
    }

    fn detector_empty_trash_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.emptyTrash";
        let m = params(p, C, &["confirm"])?;
        if m.get("confirm").and_then(Value::as_bool) != Some(true) {
            return Err(bad(C, "permanently deletes the removed detectors and labels in the trash folders: pass confirm: true to go ahead").into());
        }
        self.drain_detect();
        let models = self.detect_models_dir()?;
        let unsafe_folder = |why: String| refuse(DetectorFault::BadFile, why);
        // both folders are checked before either is touched
        let mut folders = Vec::new();
        if let Some(t) = files::trash_folder(&models).map_err(unsafe_folder)? {
            folders.push((t, files::TrashOf::Detectors));
        }
        if let Some(lib) = self.detect_library_dir() {
            let labels = lib.join(files::LABELS_DIR);
            if std::fs::symlink_metadata(&labels).is_ok_and(|m| m.file_type().is_symlink()) {
                return Err(unsafe_folder(format!("{} is a link; nothing was deleted", labels.display())));
            }
            if let Some(t) = files::trash_folder(&labels).map_err(unsafe_folder)? {
                folders.push((t, files::TrashOf::Labels));
            }
        }
        let mut out = files::Emptied::default();
        for (folder, of) in folders {
            files::empty_trash_folder(&folder, of, self.ml.detect.limits.max_trash_entries, &mut out);
        }
        Ok(json!({
            "deleted": out.deleted,
            "failed": out.failed.iter().map(|(f, why)| json!({"file": f.display().to_string(), "message": why})).collect::<Vec<_>>(),
            "kept": out.kept,
            "truncated": out.truncated,
            "note": "the models folder is shared by every library, so its trash may have held detectors removed from other libraries; the label trash of other libraries was not touched",
        }))
    }

    /// `detector.remove {name}`: the detector file, this library's label file and its backup go to the trash folders.
    pub(crate) fn detector_remove(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_remove_inner(p))
    }

    fn detector_remove_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.remove";
        let m = params(p, C, &["name"])?;
        let name = req_name(m, "name", C)?;
        self.drain_detect();
        let models = self.detect_models_dir()?;
        if self.detect_job_on(&name) {
            return Err(refuse(DetectorFault::JobRunning, format!("a job on `{name}` is running; wait for it or cancel it")));
        }
        let path = files::detector_path(&models, &name);
        if std::fs::symlink_metadata(&path).is_err() {
            return Err(refuse(DetectorFault::NoSuchDetector, format!("no detector named `{name}`")));
        }
        let mut targets = vec![path];
        if let Some(dir) = self.detect_library_dir() {
            let lp = files::labels_path(&dir, &name);
            targets.push(files::prev_path(&lp));
            targets.push(lp);
        }
        let moved = files::move_to_trash(&targets, &self.detect_stamp()).map_err(|why| refuse(DetectorFault::WriteFailed, why))?;
        Ok(
            json!({"removed": moved.iter().map(|(f, t)| json!({"file": f.display().to_string(), "trashedTo": t.display().to_string()})).collect::<Vec<_>>()}),
        )
    }

    /// `detector.rename {name, to}`.
    pub(crate) fn detector_rename(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_rename_inner(p))
    }

    fn detector_rename_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.rename";
        let m = params(p, C, &["name", "to"])?;
        let name = req_name(m, "name", C)?;
        let to = req_name(m, "to", C)?;
        if name == to {
            return Err(bad(C, "the new name is the same as the old one").into());
        }
        self.drain_detect();
        let models = self.detect_models_dir()?;
        if self.detect_job_on(&name) || self.detect_job_on(&to) {
            return Err(refuse(DetectorFault::JobRunning, "a job on this detector is running; wait for it or cancel it"));
        }
        let from_path = files::detector_path(&models, &name);
        let mut file = match files::read_detector(&from_path) {
            Ok(f) => f,
            Err(FileError::Missing) => return Err(refuse(DetectorFault::NoSuchDetector, format!("no detector named `{name}`"))),
            Err(FileError::Bad(why)) => return Err(refuse(DetectorFault::BadFile, why)),
        };
        let to_path = files::detector_path(&models, &to);
        file.name = to.clone();
        let bytes = files::detector_bytes(&file).map_err(|why| refuse(DetectorFault::WriteFailed, why))?;
        let result = json!({"renamed": {"from": name, "to": to}});
        // a case-only change maps to the same file names: the name inside the detector file is rewritten in place
        if files::file_stem(&name) == files::file_stem(&to) {
            let pair = files::Pair { detector: &from_path, detector_bytes: &bytes, labels: None, overwrite: true };
            files::write_pair(&pair, None).map_err(|f| refuse(DetectorFault::WriteFailed, f.message))?;
            return Ok(result);
        }
        let lib = self.detect_library_dir();
        let label_target = lib.as_ref().map(|d| files::labels_path(d, &to));
        if std::fs::symlink_metadata(&to_path).is_ok() || label_target.as_ref().is_some_and(|p| std::fs::symlink_metadata(p).is_ok()) {
            return Err(refuse(DetectorFault::NameTaken, format!("a detector named `{to}` exists; rename keeps both")));
        }
        let old_labels = lib.as_ref().map(|d| files::labels_path(d, &name));
        let label_bytes = match old_labels.as_ref().map(|p| safe_read(p)) {
            Some(Ok(b)) => Some(b),
            Some(Err(FileError::Missing)) | None => None,
            Some(Err(FileError::Bad(why))) => return Err(refuse(DetectorFault::BadFile, why)),
        };
        let pair =
            files::Pair { detector: &to_path, detector_bytes: &bytes, labels: label_target.as_deref().zip(label_bytes.as_deref()), overwrite: false };
        files::write_pair(&pair, None).map_err(|f| refuse(DetectorFault::WriteFailed, f.message))?;
        // the backup generation moves with the labels
        if let (Some(old), Some(new)) = (&old_labels, &label_target)
            && let Ok(prev) = safe_read(&files::prev_path(old))
        {
            let target = files::prev_path(new);
            if let Err(e) = files::stage_and_replace(&target, &prev) {
                log::warn!("detector: could not copy the label backup to {}: {e}", target.display());
            }
        }
        let mut old_files = vec![from_path];
        if let Some(old) = &old_labels {
            old_files.push(files::prev_path(old));
            old_files.push(old.clone());
        }
        files::move_to_trash(&old_files, &self.detect_stamp()).map_err(|why| {
            refuse(DetectorFault::WriteFailed, format!("`{to}` was written but the old files could not be moved to the trash: {why}"))
        })?;
        Ok(result)
    }
}

fn safe_read(path: &Path) -> Result<Vec<u8>, FileError> {
    match lcc_catalog::safe_file::read_no_follow_max(path, files::MAX_LABEL_BYTES) {
        Ok(b) => Ok(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(FileError::Missing),
        Err(e) => Err(FileError::Bad(format!("{}: {e}", path.display()))),
    }
}
