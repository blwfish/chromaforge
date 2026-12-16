//! Detector and label files (spec 4.2): their names, formats, hostile-input reads, the write protocol that never
//! loses the old pair, and the trash `remove` and `rename` move files into.
//!
//! - The **detector file** `<models>/detector-<slug>-<hash8>.json` holds numbers only (weights, standardiser, report):
//!   no photo ids, no threshold. The **label file** `<library>/detector-labels/<slug>-<hash8>.json` holds the user's
//!   labels (photo ids and fingerprints): irreplaceable work, so a write keeps one backup generation (`.prev`) and
//!   nothing is ever deleted, only moved to a `trash/` folder beside it.
//! - Reads refuse links and cap the size ([`MAX_DETECTOR_BYTES`], [`MAX_LABEL_BYTES`]); anything wrong with a file
//!   (truncated, oversized, wrong version, NaN, wrong dimension, unknown field) is one [`FileError::Bad`].
//! - Writes are owner-only, refuse a symbolic-link destination, and go through the state table in 4.2: stage both
//!   files, copy the old label file to `.prev`, put the detector in place, put the labels in place, and on a failure
//!   at the last step restore the old detector from the bytes held in memory.

use std::path::{Path, PathBuf};

use lcc_catalog::safe_file;
use lcc_ml::detector::{Head, MAX_FIT_FRAMES};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

/// The files' format version.
pub(crate) const FILE_VERSION: u32 = 1;
/// A detector file read is at most this many bytes (phase 1 heads are linear: 512 weights make about 20 KB).
pub(crate) const MAX_DETECTOR_BYTES: u64 = 4 * 1024 * 1024;
/// A label file read is at most this many bytes (100,000 entries of `[id, fingerprint]` are about 4 MB).
pub(crate) const MAX_LABEL_BYTES: u64 = 16 * 1024 * 1024;
/// Labels a file may hold per class.
pub(crate) const MAX_LABELS: usize = MAX_FIT_FRAMES;
/// The library folder the label files live in (registered as the user's own work, `lcc_catalog::library`).
pub(crate) const LABELS_DIR: &str = "detector-labels";
/// The folder `remove` and `rename` move files into, beside the files.
pub(crate) const TRASH_DIR: &str = "trash";
/// A detector file's name starts with this and ends with `.json`.
pub(crate) const DETECTOR_PREFIX: &str = "detector-";
/// The most code points in a name.
pub(crate) const MAX_NAME: usize = 64;
/// The label file's backup generation.
pub(crate) const PREV_SUFFIX: &str = ".prev";

// ---------------------------------------------------------------------------------------------------------------
// Names

/// A detector (or keyword root or tier) name as the caller may give it: NFC, 1 to 64 code points, no control
/// characters, no path separators, no `|` (keywords use it as a level separator), no leading or trailing space.
pub(crate) fn valid_name(raw: &str) -> Result<String, String> {
    let name: String = raw.nfc().collect();
    let points = name.chars().count();
    if points == 0 || points > MAX_NAME {
        return Err(format!("a name is 1 to {MAX_NAME} characters, not {points}"));
    }
    if name.chars().any(char::is_control) {
        return Err("a name has no control characters".into());
    }
    if name.contains(['/', '\\']) {
        return Err("a name has no path separators".into());
    }
    if name.contains('|') {
        return Err("a name has no `|` (keywords use it between levels)".into());
    }
    if name.trim() != name {
        return Err("a name has no leading or trailing space".into());
    }
    Ok(name)
}

/// The key two names are the same detector by: NFC, lowercased (APFS and NTFS are case-insensitive).
pub(crate) fn name_key(name: &str) -> String {
    name.nfc().collect::<String>().to_lowercase()
}

/// The lowercase ASCII slug of a name: other runs become one `-`, the ends are trimmed, nothing left is `x`.
pub(crate) fn slug(name: &str) -> String {
    let mut out = String::new();
    let mut pending = false;
    for c in name_key(name).chars() {
        if c.is_ascii_alphanumeric() {
            if pending && !out.is_empty() {
                out.push('-');
            }
            pending = false;
            out.push(c);
        } else {
            pending = true;
        }
    }
    if out.is_empty() { "x".into() } else { out }
}

/// `<slug>-<8 hex of SHA-256 of the lowercased NFC name>`: the stem of both files of a detector.
pub(crate) fn file_stem(name: &str) -> String {
    let digest = Sha256::digest(name_key(name).as_bytes());
    let hex: String = digest.iter().take(4).map(|b| format!("{b:02x}")).collect();
    format!("{}-{hex}", slug(name))
}

pub(crate) fn detector_path(models: &Path, name: &str) -> PathBuf {
    models.join(format!("{DETECTOR_PREFIX}{}.json", file_stem(name)))
}

pub(crate) fn labels_path(library: &Path, name: &str) -> PathBuf {
    library.join(LABELS_DIR).join(format!("{}.json", file_stem(name)))
}

pub(crate) fn prev_path(label: &Path) -> PathBuf {
    let mut s = label.as_os_str().to_owned();
    s.push(PREV_SUFFIX);
    PathBuf::from(s)
}

// ---------------------------------------------------------------------------------------------------------------
// Formats

/// A feature set a detector was trained on: its name (phase 1 has `clip`), the model tag and the dimension.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct FeatureSet {
    pub name: String,
    pub tag: String,
    pub dim: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ClassCounts {
    pub positives: usize,
    pub negatives: usize,
    pub positive_groups: usize,
    pub negative_groups: usize,
}

/// The detector file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct DetectorFile {
    pub version: u32,
    pub name: String,
    pub fit_id: String,
    pub created: String,
    /// Fitted with material that must not leave this machine (D14): recorded, shown and kept, never cleared by omission.
    pub restricted: bool,
    pub feature_sets: Vec<FeatureSet>,
    pub pipeline_version: String,
    pub head: Head,
    pub training_ratio: f64,
    pub class_counts: ClassCounts,
    pub seed: u64,
    /// The nested cross-validation report as the fit job built it.
    pub report: Value,
}

/// The label file: the only place photo ids are kept.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct LabelFile {
    pub version: u32,
    pub fit_id: String,
    pub restricted: bool,
    pub seed: u64,
    /// `[photo id, fingerprint]` per labelled photo.
    pub positives: Vec<(u64, u64)>,
    pub negatives: Vec<(u64, u64)>,
    /// The sources as run, `random` frozen to the ids actually drawn.
    pub sources: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random_shortfall: Option<usize>,
}

/// Why a file could not be read.
#[derive(Debug)]
pub(crate) enum FileError {
    /// Not there.
    Missing,
    /// Hostile or wrong: the reason is for a person.
    Bad(String),
}

fn read_capped(path: &Path, max: u64) -> Result<Vec<u8>, FileError> {
    match safe_file::read_no_follow_max(path, max) {
        Ok(b) => Ok(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(FileError::Missing),
        Err(e) => Err(FileError::Bad(format!("{}: {e}", path.display()))),
    }
}

fn valid_fit_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn parse_detector(bytes: &[u8]) -> Result<DetectorFile, String> {
    let f: DetectorFile = serde_json::from_slice(bytes).map_err(|e| format!("not a detector file: {e}"))?;
    if f.version != FILE_VERSION {
        return Err(format!("detector file version {} is not the supported {FILE_VERSION}", f.version));
    }
    valid_name(&f.name).map_err(|e| format!("its name: {e}"))?;
    if !valid_fit_id(&f.fit_id) {
        return Err("its fit id is not a short hex string".into());
    }
    let [set] = f.feature_sets.as_slice() else { return Err(format!("{} feature sets, phase 1 detectors have one", f.feature_sets.len())) };
    if set.name != super::FEATURE_SET {
        return Err(format!("its feature set is `{}`, phase 1 detectors use `{}`", set.name, super::FEATURE_SET));
    }
    if set.tag.is_empty() {
        return Err("its feature set names no model tag".into());
    }
    f.head.validate(set.dim as usize)?;
    if !f.training_ratio.is_finite() || !(0.0..=1.0).contains(&f.training_ratio) || !f.report.is_object() {
        return Err("its training ratio is not a number from 0 to 1, or the report is not an object".into());
    }
    Ok(f)
}

pub(crate) fn parse_labels(bytes: &[u8]) -> Result<LabelFile, String> {
    let f: LabelFile = serde_json::from_slice(bytes).map_err(|e| format!("not a label file: {e}"))?;
    if f.version != FILE_VERSION {
        return Err(format!("label file version {} is not the supported {FILE_VERSION}", f.version));
    }
    if !valid_fit_id(&f.fit_id) {
        return Err("its fit id is not a short hex string".into());
    }
    if f.positives.len() > MAX_LABELS || f.negatives.len() > MAX_LABELS {
        return Err(format!("more than {MAX_LABELS} labels in a class"));
    }
    Ok(f)
}

pub(crate) fn read_detector(path: &Path) -> Result<DetectorFile, FileError> {
    let bytes = read_capped(path, MAX_DETECTOR_BYTES)?;
    let f = parse_detector(&bytes).map_err(|e| FileError::Bad(format!("{}: {e}", path.display())))?;
    // a file answers to its own name: a copy renamed by hand would otherwise shadow, or be shadowed by, the real one
    let expected = format!("{DETECTOR_PREFIX}{}.json", file_stem(&f.name));
    if path.file_name().and_then(|n| n.to_str()) != Some(expected.as_str()) {
        return Err(FileError::Bad(format!("{}: the file is named for another detector than `{}` (expected {expected})", path.display(), f.name)));
    }
    Ok(f)
}

pub(crate) fn read_labels(path: &Path) -> Result<LabelFile, FileError> {
    let bytes = read_capped(path, MAX_LABEL_BYTES)?;
    parse_labels(&bytes).map_err(|e| FileError::Bad(format!("{}: {e}", path.display())))
}

pub(crate) fn detector_bytes(f: &DetectorFile) -> Result<Vec<u8>, String> {
    let bytes = serde_json::to_vec(f).map_err(|e| format!("the detector could not be written: {e}"))?;
    if bytes.len() as u64 > MAX_DETECTOR_BYTES {
        return Err("the detector file would be over its size cap".into());
    }
    Ok(bytes)
}

pub(crate) fn label_bytes(f: &LabelFile) -> Result<Vec<u8>, String> {
    let bytes = serde_json::to_vec(f).map_err(|e| format!("the labels could not be written: {e}"))?;
    if bytes.len() as u64 > MAX_LABEL_BYTES {
        return Err("the label file would be over its size cap".into());
    }
    Ok(bytes)
}

// ---------------------------------------------------------------------------------------------------------------
// The write protocol

/// A named step of the write protocol (4.2): where a test makes a write fail (production passes `None`).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteStep {
    StageDetector,
    StageLabels,
    CopyPrev,
    PutDetector,
    PutLabels,
    /// The restore of the old detector after the labels failed to go in.
    Restore,
    /// Both at once: the labels fail to go in and the old detector cannot be put back (a failed rollback).
    PutLabelsThenRestore,
}

/// A step that failed, and which files are left if the failure could not be undone.
#[derive(Debug)]
pub(crate) struct WriteFail {
    pub message: String,
    pub surviving: Vec<PathBuf>,
}

/// What to write: the detector file, and the label file when the library is on disk.
pub(crate) struct Pair<'a> {
    pub detector: &'a Path,
    pub detector_bytes: &'a [u8],
    pub labels: Option<(&'a Path, &'a [u8])>,
    /// Whether the detector file may already exist (`fit overwrite`, `refit`): a first-time fit never replaces one.
    pub overwrite: bool,
}

type Inject = Option<WriteStep>;

fn fails(inject: Inject, step: WriteStep) -> std::io::Result<()> {
    let hit = inject == Some(step) || (inject == Some(WriteStep::PutLabelsThenRestore) && matches!(step, WriteStep::PutLabels | WriteStep::Restore));
    if hit { Err(std::io::Error::other("injected failure")) } else { Ok(()) }
}

macro_rules! step {
    ($inject:expr, $step:ident) => {
        fails($inject, WriteStep::$step)
    };
}

fn fail(what: &str, path: &Path, e: &std::io::Error) -> WriteFail {
    WriteFail { message: format!("{what} {}: {e}", path.display()), surviving: Vec::new() }
}

fn put(tmp: &Path, dest: &Path, replace: bool) -> std::io::Result<()> {
    if replace {
        std::fs::rename(tmp, dest)
    } else {
        let r = safe_file::publish_new(tmp, dest);
        // `publish_new` leaves the temporary as a second link; the file is in place either way, so a temporary that
        // cannot be removed is said, not turned into a failed write
        if let Err(e) = std::fs::remove_file(tmp)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            log::warn!("detector: could not remove the temporary file {}: {e}", tmp.display());
        }
        r
    }
}

/// Removes a staged temporary; one that cannot be removed is said, not hidden (a file that is already gone is fine).
fn remove_temp(tmp: &Path) {
    if let Err(e) = std::fs::remove_file(tmp)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        log::warn!("detector: could not remove the temporary file {}: {e}", tmp.display());
    }
}

/// Stages `bytes` beside `dest` and renames them over it; the temporary does not outlive a failed rename.
pub(crate) fn stage_and_replace(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = safe_file::stage_private(dest, bytes)?;
    let r = std::fs::rename(&tmp, dest);
    if r.is_err() {
        remove_temp(&tmp);
    }
    r
}

/// Flushes a folder after the renames into it. The result is not reported to the caller (no field says "durable"), so a
/// flush that failed is said in the log: the files are in place, and may not survive a power cut.
fn flush_folder(dir: &Path) {
    if let Err(e) = safe_file::try_sync_dir(dir) {
        log::warn!("detector: {} could not be flushed, so the files in it may not survive a power cut: {e}", dir.display());
    }
}

/// Writes the pair without losing the old one: the state table of spec 4.2. The old detector file's bytes are read
/// into memory first (at most [`MAX_DETECTOR_BYTES`]) so a failure at the last step can put it back.
pub(crate) fn write_pair(pair: &Pair, inject: Inject) -> Result<(), WriteFail> {
    let old_detector: Option<Vec<u8>> = if pair.overwrite {
        match read_capped(pair.detector, MAX_DETECTOR_BYTES) {
            Ok(b) => Some(b),
            Err(FileError::Missing) => None,
            Err(FileError::Bad(why)) => return Err(WriteFail { message: why, surviving: Vec::new() }),
        }
    } else {
        None
    };
    if let Some(parent) = pair.detector.parent() {
        std::fs::create_dir_all(parent).map_err(|e| fail("could not make the folder", parent, &e))?;
    }
    if let Some((lp, _)) = pair.labels
        && let Some(parent) = lp.parent()
    {
        std::fs::create_dir_all(parent).map_err(|e| fail("could not make the folder", parent, &e))?;
    }
    // step 1: stage both files beside their destinations
    let mut temps: Vec<PathBuf> = Vec::new();
    let cleanup = |temps: &[PathBuf]| {
        for t in temps {
            remove_temp(t);
        }
    };
    let tmp_det = match step!(inject, StageDetector).and_then(|()| safe_file::stage_private(pair.detector, pair.detector_bytes)) {
        Ok(t) => t,
        Err(e) => return Err(fail("could not write", pair.detector, &e)),
    };
    temps.push(tmp_det.clone());
    let mut tmp_lab = None;
    if let Some((lp, lb)) = pair.labels {
        match step!(inject, StageLabels).and_then(|()| safe_file::stage_private(lp, lb)) {
            Ok(t) => {
                temps.push(t.clone());
                tmp_lab = Some(t);
            }
            Err(e) => {
                cleanup(&temps);
                return Err(fail("could not write", lp, &e));
            }
        }
    }
    // step 2: the old label file is copied (not renamed) to `.prev`, so the old pair is whole at every point
    let mut label_existed = false;
    if let Some((lp, _)) = pair.labels {
        match read_capped(lp, MAX_LABEL_BYTES) {
            Ok(old) => {
                label_existed = true;
                let prev = prev_path(lp);
                let r = step!(inject, CopyPrev).and_then(|()| stage_and_replace(&prev, &old));
                if let Err(e) = r {
                    cleanup(&temps);
                    return Err(fail("could not keep a copy of", lp, &e));
                }
            }
            Err(FileError::Missing) => {}
            Err(FileError::Bad(why)) => {
                // the labels are the one file that cannot be rebuilt: an old file that cannot be read is never
                // replaced without its copy, so nothing is written and the file is left as it is
                cleanup(&temps);
                return Err(WriteFail { message: format!("the old label file cannot be read ({why}); it was left as it is"), surviving: Vec::new() });
            }
        }
    }
    // step 3: the new detector into place
    if let Err(e) = step!(inject, PutDetector).and_then(|()| put(&tmp_det, pair.detector, pair.overwrite)) {
        cleanup(&temps);
        return Err(fail("could not put in place", pair.detector, &e));
    }
    // step 4: the new labels into place
    if let (Some((lp, _)), Some(tl)) = (pair.labels, &tmp_lab)
        && let Err(e) = step!(inject, PutLabels).and_then(|()| put(tl, lp, label_existed))
    {
        cleanup(&temps);
        let restored = match (&old_detector, step!(inject, Restore)) {
            (_, Err(re)) => Err(re),
            (Some(old), Ok(())) => stage_and_replace(pair.detector, old),
            (None, Ok(())) => std::fs::remove_file(pair.detector),
        };
        let mut f = fail("could not put in place", lp, &e);
        if let Err(re) = restored {
            f.message.push_str(&format!("; and the old detector could not be put back: {re}"));
            f.surviving = vec![pair.detector.to_path_buf(), lp.to_path_buf(), prev_path(lp)];
        }
        return Err(f);
    }
    cleanup(&temps);
    if let Some(parent) = pair.detector.parent() {
        flush_folder(parent);
    }
    if let Some((lp, _)) = pair.labels
        && let Some(parent) = lp.parent()
    {
        flush_folder(parent);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------
// Trash

// The trash naming lives here only: `trash_target` writes it and `detector.emptyTrash` reads it.

/// Numbers tried after a stamp before a move gives up; a trashed name never carries this one or a higher one.
const TRASH_NUMBERS: u32 = 10_000;
/// Entries of one trash folder looked at by one `detector.emptyTrash`.
pub(crate) const MAX_TRASH_ENTRIES: usize = 100_000;

/// The stamp of one trashing, `YYYYMMDDTHHMMSSmmm`.
pub(crate) fn trash_stamp(now: chrono::DateTime<chrono::Utc>) -> String {
    now.format("%Y%m%dT%H%M%S%3f").to_string()
}

/// The name a file called `original` gets in the trash: `<original>.<stamp>-<n>`.
fn trash_name(original: &str, stamp: &str, n: u32) -> String {
    format!("{original}.{stamp}-{n}")
}

/// The name a trashed file had, when `name` is one [`trash_name`] makes with a [`trash_stamp`].
fn trash_original(name: &str) -> Option<&str> {
    let (original, suffix) = name.rsplit_once('.')?;
    let (stamp, n) = suffix.split_once('-')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let stamped = stamp.len() == 18 && stamp.split_once('T').is_some_and(|(day, time)| day.len() == 8 && digits(day) && digits(time));
    let numbered = digits(n) && (n == "0" || !n.starts_with('0')) && n.parse::<u32>().is_ok_and(|n| n < TRASH_NUMBERS);
    (stamped && numbered && !original.is_empty()).then_some(original)
}

/// Whether `stem` is a [`file_stem`]: `<slug>-<8 lowercase hex>`.
fn is_file_stem(stem: &str) -> bool {
    stem.rsplit_once('-').is_some_and(|(slug, hash)| {
        !slug.is_empty()
            && slug.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            && hash.len() == 8
            && hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// Which files a trash folder was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrashOf {
    /// The models folder's: detector files.
    Detectors,
    /// A library's `detector-labels/`: label files and their backup generation.
    Labels,
}

impl TrashOf {
    /// Whether `name`, met in this trash folder, is a file of ours that was trashed.
    pub(crate) fn holds(self, name: &str) -> bool {
        let Some(original) = trash_original(name) else { return false };
        let stem = match self {
            TrashOf::Detectors => original.strip_prefix(DETECTOR_PREFIX).and_then(|r| r.strip_suffix(".json")),
            TrashOf::Labels => original.strip_suffix(PREV_SUFFIX).unwrap_or(original).strip_suffix(".json"),
        };
        stem.is_some_and(is_file_stem)
    }
}

/// The trash folder of `dir` when there is one. A `trash` that is a link or a file, or that cannot be looked at, is an
/// error: nothing is deleted through it.
pub(crate) fn trash_folder(dir: &Path) -> Result<Option<PathBuf>, String> {
    let trash = dir.join(TRASH_DIR);
    match std::fs::symlink_metadata(&trash) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{} cannot be looked at ({e}); nothing was deleted", trash.display())),
        Ok(m) if m.is_dir() => Ok(Some(trash)),
        Ok(_) => Err(format!("{} is not a folder of its own (a link or a file); nothing was deleted", trash.display())),
    }
}

/// What emptying the trash did.
#[derive(Debug, Default)]
pub(crate) struct Emptied {
    pub deleted: usize,
    /// Entries left alone: not named as trashed files of ours, or not regular files.
    pub kept: usize,
    pub failed: Vec<(PathBuf, String)>,
    /// A folder held more entries than were looked at.
    pub truncated: bool,
}

/// Permanently deletes the trashed files of `folder` (a [`trash_folder`]): the regular files directly inside it that
/// [`TrashOf::holds`], out of the first `max_entries`. No link is followed. Adds to `out`.
pub(crate) fn empty_trash_folder(folder: &Path, of: TrashOf, max_entries: usize, out: &mut Emptied) {
    let entries = match std::fs::read_dir(folder) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => {
            out.failed.push((folder.to_path_buf(), e.to_string()));
            return;
        }
    };
    // listed first, then deleted: a folder changed under its own listing can skip entries on some volumes
    let mut ours: Vec<PathBuf> = Vec::new();
    for (seen, entry) in entries.enumerate() {
        if seen >= max_entries {
            out.truncated = true;
            break;
        }
        // (`file_type` is the entry's own: a link is not the file it points to)
        match entry.and_then(|e| e.file_type().map(|t| (e, t))) {
            Ok((e, t)) if t.is_file() && e.file_name().to_str().is_some_and(|n| of.holds(n)) => ours.push(e.path()),
            Ok(_) => out.kept += 1,
            Err(e) => out.failed.push((folder.to_path_buf(), e.to_string())),
        }
    }
    for path in ours {
        match std::fs::remove_file(&path) {
            Ok(()) => out.deleted += 1,
            // (gone already: there is nothing left to delete)
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => out.failed.push((path, e.to_string())),
        }
    }
}

/// Where `file` goes in the trash of its own folder: `trash/<name>.<stamp>-<n>`, the first `n` that is free.
fn trash_target(file: &Path, stamp: &str) -> std::io::Result<PathBuf> {
    let dir = file.parent().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no folder"))?.join(TRASH_DIR);
    let name = file.file_name().and_then(|n| n.to_str()).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no file name"))?;
    std::fs::create_dir_all(&dir)?;
    for n in 0..TRASH_NUMBERS {
        let target = dir.join(trash_name(name, stamp, n));
        if std::fs::symlink_metadata(&target).is_err() {
            return Ok(target);
        }
    }
    Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "no free name in the trash"))
}

/// Moves each of `files` that exists into the trash folder beside it (a same-volume rename); a failure part-way moves
/// the files already moved back. Returns `(file, trashed to)` for each moved.
pub(crate) fn move_to_trash(files: &[PathBuf], stamp: &str) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
    for f in files {
        match std::fs::symlink_metadata(f) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                undo_moves(&moved);
                return Err(format!("{}: {e}", f.display()));
            }
            Ok(_) => {}
        }
        let r = trash_target(f, stamp).and_then(|t| std::fs::rename(f, &t).map(|()| t));
        match r {
            Ok(t) => moved.push((f.clone(), t)),
            Err(e) => {
                undo_moves(&moved);
                return Err(format!("{}: {e}", f.display()));
            }
        }
    }
    Ok(moved)
}

fn undo_moves(moved: &[(PathBuf, PathBuf)]) {
    for (from, to) in moved.iter().rev() {
        if let Err(e) = std::fs::rename(to, from) {
            log::warn!("detector: could not put {} back from the trash: {e}", from.display());
        }
    }
}

#[cfg(test)]
#[path = "tests_ml_detect_files.rs"]
mod tests;
