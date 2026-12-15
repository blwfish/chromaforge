//! Detector and label files: names, hostile reads, the write protocol's state table and the trash (spec 4.2; criteria
//! 2 (names), 4 (hostile files and write protocol), 15 (trash)).

use std::path::{Path, PathBuf};

use super::*;

fn dir(tag: &str) -> lcc_testkit::TempDir {
    lcc_testkit::TempDir::new(&format!("lc-detfiles-{tag}"))
}

fn head(dim: usize) -> Head {
    Head { weights: vec![0.5; dim], bias: 0.25, mean: vec![0.0; dim], scale: vec![1.0; dim], lambda: 1.0 }
}

fn detector(name: &str, dim: usize) -> DetectorFile {
    DetectorFile {
        version: FILE_VERSION,
        name: name.into(),
        fit_id: "0123abcd".into(),
        created: "2026-12-15T12:00:00Z".into(),
        restricted: false,
        feature_sets: vec![FeatureSet { name: "clip".into(), tag: "m@abc".into(), dim: dim as u32 }],
        pipeline_version: "p1".into(),
        head: head(dim),
        training_ratio: 0.5,
        class_counts: ClassCounts { positives: 20, negatives: 20, positive_groups: 5, negative_groups: 5 },
        seed: 1,
        report: serde_json::json!({"mean": {}}),
    }
}

fn labels(fit_id: &str) -> LabelFile {
    LabelFile {
        version: FILE_VERSION,
        fit_id: fit_id.into(),
        restricted: false,
        seed: 1,
        positives: vec![(1, 11), (2, 22)],
        negatives: vec![(3, 33)],
        sources: serde_json::json!({}),
        random_shortfall: None,
    }
}

// ----- names

#[test]
fn names_at_the_code_point_boundaries() {
    let n = |count: usize| "é".repeat(count);
    assert!(valid_name("").is_err());
    assert_eq!(valid_name("a").unwrap(), "a");
    assert!(valid_name(&n(63)).is_ok());
    assert!(valid_name(&n(64)).is_ok(), "64 code points, 128 bytes");
    assert!(valid_name(&n(65)).is_err());
    assert!(valid_name("a|b").is_err());
    assert!(valid_name(" a").is_err());
    assert!(valid_name("a ").is_err());
    assert!(valid_name("a\u{7}b").is_err());
    assert!(valid_name("a\tb").is_err());
    assert!(valid_name("a/b").is_err());
    assert!(valid_name("a\\b").is_err());
    assert!(valid_name("a b").is_ok(), "an inner space is fine");
}

#[test]
fn nfc_and_nfd_are_one_name_and_case_does_not_matter() {
    let composed = "caf\u{e9}";
    let decomposed = "cafe\u{301}";
    assert_eq!(valid_name(decomposed).unwrap(), composed);
    assert_eq!(file_stem(composed), file_stem(decomposed));
    assert_eq!(file_stem("Wheels Off"), file_stem("wheels off"));
    assert_ne!(file_stem("Wheels Off"), file_stem("wheels on"));
}

#[test]
fn non_ascii_names_slug_to_x_with_distinct_hashes() {
    let (a, b) = (file_stem("あ"), file_stem("い"));
    assert!(a.starts_with("x-") && b.starts_with("x-"), "{a} {b}");
    assert_ne!(a, b);
    assert_eq!(slug("Wheels off the ground!"), "wheels-off-the-ground");
    assert_eq!(slug("--"), "x");
    assert_eq!(file_stem("a").len(), "a-".len() + 8);
}

#[test]
fn the_two_files_share_a_stem_and_the_backup_sits_beside_the_labels() {
    let d = dir("paths");
    let det = detector_path(&d, "Smoke");
    let lab = labels_path(&d, "smoke");
    assert!(det.file_name().unwrap().to_str().unwrap().starts_with("detector-smoke-"));
    assert_eq!(det.file_stem().unwrap().to_str().unwrap().strip_prefix(DETECTOR_PREFIX), lab.file_stem().unwrap().to_str());
    assert!(prev_path(&lab).to_str().unwrap().ends_with(".json.prev"));
    assert_eq!(lab.parent().unwrap().file_name().unwrap(), LABELS_DIR);
}

// ----- hostile reads

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn bad(r: Result<DetectorFile, FileError>) -> String {
    match r {
        Err(FileError::Bad(why)) => why,
        other => panic!("expected a bad file: {other:?}"),
    }
}

#[test]
fn a_good_detector_and_label_file_round_trip() {
    let d = dir("roundtrip");
    let f = detector("Smoke", 4);
    write(&d.join("d.json"), &detector_bytes(&f).unwrap());
    assert_eq!(read_detector(&d.join("d.json")).unwrap(), f);
    let l = labels("0123abcd");
    write(&d.join("l.json"), &label_bytes(&l).unwrap());
    assert_eq!(read_labels(&d.join("l.json")).unwrap(), l);
    assert!(matches!(read_detector(&d.join("nope.json")), Err(FileError::Missing)));
}

#[test]
fn hostile_detector_files_are_bad_files_not_panics() {
    let d = dir("hostile");
    let good = detector_bytes(&detector("Smoke", 4)).unwrap();
    let p = d.join("d.json");
    // truncated, empty, garbage
    write(&p, &good[..good.len() / 2]);
    bad(read_detector(&p));
    write(&p, b"");
    bad(read_detector(&p));
    write(&p, b"\xff\xfe\x00 not json");
    bad(read_detector(&p));
    // oversized: one byte over the cap is refused, a file at the cap is only judged on its content
    write(&p, &vec![b' '; MAX_DETECTOR_BYTES as usize + 1]);
    assert!(bad(read_detector(&p)).contains("allowed"));
    // wrong version
    let mut f = detector("Smoke", 4);
    f.version = 2;
    write(&p, &serde_json::to_vec(&f).unwrap());
    assert!(bad(read_detector(&p)).contains("version"));
    // a NaN weight serialises as null and does not read back as a number
    let mut f = detector("Smoke", 4);
    f.head.weights[1] = f32::NAN;
    write(&p, &serde_json::to_vec(&f).unwrap());
    bad(read_detector(&p));
    // an infinite bias or a zero scale reads but does not validate
    let mut f = detector("Smoke", 4);
    f.head.scale[0] = 0.0;
    write(&p, &serde_json::to_vec(&f).unwrap());
    assert!(bad(read_detector(&p)).contains("scale"));
    // wrong dimension: the head has 3 weights, the feature set says 4
    let mut f = detector("Smoke", 4);
    f.head = head(3);
    write(&p, &serde_json::to_vec(&f).unwrap());
    assert!(bad(read_detector(&p)).contains("weights"));
    // two feature sets, a bad fit id, a bad name, a report that is not an object
    let mut f = detector("Smoke", 4);
    f.feature_sets.push(f.feature_sets[0].clone());
    write(&p, &serde_json::to_vec(&f).unwrap());
    bad(read_detector(&p));
    let mut f = detector("Smoke", 4);
    f.fit_id = "../x".into();
    write(&p, &serde_json::to_vec(&f).unwrap());
    bad(read_detector(&p));
    let mut f = detector("a|b", 4);
    f.name = "a|b".into();
    write(&p, &serde_json::to_vec(&f).unwrap());
    bad(read_detector(&p));
    let mut f = detector("Smoke", 4);
    f.report = serde_json::json!([1]);
    write(&p, &serde_json::to_vec(&f).unwrap());
    bad(read_detector(&p));
    // an unknown field
    let mut v: serde_json::Value = serde_json::from_slice(&good).unwrap();
    v["extra"] = serde_json::json!(1);
    write(&p, &serde_json::to_vec(&v).unwrap());
    bad(read_detector(&p));
    // a dimension over the bound
    let mut f = detector("Smoke", 4);
    f.feature_sets[0].dim = 5000;
    write(&p, &serde_json::to_vec(&f).unwrap());
    bad(read_detector(&p));
}

#[test]
fn hostile_label_files_are_bad_files_not_panics() {
    let d = dir("hostile-labels");
    let p = d.join("l.json");
    let good = label_bytes(&labels("0123abcd")).unwrap();
    write(&p, &good[..good.len() - 3]);
    assert!(matches!(read_labels(&p), Err(FileError::Bad(_))));
    write(&p, &vec![b' '; MAX_LABEL_BYTES as usize + 1]);
    assert!(matches!(read_labels(&p), Err(FileError::Bad(_))));
    let mut l = labels("0123abcd");
    l.version = 9;
    write(&p, &serde_json::to_vec(&l).unwrap());
    assert!(matches!(read_labels(&p), Err(FileError::Bad(_))));
    let mut l = labels("zz");
    l.fit_id = "zz".into();
    write(&p, &serde_json::to_vec(&l).unwrap());
    assert!(matches!(read_labels(&p), Err(FileError::Bad(_))));
    // the id cap: at the cap is read, one over is refused
    let mut l = labels("0123abcd");
    l.positives = (0..MAX_LABELS as u64).map(|i| (i, i)).collect();
    write(&p, &serde_json::to_vec(&l).unwrap());
    assert!(read_labels(&p).is_ok());
    l.positives.push((u64::MAX, u64::MAX));
    write(&p, &serde_json::to_vec(&l).unwrap());
    assert!(matches!(read_labels(&p), Err(FileError::Bad(_))));
    // a pair with the wrong arity, a negative id, an unknown field
    write(&p, br#"{"version":1,"fitId":"ab","restricted":false,"seed":1,"positives":[[1]],"negatives":[],"sources":{}}"#);
    assert!(matches!(read_labels(&p), Err(FileError::Bad(_))));
    write(&p, br#"{"version":1,"fitId":"ab","restricted":false,"seed":1,"positives":[[-1,2]],"negatives":[],"sources":{}}"#);
    assert!(matches!(read_labels(&p), Err(FileError::Bad(_))));
    write(&p, br#"{"version":1,"fitId":"ab","restricted":false,"seed":1,"positives":[],"negatives":[],"sources":{},"x":1}"#);
    assert!(matches!(read_labels(&p), Err(FileError::Bad(_))));
}

#[cfg(unix)]
#[test]
fn a_planted_symlink_is_not_followed_on_read_or_overwritten_on_write() {
    let d = dir("symlink");
    let target = d.join("secret.json");
    write(&target, &detector_bytes(&detector("Smoke", 4)).unwrap());
    let link = d.join("detector-x.json");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(matches!(read_detector(&link), Err(FileError::Bad(_))), "read refuses the link");
    let before = std::fs::read(&target).unwrap();
    let pair = Pair { detector: &link, detector_bytes: b"{}", labels: None, overwrite: true };
    assert!(write_pair(&pair, no_injection()).is_err(), "write refuses a link destination");
    assert_eq!(std::fs::read(&target).unwrap(), before, "the target is untouched");
    assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    assert_eq!(temps(&d), Vec::<String>::new());
}

// ----- the write protocol

fn no_injection() -> Option<WriteStep> {
    None
}

/// Hidden temporary files left in `dir` (and `dir/detector-labels`).
fn temps(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for d in [dir.to_path_buf(), dir.join(LABELS_DIR)] {
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                if n.starts_with('.') && n.ends_with(".tmp") {
                    out.push(n);
                }
            }
        }
    }
    out.sort();
    out
}

struct Fixture {
    root: lcc_testkit::TempDir,
    det: PathBuf,
    lab: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Fixture {
        let root = dir(tag);
        let det = detector_path(&root, "Smoke");
        let lab = labels_path(&root, "Smoke");
        Fixture { root, det, lab }
    }

    fn pair<'a>(&'a self, d: &'a [u8], l: &'a [u8], overwrite: bool) -> Pair<'a> {
        Pair { detector: &self.det, detector_bytes: d, labels: Some((&self.lab, l)), overwrite }
    }
}

#[test]
fn a_first_time_write_makes_both_files_and_no_backup_and_no_temporary() {
    let f = Fixture::new("first");
    write_pair(&f.pair(b"D1", b"L1", false), no_injection()).unwrap();
    assert_eq!(std::fs::read(&f.det).unwrap(), b"D1");
    assert_eq!(std::fs::read(&f.lab).unwrap(), b"L1");
    assert!(!prev_path(&f.lab).exists());
    assert_eq!(temps(&f.root), Vec::<String>::new());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&f.det).unwrap().permissions().mode() & 0o777, 0o600, "owner-only");
        assert_eq!(std::fs::metadata(&f.lab).unwrap().permissions().mode() & 0o777, 0o600);
    }
    // a first-time write never replaces a detector that appeared meanwhile
    let err = write_pair(&f.pair(b"D2", b"L2", false), no_injection()).unwrap_err();
    assert!(err.surviving.is_empty());
    assert_eq!(std::fs::read(&f.det).unwrap(), b"D1");
    assert_eq!(std::fs::read(&f.lab).unwrap(), b"L1", "the old pair is intact");
    assert_eq!(temps(&f.root), Vec::<String>::new());
}

#[test]
fn an_overwrite_replaces_the_pair_and_keeps_the_old_labels_as_a_copy() {
    let f = Fixture::new("overwrite");
    write_pair(&f.pair(b"D1", b"L1", false), no_injection()).unwrap();
    write_pair(&f.pair(b"D2", b"L2", true), no_injection()).unwrap();
    assert_eq!(std::fs::read(&f.det).unwrap(), b"D2");
    assert_eq!(std::fs::read(&f.lab).unwrap(), b"L2");
    assert_eq!(std::fs::read(prev_path(&f.lab)).unwrap(), b"L1", "a copy, kept on success");
    write_pair(&f.pair(b"D3", b"L3", true), no_injection()).unwrap();
    assert_eq!(std::fs::read(prev_path(&f.lab)).unwrap(), b"L2", "one generation");
    assert_eq!(temps(&f.root), Vec::<String>::new());
}

#[test]
fn a_failure_at_each_step_leaves_the_old_pair_and_no_temporary() {
    for step in [WriteStep::StageDetector, WriteStep::StageLabels, WriteStep::CopyPrev, WriteStep::PutDetector, WriteStep::PutLabels] {
        let f = Fixture::new(&format!("fail-{step:?}"));
        write_pair(&f.pair(b"D1", b"L1", false), no_injection()).unwrap();
        let err = write_pair(&f.pair(b"D2", b"L2", true), Some(step)).unwrap_err();
        assert!(err.surviving.is_empty(), "{step:?}: the rollback worked");
        assert_eq!(std::fs::read(&f.det).unwrap(), b"D1", "{step:?}: old detector");
        assert_eq!(std::fs::read(&f.lab).unwrap(), b"L1", "{step:?}: old labels");
        assert_eq!(temps(&f.root), Vec::<String>::new(), "{step:?}");
    }
}

#[test]
fn a_failure_at_any_step_of_a_first_time_write_leaves_no_files() {
    for step in [WriteStep::StageDetector, WriteStep::StageLabels, WriteStep::PutDetector, WriteStep::PutLabels] {
        let f = Fixture::new(&format!("firstfail-{step:?}"));
        write_pair(&f.pair(b"D1", b"L1", false), Some(step)).unwrap_err();
        assert!(!f.det.exists(), "{step:?}");
        assert!(!f.lab.exists(), "{step:?}");
        assert_eq!(temps(&f.root), Vec::<String>::new(), "{step:?}");
    }
}

/// A fixture whose label path is a non-empty folder, so the last step (the labels into place) fails for real.
fn blocked_labels(tag: &str) -> Fixture {
    let g = Fixture::new(tag);
    write_pair(&g.pair(b"D1", b"L1", false), no_injection()).unwrap();
    std::fs::remove_file(&g.lab).unwrap();
    std::fs::create_dir(&g.lab).unwrap();
    std::fs::write(g.lab.join("keep"), b"x").unwrap();
    g
}

#[test]
fn a_labels_failure_after_the_detector_went_in_puts_the_old_detector_back() {
    let g = blocked_labels("rollback");
    let err = write_pair(&g.pair(b"D2", b"L2", true), no_injection()).unwrap_err();
    assert!(err.message.contains(&g.lab.display().to_string()), "{}", err.message);
    assert_eq!(std::fs::read(&g.det).unwrap(), b"D1", "the old detector was put back from memory");
    assert!(err.surviving.is_empty(), "{err:?}");
    assert_eq!(temps(&g.root), Vec::<String>::new());
}

#[test]
fn a_failed_rollback_names_the_files_that_survive() {
    let g = blocked_labels("rollback-fails");
    let err = write_pair(&g.pair(b"D2", b"L2", true), Some(WriteStep::Restore)).unwrap_err();
    assert!(err.message.contains("could not be put back"), "{}", err.message);
    assert!(err.surviving.contains(&g.det) && err.surviving.contains(&g.lab), "{err:?}");
    assert_eq!(std::fs::read(&g.det).unwrap(), b"D2", "the new detector stays: the caller is told which files to look at");
    assert_eq!(temps(&g.root), Vec::<String>::new());
}

#[test]
fn a_write_without_labels_writes_only_the_detector() {
    let root = dir("nolabels");
    let det = detector_path(&root, "Smoke");
    write_pair(&Pair { detector: &det, detector_bytes: b"D1", labels: None, overwrite: false }, no_injection()).unwrap();
    assert_eq!(std::fs::read(&det).unwrap(), b"D1");
    assert!(!root.join(LABELS_DIR).exists());
    write_pair(&Pair { detector: &det, detector_bytes: b"D2", labels: None, overwrite: true }, no_injection()).unwrap();
    assert_eq!(std::fs::read(&det).unwrap(), b"D2");
    assert_eq!(temps(&root), Vec::<String>::new());
}

#[test]
fn a_read_only_folder_is_a_failed_write_with_nothing_left() {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let root = dir("readonly");
        let models = root.join("models");
        std::fs::create_dir(&models).unwrap();
        std::fs::set_permissions(&models, std::fs::Permissions::from_mode(0o500)).unwrap();
        let det = detector_path(&models, "Smoke");
        let r = write_pair(&Pair { detector: &det, detector_bytes: b"D1", labels: None, overwrite: false }, no_injection());
        std::fs::set_permissions(&models, std::fs::Permissions::from_mode(0o700)).unwrap();
        if std::fs::write(models.join("probe"), b"x").is_ok() && r.is_ok() {
            lcc_testkit::skip!(System, "the folder can be written despite its mode (running as root?)");
            return;
        }
        assert!(r.is_err());
        assert!(!det.exists());
        assert_eq!(temps(&models), Vec::<String>::new());
    }
}

// ----- trash

#[test]
fn files_move_to_trash_beside_them_with_a_free_numbered_name() {
    let f = Fixture::new("trash");
    write_pair(&f.pair(b"D1", b"L1", false), no_injection()).unwrap();
    write_pair(&f.pair(b"D2", b"L2", true), no_injection()).unwrap();
    let files = vec![f.det.clone(), f.lab.clone(), prev_path(&f.lab)];
    let moved = move_to_trash(&files, "20261215T120000000").unwrap();
    assert_eq!(moved.len(), 3);
    assert!(!f.det.exists() && !f.lab.exists() && !prev_path(&f.lab).exists());
    for (from, to) in &moved {
        assert_eq!(to.parent().unwrap(), from.parent().unwrap().join(TRASH_DIR));
        assert!(to.file_name().unwrap().to_str().unwrap().contains(".20261215T120000000-"));
        assert!(to.exists());
    }
    assert_eq!(std::fs::read(&moved[0].1).unwrap(), b"D2");
    // moving a second file of the same name at the same instant counts up
    write(&f.det, b"D3");
    let again = move_to_trash(std::slice::from_ref(&f.det), "20261215T120000000").unwrap();
    assert_ne!(again[0].1, moved[0].1);
    assert_eq!(std::fs::read(&moved[0].1).unwrap(), b"D2", "nothing replaced");
    // a missing file is skipped, not an error
    assert_eq!(move_to_trash(std::slice::from_ref(&f.det), "x").unwrap().len(), 0);
}

#[test]
fn a_failure_part_way_puts_the_moved_files_back() {
    let f = Fixture::new("trash-undo");
    write_pair(&f.pair(b"D1", b"L1", false), no_injection()).unwrap();
    // the label folder's trash cannot be made: a file stands where the folder should be
    std::fs::write(f.lab.parent().unwrap().join(TRASH_DIR), b"in the way").unwrap();
    let err = move_to_trash(&[f.det.clone(), f.lab.clone()], "s").unwrap_err();
    assert!(err.contains("detector-"), "{err}");
    assert_eq!(std::fs::read(&f.det).unwrap(), b"D1", "the first file was put back");
    assert_eq!(std::fs::read(&f.lab).unwrap(), b"L1");
}
