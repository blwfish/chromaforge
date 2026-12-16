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
    write(&detector_path(&d, "Smoke"), &detector_bytes(&f).unwrap());
    assert_eq!(read_detector(&detector_path(&d, "Smoke")).unwrap(), f);
    let l = labels("0123abcd");
    write(&d.join("l.json"), &label_bytes(&l).unwrap());
    assert_eq!(read_labels(&d.join("l.json")).unwrap(), l);
    assert!(matches!(read_detector(&d.join("nope.json")), Err(FileError::Missing)));
}

#[test]
fn hostile_detector_files_are_bad_files_not_panics() {
    let d = dir("hostile");
    let good = detector_bytes(&detector("Smoke", 4)).unwrap();
    let p = detector_path(&d, "Smoke");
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
fn the_read_caps_at_below_and_above() {
    let d = dir("caps");
    // sparse files of a given length: reading one is the cap's business, and its content (zeros) is judged after
    let sized = |path: &Path, len: u64| {
        std::fs::File::create(path).unwrap().set_len(len).unwrap();
    };
    let p = d.join("detector-x.json");
    let l = d.join("l.json");
    let det = |p: &Path| bad(read_detector(p));
    let lab = |p: &Path| match read_labels(p) {
        Err(FileError::Bad(w)) => w,
        other => panic!("{other:?}"),
    };
    for (what, path, cap) in [("detector", &p, MAX_DETECTOR_BYTES), ("labels", &l, MAX_LABEL_BYTES)] {
        let read = |path: &Path| if what == "detector" { det(path) } else { lab(path) };
        sized(path, cap - 1);
        let below = read(path);
        sized(path, cap);
        let at = read(path);
        sized(path, cap + 1);
        let above = read(path);
        assert!(
            !below.contains("allowed") && !at.contains("allowed"),
            "{what}: at and below the cap the file is read and judged on its content: {below} / {at}"
        );
        assert!(above.contains("allowed"), "{what}: one over is refused for its size: {above}");
    }
}

#[test]
fn the_writers_take_a_file_exactly_at_its_cap_and_refuse_one_byte_more() {
    let mut f = detector("Smoke", 4);
    let pad = |n: u64| serde_json::json!({"mean": {}, "pad": "x".repeat(n as usize)});
    f.report = pad(0);
    let room = MAX_DETECTOR_BYTES - detector_bytes(&f).unwrap().len() as u64;
    f.report = pad(room);
    assert_eq!(detector_bytes(&f).unwrap().len() as u64, MAX_DETECTOR_BYTES, "exactly at the cap is written");
    f.report = pad(room + 1);
    assert!(detector_bytes(&f).unwrap_err().contains("cap"));
    let mut l = labels("0123abcd");
    let sources = |n: u64| serde_json::json!({"pad": "x".repeat(n as usize)});
    l.sources = sources(0);
    let room = MAX_LABEL_BYTES - label_bytes(&l).unwrap().len() as u64;
    l.sources = sources(room);
    assert_eq!(label_bytes(&l).unwrap().len() as u64, MAX_LABEL_BYTES);
    l.sources = sources(room + 1);
    assert!(label_bytes(&l).unwrap_err().contains("cap"));
}

#[test]
fn a_detector_file_must_answer_to_its_own_name_and_say_what_it_was_trained_on() {
    let d = dir("answers");
    let name = "Smoke";
    let good_path = detector_path(&d, name);
    let write_f = |path: &Path, f: &DetectorFile| write(path, &serde_json::to_vec(f).unwrap());
    write_f(&good_path, &detector(name, 4));
    assert!(read_detector(&good_path).is_ok());
    // the same bytes under another detector's file name, or a hand-made one: refused, and the message says so
    let copy = detector_path(&d, "Wheels");
    write_f(&copy, &detector(name, 4));
    assert!(bad(read_detector(&copy)).contains("named for another detector"));
    let odd = d.join("detector-smoke.json");
    write_f(&odd, &detector(name, 4));
    assert!(bad(read_detector(&odd)).contains("named for another detector"));
    // a case-only difference in the name is the same detector (the stem is case-folded)
    let upper = detector_path(&d, "SMOKE");
    assert_eq!(upper, good_path);
    // the feature set: its name is `clip`, its tag is not empty
    let mut f = detector(name, 4);
    f.feature_sets[0].name = "dino".into();
    write_f(&good_path, &f);
    assert!(bad(read_detector(&good_path)).contains("clip"));
    let mut f = detector(name, 4);
    f.feature_sets[0].tag = String::new();
    write_f(&good_path, &f);
    assert!(bad(read_detector(&good_path)).contains("tag"));
    // the training ratio is a fraction: 0 and 1 are read, below 0 and above 1 are not
    for (ratio, ok) in [(0.0, true), (1.0, true), (0.5, true), (-0.0001, false), (1.0001, false), (f64::INFINITY, false)] {
        let mut f = detector(name, 4);
        f.training_ratio = ratio;
        write(&good_path, &serde_json::to_vec(&f).unwrap_or_default());
        assert_eq!(read_detector(&good_path).is_ok(), ok, "ratio {ratio}");
    }
}

#[test]
fn an_unknown_field_anywhere_in_a_detector_file_is_refused() {
    let d = dir("nested");
    let p = detector_path(&d, "Smoke");
    let good: serde_json::Value = serde_json::to_value(detector("Smoke", 4)).unwrap();
    for path in ["head", "classCounts"] {
        let mut v = good.clone();
        v[path]["surprise"] = serde_json::json!(1);
        write(&p, &serde_json::to_vec(&v).unwrap());
        assert!(matches!(read_detector(&p), Err(FileError::Bad(_))), "{path}");
    }
    let mut v = good.clone();
    v["featureSets"][0]["surprise"] = serde_json::json!(1);
    write(&p, &serde_json::to_vec(&v).unwrap());
    assert!(matches!(read_detector(&p), Err(FileError::Bad(_))), "featureSets");
    // while the report is the one place free-form content lives
    let mut v = good;
    v["report"]["anything"] = serde_json::json!({"goes": [1, 2]});
    write(&p, &serde_json::to_vec(&v).unwrap());
    assert!(read_detector(&p).is_ok());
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

#[test]
fn a_labels_failure_after_the_detector_went_in_puts_the_old_detector_back() {
    let g = Fixture::new("rollback");
    write_pair(&g.pair(b"D1", b"L1", false), no_injection()).unwrap();
    let err = write_pair(&g.pair(b"D2", b"L2", true), Some(WriteStep::PutLabels)).unwrap_err();
    assert!(err.message.contains(&g.lab.display().to_string()), "{}", err.message);
    assert_eq!(std::fs::read(&g.det).unwrap(), b"D1", "the old detector was put back from memory");
    assert_eq!(std::fs::read(&g.lab).unwrap(), b"L1");
    assert!(err.surviving.is_empty(), "{err:?}");
    assert_eq!(temps(&g.root), Vec::<String>::new());
    // the backup generation the failed overwrite made holds the labels it was about to replace
    assert_eq!(std::fs::read(prev_path(&g.lab)).unwrap(), b"L1");
}

#[test]
fn a_first_time_write_whose_labels_fail_removes_the_detector_again() {
    let g = Fixture::new("rollback-first");
    let err = write_pair(&g.pair(b"D1", b"L1", false), Some(WriteStep::PutLabels)).unwrap_err();
    assert!(err.surviving.is_empty(), "{err:?}");
    assert!(!g.det.exists() && !g.lab.exists() && !prev_path(&g.lab).exists());
    assert_eq!(temps(&g.root), Vec::<String>::new());
}

#[test]
fn a_failed_rollback_names_the_files_that_survive() {
    let g = Fixture::new("rollback-fails");
    write_pair(&g.pair(b"D1", b"L1", false), no_injection()).unwrap();
    let err = write_pair(&g.pair(b"D2", b"L2", true), Some(WriteStep::PutLabelsThenRestore)).unwrap_err();
    assert!(err.message.contains("could not be put back"), "{}", err.message);
    assert!(err.surviving.contains(&g.det) && err.surviving.contains(&g.lab), "{err:?}");
    assert_eq!(std::fs::read(&g.det).unwrap(), b"D2", "the new detector stays: the caller is told which files to look at");
    assert_eq!(std::fs::read(&g.lab).unwrap(), b"L1", "the old labels are still there, with their copy");
    assert_eq!(std::fs::read(prev_path(&g.lab)).unwrap(), b"L1");
    assert_eq!(temps(&g.root), Vec::<String>::new());
}

/// An old label file that cannot be read (over the cap here; a mode of 000 below; an I/O error on a network share in
/// the field) is never replaced without its copy: the write is refused and every file stays as it was.
#[test]
fn an_unreadable_old_label_file_refuses_the_write_and_changes_nothing() {
    let g = Fixture::new("badlabels");
    write_pair(&g.pair(b"D1", b"L1", false), no_injection()).unwrap();
    write_pair(&g.pair(b"D2", b"L2", true), no_injection()).unwrap(); // the .prev generation now holds L1
    // one byte over the read cap (a sparse file: nothing is written for the zeros)
    std::fs::remove_file(&g.lab).unwrap();
    std::fs::File::create(&g.lab).unwrap().set_len(MAX_LABEL_BYTES + 1).unwrap();
    let err = write_pair(&g.pair(b"D3", b"L3", true), no_injection()).unwrap_err();
    assert!(err.message.contains("cannot be read") && err.message.contains(&g.lab.display().to_string()), "{}", err.message);
    assert!(err.surviving.is_empty());
    assert_eq!(std::fs::read(&g.det).unwrap(), b"D2", "the detector was not replaced");
    assert_eq!(std::fs::read(prev_path(&g.lab)).unwrap(), b"L1", "the backup generation was not touched");
    assert_eq!(std::fs::metadata(&g.lab).unwrap().len(), MAX_LABEL_BYTES + 1, "the old label file was left as it was");
    assert_eq!(temps(&g.root), Vec::<String>::new());
    // and with the detector new: no detector is left without its labels
    std::fs::remove_file(&g.det).unwrap();
    let err = write_pair(&g.pair(b"D4", b"L4", false), no_injection()).unwrap_err();
    assert!(err.message.contains("cannot be read"), "{}", err.message);
    assert!(!g.det.exists());
    assert_eq!(temps(&g.root), Vec::<String>::new());
}

#[cfg(unix)]
#[test]
fn an_old_label_file_nobody_may_read_refuses_the_write() {
    use std::os::unix::fs::PermissionsExt;
    let g = Fixture::new("modezero");
    write_pair(&g.pair(b"D1", b"L1", false), no_injection()).unwrap();
    std::fs::set_permissions(&g.lab, std::fs::Permissions::from_mode(0o000)).unwrap();
    let readable = std::fs::read(&g.lab).is_ok();
    let r = write_pair(&g.pair(b"D2", b"L2", true), no_injection());
    std::fs::set_permissions(&g.lab, std::fs::Permissions::from_mode(0o600)).unwrap();
    if readable {
        lcc_testkit::skip!(System, "a file of mode 000 can be read (running as root?)");
        return;
    }
    assert!(r.unwrap_err().message.contains("cannot be read"));
    assert_eq!(std::fs::read(&g.det).unwrap(), b"D1");
    assert_eq!(std::fs::read(&g.lab).unwrap(), b"L1");
    assert_eq!(temps(&g.root), Vec::<String>::new());
}

#[test]
fn a_folder_where_the_old_label_file_should_be_refuses_the_write_too() {
    let g = Fixture::new("labelsdir");
    write_pair(&g.pair(b"D1", b"L1", false), no_injection()).unwrap();
    std::fs::remove_file(&g.lab).unwrap();
    std::fs::create_dir(&g.lab).unwrap();
    std::fs::write(g.lab.join("keep"), b"x").unwrap();
    let err = write_pair(&g.pair(b"D2", b"L2", true), no_injection()).unwrap_err();
    assert!(err.message.contains("cannot be read"), "{}", err.message);
    assert_eq!(std::fs::read(&g.det).unwrap(), b"D1", "the old detector stays");
    assert_eq!(std::fs::read(g.lab.join("keep")).unwrap(), b"x");
    assert_eq!(temps(&g.root), Vec::<String>::new());
}

#[cfg(unix)]
#[test]
fn a_symlink_at_the_label_destination_is_never_written_through() {
    // a link to a file elsewhere with no old pair: the first write refuses, the target is untouched
    let g = Fixture::new("labellink");
    let target = g.root.join("target.json");
    write(&target, b"theirs");
    std::fs::create_dir_all(g.lab.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&target, &g.lab).unwrap();
    assert!(write_pair(&g.pair(b"D1", b"L1", false), no_injection()).is_err());
    assert_eq!(std::fs::read(&target).unwrap(), b"theirs");
    assert!(!g.det.exists());
    assert_eq!(temps(&g.root), Vec::<String>::new());
    // and a link in the detector's place with `overwrite: false` is refused, not replaced
    let g = Fixture::new("detlink");
    let target = g.root.join("target.json");
    write(&target, b"theirs");
    std::os::unix::fs::symlink(&target, &g.det).unwrap();
    assert!(write_pair(&Pair { detector: &g.det, detector_bytes: b"D1", labels: None, overwrite: false }, no_injection()).is_err());
    assert_eq!(std::fs::read(&target).unwrap(), b"theirs");
    assert!(std::fs::symlink_metadata(&g.det).unwrap().file_type().is_symlink());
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

#[test]
fn what_is_trashed_is_what_emptying_recognises() {
    let names = ["Smoke", "Wheels up!", "é", "a-b c", &"x".repeat(64)];
    let stamp = trash_stamp(chrono::DateTime::from_timestamp(1_800_000_000, 7_000_000).unwrap());
    assert_eq!(stamp, "20270115T080000007");
    for name in names {
        let detector = format!("{DETECTOR_PREFIX}{}.json", file_stem(name));
        let label = format!("{}.json", file_stem(name));
        for n in [0, 1, 10, 9_999] {
            assert!(TrashOf::Detectors.holds(&trash_name(&detector, &stamp, n)), "{name} {n}");
            assert!(TrashOf::Labels.holds(&trash_name(&label, &stamp, n)), "{name} {n}");
            assert!(TrashOf::Labels.holds(&trash_name(&format!("{label}{PREV_SUFFIX}"), &stamp, n)), "{name} {n}");
            // the models folder knows detector files only; the other way round cannot be told apart, because a detector
            // called "detector …" has a label file whose name starts with `detector-`
            assert!(!TrashOf::Detectors.holds(&trash_name(&label, &stamp, n)), "{name} {n}");
        }
    }
    // the move itself writes names the reader accepts
    let f = Fixture::new("recognise");
    write_pair(&f.pair(b"D1", b"L1", false), no_injection()).unwrap();
    write_pair(&f.pair(b"D2", b"L2", true), no_injection()).unwrap();
    let moved = move_to_trash(&[f.det.clone(), f.lab.clone(), prev_path(&f.lab)], &trash_stamp(chrono::Utc::now())).unwrap();
    let name = |p: &Path| p.file_name().unwrap().to_str().unwrap().to_string();
    assert!(TrashOf::Detectors.holds(&name(&moved[0].1)));
    assert!(TrashOf::Labels.holds(&name(&moved[1].1)) && TrashOf::Labels.holds(&name(&moved[2].1)));
}

#[test]
fn near_miss_names_are_not_taken_for_trashed_files() {
    let det = format!("{DETECTOR_PREFIX}smoke-04d588cb.json");
    let ok = format!("{det}.20261216T101010000-0");
    assert!(TrashOf::Detectors.holds(&ok));
    for name in [
        det.clone(),
        format!("{det}.20261216T101010000"),
        format!("{det}.20261216T101010000-"),
        format!("{det}.20261216T101010000-10000"),
        format!("{det}.20261216T101010000-01"),
        format!("{det}.20261216T101010000--1"),
        format!("{det}.20261216T10101000-0"),
        format!("{det}.20261216T1010100000-0"),
        format!("{det}.20261216-101010000-0"),
        format!("{det}.2026121xT101010000-0"),
        format!("{det}.20261216T101010000-0.bak"),
        format!("{DETECTOR_PREFIX}smoke.json.20261216T101010000-0"),
        format!("{DETECTOR_PREFIX}-04d588cb.json.20261216T101010000-0"),
        format!("{DETECTOR_PREFIX}smoke-04d588c.json.20261216T101010000-0"),
        format!("{DETECTOR_PREFIX}smoke-04D588CB.json.20261216T101010000-0"),
        format!("{DETECTOR_PREFIX}smoke-04d588cb.txt.20261216T101010000-0"),
        ".20261216T101010000-0".to_string(),
        "é.20261216T101010000-0".to_string(),
        String::new(),
    ] {
        assert!(!TrashOf::Detectors.holds(&name), "{name:?}");
    }
    assert!(!TrashOf::Labels.holds("smoke-04d588cb.json.prev.prev.20261216T101010000-0"));
}
