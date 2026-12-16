//! User-trained detectors through `Session::execute` (spec 5.4): synthetic CLIP in dimension 4, programmatic photos with
//! stated capture times, vectors inserted straight into the store (no encoder, no photo files).

use std::path::PathBuf;

use lcc_catalog::{AlbumId, Filter, Op, Photo, Source};
use lcc_ml::detector::SplitMix64;

use super::*;

pub(super) fn temp_dir(tag: &str) -> lcc_testkit::TempDir {
    lcc_testkit::TempDir::new(&format!("lc-detect-{tag}"))
}

fn gauss(rng: &mut SplitMix64) -> f64 {
    let u1 = ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let u2 = ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// The class vectors of the round-trip criterion: two unit vectors 60 degrees apart, per-axis noise sd 0.1 added
/// before the vector is normalised.
fn class_vector(positive: bool, rng: &mut SplitMix64, noise: f64) -> Vec<f32> {
    let mut v = if positive { [1.0f64, 0.0, 0.0, 0.0] } else { [0.5, 0.75f64.sqrt(), 0.0, 0.0] };
    for x in v.iter_mut() {
        *x += noise * gauss(rng);
    }
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter().map(|x| (x / n) as f32).collect()
}

pub(super) struct Fx {
    pub s: Session,
    pub dir: lcc_testkit::TempDir,
    pub models: PathBuf,
    pub lib: PathBuf,
    next: u64,
    rng: SplitMix64,
    /// The folder the next photos are in (their file paths start with it).
    pub folder: String,
}

/// One burst to add: its class, its frames, its start (seconds since the epoch) and whether to embed it.
#[derive(Clone, Copy)]
pub(super) struct Burst {
    pub positive: bool,
    pub frames: usize,
    pub start: i64,
    pub embed: bool,
    /// Whether the photos have a stated capture time (else the folder groups them).
    pub dated: bool,
}

impl Fx {
    /// A library on disk with the synthetic CLIP installed and its store attached; no photos.
    pub(super) fn new(tag: &str) -> Fx {
        let dir = temp_dir(tag);
        let models = dir.join("ml-models");
        let src = dir.join("clip-src");
        lcc_ml::Clip::write_synthetic_dir(&src, "test-clip").unwrap();
        let mut s = Session::new().with_fs();
        s.ml_models_dir = Some(models.clone());
        let lib = dir.join("lib");
        s.open_library(&lib, false).unwrap();
        s.execute("ml.models.install", &json!({"path": src.to_string_lossy(), "acknowledged": true})).unwrap();
        s.ml_attach_store().unwrap();
        Fx { s, models, lib, dir, next: 1, rng: SplitMix64::new(77), folder: "/lib".into() }
    }

    /// Adds the bursts (one commit) and returns each burst's photo ids. Embeds the ones asked for.
    pub(super) fn bursts(&mut self, spec: &[Burst]) -> Vec<Vec<u64>> {
        let mut ops = Vec::new();
        let mut out = Vec::new();
        let mut embeds: Vec<(u64, u64, Vec<f32>)> = Vec::new();
        for b in spec {
            let mut ids = Vec::new();
            for i in 0..b.frames {
                let id = self.next;
                self.next += 1;
                let secs = b.start + i as i64;
                let captured = chrono::DateTime::from_timestamp(secs, 0).unwrap().format("%Y-%m-%dT%H:%M:%S").to_string();
                let name = format!("p{id}.jpg");
                let photo =
                    Photo::new(PhotoId(id), Source::File { path: format!("{}/{name}", self.folder) }, &name, "JPEG", 16, 16, "2026-01-01T00:00:00");
                if b.embed {
                    let fp = super::super::photo_fingerprint(&photo);
                    embeds.push((id, fp, class_vector(b.positive, &mut self.rng, 0.1)));
                }
                ops.push(Op::AddPhoto { photo: Box::new(photo) });
                if b.dated {
                    ops.push(Op::SetCaptured { id: PhotoId(id), captured: Some(captured) });
                }
                ids.push(id);
            }
            out.push(ids);
        }
        self.s.commit("add photos", Op::Batch { ops }).unwrap();
        let store = self.s.ml.store.as_mut().unwrap();
        for (id, fp, v) in embeds {
            store.insert(id, fp, v).unwrap();
        }
        out
    }

    /// `n` bursts of each class, `per` frames each, 1000 s apart, all embedded: positives first.
    pub(super) fn labelled(&mut self, n: usize, per: usize) -> (Vec<u64>, Vec<u64>) {
        let mut spec = Vec::new();
        for g in 0..n {
            spec.push(Burst { positive: true, frames: per, start: 1_800_000_000 + g as i64 * 1000, embed: true, dated: true });
        }
        for g in 0..n {
            spec.push(Burst { positive: false, frames: per, start: 1_800_000_000 + (n + g) as i64 * 1000, embed: true, dated: true });
        }
        let ids = self.bursts(&spec);
        (ids[..n].concat(), ids[n..].concat())
    }

    pub(super) fn run(&mut self, id: &str, p: Value) -> Value {
        self.s.execute(id, &p).unwrap_or_else(|e| panic!("{id}: {e}"))
    }

    /// `detector.fit` on listed ids, waiting; the status.
    pub(super) fn fit(&mut self, name: &str, pos: &[u64], neg: &[u64]) -> Value {
        self.run("detector.fit", json!({"name": name, "positives": {"ids": pos}, "negatives": {"ids": neg}, "wait": true}))
    }

    pub(super) fn fit_overwrite(&mut self, name: &str, pos: &[u64], neg: &[u64]) -> Value {
        self.run("detector.fit", json!({"name": name, "positives": {"ids": pos}, "negatives": {"ids": neg}, "overwrite": true, "wait": true}))
    }

    pub(super) fn detector_file(&self, name: &str) -> PathBuf {
        files::detector_path(&self.models, name)
    }

    pub(super) fn labels_file(&self, name: &str) -> PathBuf {
        files::labels_path(&self.lib, name)
    }
}

pub(super) fn wait_for(mut cond: impl FnMut() -> bool) {
    let start = std::time::Instant::now();
    while !cond() {
        assert!(start.elapsed() < Duration::from_secs(10), "timed out");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn no_row(s: &Session) -> bool {
    s.activity.list().iter().all(|t| t.kind != ROW_KIND)
}

// ----- the command path end to end (criteria 1, 10)

#[test]
fn fit_list_apply_commit_and_remove_end_to_end() {
    let mut fx = Fx::new("e2e");
    let (pos, neg) = fx.labelled(12, 10);
    let st = fx.fit("Smoke", &pos, &neg);
    assert_eq!(st["refused"], false, "{st}");
    assert_eq!(st["state"], "done", "{st}");
    let report = &st["result"];
    assert_eq!(report["restricted"], false, "{st}");
    assert_eq!(report["smallData"], true, "12 groups per class stays in small-data mode: {st}");
    assert_eq!(report["labelsSaved"], true, "{st}");
    assert_eq!(report["scoresUncalibrated"], true);
    for f in report["folds"].as_array().unwrap() {
        assert!(f["ap"].as_f64().unwrap() >= 0.99, "{f}");
    }
    assert!(fx.detector_file("Smoke").is_file() && fx.labels_file("Smoke").is_file());
    wait_for(|| no_row(&fx.s));

    let l = fx.run("detector.list", json!({}));
    assert_eq!(l["detectors"][0]["name"], "Smoke", "{l}");
    assert_eq!(l["detectors"][0]["labels"], true);
    assert_eq!(l["detectors"][0]["stale"], false);
    let info = fx.run("detector.info", json!({"name": "smoke"}));
    assert_eq!(info["detector"]["name"], "Smoke", "{info}");
    assert!(info["report"]["folds"].is_array());

    let all: Vec<u64> = pos.iter().chain(&neg).copied().collect();
    let st = fx.run("detector.apply", json!({"name": "Smoke", "ids": all, "wait": true}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["counts"]["scored"], 240, "{st}");
    let ranked = fx.run("detector.status", json!({"job": st["job"], "include": "ranked", "limit": 1000}));
    let list = ranked["result"]["ranked"].as_array().unwrap();
    assert_eq!(list.len(), 240);
    let first_neg = list.iter().position(|r| neg.contains(&r["id"].as_u64().unwrap())).unwrap();
    assert!(list[..first_neg].iter().all(|r| pos.contains(&r["id"].as_u64().unwrap())), "every positive outranks every negative");
    assert_eq!(first_neg, 120);
    assert_eq!(list[0]["trained"], true);

    let c = fx.run("detector.commit", json!({"into": {"album": "Found"}, "top": 5}));
    assert_eq!(c["album"]["name"], "Found", "{c}");
    assert_eq!(c["added"], 5);
    assert_eq!(c["truncated"], true);
    let album = AlbumId(c["album"]["id"].as_u64().unwrap());
    let members = fx.s.catalog.album_photos(album);
    let top5: Vec<u64> = list[..5].iter().map(|r| r["id"].as_u64().unwrap()).collect();
    assert_eq!(members.iter().map(|p| p.0).collect::<Vec<_>>(), top5, "in score order");

    let r = fx.run("detector.remove", json!({"name": "Smoke"}));
    assert_eq!(r["removed"].as_array().unwrap().len(), 2, "{r}");
    assert!(fx.run("detector.list", json!({}))["detectors"].as_array().unwrap().is_empty());
}

#[test]
fn an_in_memory_library_fits_without_a_label_file() {
    let dir = temp_dir("memory");
    let models = dir.join("ml-models");
    let src = dir.join("clip-src");
    lcc_ml::Clip::write_synthetic_dir(&src, "test-clip").unwrap();
    let mut s = Session::new();
    s.ml_models_dir = Some(models.clone());
    s.execute("ml.models.install", &json!({"path": src.to_string_lossy(), "acknowledged": true})).unwrap();
    let mut fx = Fx { s, models, lib: dir.join("none"), dir, next: 1, rng: SplitMix64::new(3), folder: "/lib".into() };
    fx.s.ml_attach_store().unwrap();
    let (pos, neg) = fx.labelled(12, 10);
    let st = fx.fit("Mem", &pos, &neg);
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["result"]["labelsSaved"], false, "{st}");
    assert!(fx.detector_file("Mem").is_file());
    assert!(!fx.lib.exists());
}

// ----- helpers for the rest

fn refused(v: &Value) -> &str {
    assert_eq!(v["refused"], true, "{v}");
    v["fault"].as_str().unwrap()
}

fn all(pos: &[u64], neg: &[u64]) -> Vec<u64> {
    pos.iter().chain(neg).copied().collect()
}

/// A detector file rewritten by `edit`.
fn edit_detector(fx: &Fx, name: &str, edit: impl FnOnce(&mut files::DetectorFile)) {
    let path = fx.detector_file(name);
    let mut f = files::read_detector(&path).unwrap();
    edit(&mut f);
    std::fs::write(&path, files::detector_bytes(&f).unwrap()).unwrap();
}

/// Occupies the detector queue's worker until the returned flag is set.
fn gate(fx: &mut Fx, key: &str) -> Arc<AtomicBool> {
    let release = Arc::new(AtomicBool::new(false));
    let (r, started) = (Arc::clone(&release), Arc::new(AtomicBool::new(false)));
    let st = Arc::clone(&started);
    fx.s.detect_queue()
        .submit(Job::new(key, move |ctx: &Ctx| -> Result<DetectOutput, JobError> {
            st.store(true, Ordering::SeqCst);
            while !r.load(Ordering::SeqCst) {
                ctx.check()?;
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(DetectOutput::Fault { fault: DetectorFault::Lost, message: "gate".into(), details: None })
        }))
        .unwrap();
    wait_for(|| started.load(Ordering::SeqCst));
    release
}

// ----- boundaries and ambiguity (criteria 2, 3, 15)

#[test]
fn parameters_are_checked_before_any_side_effect_and_never_make_the_queue() {
    let mut fx = Fx::new("params");
    for (cmd, bad) in [
        ("detector.fit", json!(null)),
        ("detector.fit", json!({})),
        ("detector.fit", json!({"name": "x", "positives": {"ids": [1]}})),
        ("detector.fit", json!({"name": "a|b", "positives": {"ids": [1]}, "negatives": {"ids": [2]}})),
        ("detector.fit", json!({"name": "x", "positives": {"ids": [1]}, "negatives": {"ids": [2]}, "prevalence": 0})),
        ("detector.fit", json!({"name": "x", "positives": {"ids": [1]}, "negatives": {"ids": [2]}, "prevalence": 1})),
        ("detector.fit", json!({"name": "x", "positives": {"ids": [1]}, "negatives": {"ids": [2]}, "overwritee": true})),
        ("detector.fit", json!({"name": "x", "positives": {"ids": [1], "bogus": 1}, "negatives": {"ids": [2]}})),
        ("detector.fit", json!({"name": "x", "positives": {"random": {"count": 1, "from": {"ids": [1]}}}, "negatives": {"ids": [2]}})),
        ("detector.refit", json!(null)),
        ("detector.apply", json!(null)),
        ("detector.apply", json!({"name": "x"})),
        ("detector.apply", json!({"name": "x", "ids": []})),
        ("detector.apply", json!({"name": "x", "album": "a", "path": "/p"})),
        ("detector.apply", json!({"name": "x", "ids": [1], "excludeRejectedd": true})),
        ("detector.show", json!({"top": 0})),
        ("detector.show", json!({"top": 20001})),
        ("detector.show", json!({"minScore": 0})),
        ("detector.show", json!({"minScore": 1})),
        ("detector.show", json!({"minScore": 1.5})),
        ("detector.commit", json!(null)),
        ("detector.commit", json!({})),
        ("detector.commit", json!({"into": {}, "top": 0})),
        ("detector.status", json!({"limit": 0})),
        ("detector.status", json!({"limit": 1001})),
        ("detector.status", json!({"include": "all"})),
        ("detector.info", json!(null)),
        ("detector.remove", json!(null)),
        ("detector.rename", json!({"name": "x"})),
        ("detector.discard", json!({"kind": "both"})),
        ("detector.list", json!({"x": 1})),
        ("detector.emptyTrash", json!(null)),
        ("detector.emptyTrash", json!({})),
        ("detector.emptyTrash", json!({"confirm": false})),
        ("detector.emptyTrash", json!({"confirm": "true"})),
        ("detector.emptyTrash", json!({"confirm": 1})),
        ("detector.emptyTrash", json!({"confirm": true, "all": true})),
    ] {
        assert!(fx.s.execute(cmd, &bad).is_err(), "{cmd} {bad} must be a command error");
    }
    assert!(fx.s.ml.detect.queue().is_none(), "no queue, no thread for any of those");
    assert!(fx.s.ml.detect.jobs.is_empty());
    // the valid empty calls
    assert_eq!(fx.run("detector.list", json!({}))["refused"], false);
    assert_eq!(refused(&fx.run("detector.status", json!({}))), "NoSuchJob");
    assert_eq!(fx.run("detector.discard", json!({}))["discarded"], json!([]));
    assert!(fx.s.ml.detect.queue().is_none());
    assert_eq!(std::fs::read_dir(&fx.models).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("detector")).count(), 0);
}

#[test]
fn a_name_of_64_points_is_fine_and_65_is_not() {
    let mut fx = Fx::new("names");
    let (pos, neg) = fx.labelled(12, 10);
    let long = "é".repeat(64);
    assert_eq!(fx.fit(&long, &pos, &neg)["state"], "done");
    assert!(fx.s.execute("detector.fit", &json!({"name": "é".repeat(65), "positives": {"ids": pos}, "negatives": {"ids": neg}})).is_err());
}

#[test]
fn the_minimums_and_the_accounting_hold_with_stale_and_unindexed_photos_injected() {
    let mut fx = Fx::new("accounting");
    let (pos, neg) = fx.labelled(12, 10);
    // three unindexed photos, a deleted one, a local one, an unknown id, duplicates
    let extra = fx.bursts(&[Burst { positive: true, frames: 3, start: 1_900_000_000, embed: false, dated: true }]).remove(0);
    let deleted = fx.bursts(&[Burst { positive: true, frames: 1, start: 1_900_100_000, embed: true, dated: true }]).remove(0)[0];
    fx.s.commit("del", Op::SetDeleted { id: PhotoId(deleted), deleted: true }).unwrap();
    let mut p = pos.clone();
    p.extend(&extra);
    p.push(deleted);
    p.push(999_999);
    p.push(pos[0]);
    p.push(pos[0]);
    // a stale vector: the photo's fingerprint no longer matches the store's record
    let stale = pos[1];
    fx.s.ml.store.as_mut().unwrap().insert(stale, 12345, vec![1.0, 0.0, 0.0, 0.0]).unwrap();
    let st = fx.fit("Acct", &p, &neg);
    assert_eq!(st["state"], "done", "{st}");
    let c = &st["counts"]["positives"];
    assert_eq!(c["requested"], p.len(), "{c}");
    let sum: u64 =
        ["featurised", "notIndexed", "skippedLocal", "skippedDeleted", "unknownIds", "duplicates"].iter().map(|k| c[*k].as_u64().unwrap()).sum();
    assert_eq!(sum, p.len() as u64, "{c}");
    assert_eq!(
        (
            c["notIndexed"].as_u64().unwrap(),
            c["skippedDeleted"].as_u64().unwrap(),
            c["unknownIds"].as_u64().unwrap(),
            c["duplicates"].as_u64().unwrap()
        ),
        (4, 1, 1, 2),
        "{c}"
    );
    // the refusals carry the same equation
    let r = fx.run("detector.fit", json!({"name": "Few", "positives": {"ids": &pos[..10]}, "negatives": {"ids": &neg}}));
    assert_eq!(refused(&r), "TooFewExamples");
    assert_eq!(r["details"]["positives"]["requested"], 10);
    // 20 frames from one burst: enough frames, one group
    let one = fx.bursts(&[Burst { positive: true, frames: 20, start: 1_950_000_000, embed: true, dated: true }]).remove(0);
    let r = fx.run("detector.fit", json!({"name": "One", "positives": {"ids": one}, "negatives": {"ids": &neg}}));
    assert_eq!(refused(&r), "TooFewGroups");
    assert!(!fx.detector_file("One").exists() && fx.s.ml.detect.queue().is_some());
}

#[test]
fn overlapping_classes_an_existing_name_and_random_negatives() {
    let mut fx = Fx::new("overlap");
    let (pos, neg) = fx.labelled(12, 10);
    let r = fx.run("detector.fit", json!({"name": "O", "positives": {"ids": &pos}, "negatives": {"ids": all(&neg, &pos[..2])}}));
    assert_eq!(refused(&r), "OverlappingClasses");
    assert!(r["message"].as_str().unwrap().contains('2'));
    assert_eq!(fx.fit("N", &pos, &neg)["state"], "done");
    let r = fx.run("detector.fit", json!({"name": "n", "positives": {"ids": &pos}, "negatives": {"ids": &neg}}));
    assert_eq!(refused(&r), "NameTaken", "names differ only in case");
    // random negatives: drawn from the eligible photos of `from`, away from the positives; a shortfall is reported
    let st = fx.run(
        "detector.fit",
        json!({"name": "R", "positives": {"ids": &pos}, "negatives": {"random": {"count": 500, "from": {"ids": all(&pos, &neg)}}}, "wait": true, "seed": 3}),
    );
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["counts"]["randomShortfall"], 500 - 120, "{st}");
    assert_eq!(st["counts"]["negatives"]["requested"], 120);
    let labels = files::read_labels(&fx.labels_file("R")).unwrap();
    assert_eq!(labels.random_shortfall, Some(380));
    assert_eq!(labels.sources["negatives"]["random"]["drawn"].as_array().unwrap().len(), 120, "frozen to the ids drawn");
}

#[test]
fn scopes_album_folder_intersection_and_the_cap() {
    let mut fx = Fx::new("scopes");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("S", &pos, &neg);
    let everything = all(&pos, &neg);
    // a collection of 30 photos
    fx.run("library.select", json!({"ids": &everything[..30], "active": everything[0]}));
    let album = fx.run("album.create", json!({"name": "Thirty", "addSelected": true}))["id"].as_u64().unwrap();
    let a = fx.run("detector.apply", json!({"name": "S", "album": "Thirty", "wait": true}));
    assert_eq!(a["counts"]["named"], 30, "{a}");
    assert_eq!(a["counts"]["scored"], 30);
    // ids with the album: the intersection; the rest is outsideScope
    let b = fx.run("detector.apply", json!({"name": "S", "album": album, "ids": &everything[20..50], "wait": true}));
    assert_eq!(b["counts"]["named"], 30);
    assert_eq!(b["counts"]["scored"], 10, "{b}");
    assert_eq!(b["counts"]["outsideScope"], 20);
    // a folder: all photos live in /lib; recursive or not
    let c = fx.run("detector.apply", json!({"name": "S", "path": "/lib", "wait": true}));
    assert_eq!(c["counts"]["scored"], 240, "{c}");
    let d = fx.run("detector.apply", json!({"name": "S", "path": "/lib", "recursive": true, "wait": true}));
    assert_eq!(d["counts"]["scored"], 240);
    // no such album or two of one name: command errors
    assert!(fx.s.execute("detector.apply", &json!({"name": "S", "album": "Nope"})).is_err());
    fx.run("album.create", json!({"name": "Thirty"}));
    assert!(fx.s.execute("detector.apply", &json!({"name": "S", "album": "Thirty"})).unwrap_err().to_string().contains("ambiguous"));
    // the scope cap, lowered: at, below, above
    fx.s.ml.detect.limits.max_scope = 10;
    for (n, ok) in [(9usize, true), (10, true), (11, false)] {
        let r = fx.run("detector.apply", json!({"name": "S", "ids": &everything[..n], "wait": true}));
        assert_eq!(r["refused"] == false, ok, "{n}: {r}");
        if !ok {
            assert_eq!(refused(&r), "ScopeTooLarge");
        }
    }
    // a scope that is all skipped finishes done with zero scored
    let gone = fx.bursts(&[Burst { positive: true, frames: 2, start: 2_000_000_000, embed: false, dated: true }]).remove(0);
    let r = fx.run("detector.apply", json!({"name": "S", "ids": gone, "wait": true}));
    assert_eq!(
        (r["state"].as_str().unwrap(), r["counts"]["scored"].as_u64().unwrap(), r["counts"]["notIndexed"].as_u64().unwrap()),
        ("done", 0, 2),
        "{r}"
    );
    assert_eq!(refused(&fx.run("detector.show", json!({}))), "NothingToShow");
    assert!(fx.s.execute("detector.commit", &json!({"into": {}})).unwrap_err().to_string().contains("NothingToCommit"));
}

#[test]
fn excluded_rejects_and_trained_flags_follow_the_label_file() {
    let mut fx = Fx::new("trained");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("T", &pos, &neg);
    // frames 30 s after a trained burst's end are near it only through the chain (not here: bursts are 1000 s apart)
    let fresh = fx.bursts(&[Burst { positive: true, frames: 3, start: 2_100_000_000, embed: true, dated: true }]).remove(0);
    let near = fx.bursts(&[Burst { positive: true, frames: 1, start: 1_800_000_000 + 10 + 10, embed: true, dated: true }]).remove(0);
    let scope = all(&all(&pos, &neg), &all(&fresh, &near));
    let r = fx.run("detector.apply", json!({"name": "T", "ids": &scope, "wait": true}));
    let ranked = fx.run("detector.status", json!({"job": r["job"], "include": "ranked"}))["result"]["ranked"].clone();
    let get = |id: u64| ranked.as_array().unwrap().iter().find(|x| x["id"] == id).unwrap().clone();
    assert_eq!(get(pos[0])["trained"], true);
    assert_eq!(get(fresh[0])["trained"], false);
    assert_eq!(get(fresh[0])["nearTrained"], false);
    // the burst starts at +0..9 s; the new photo sits 20 s after the first trained frame: the chain of trained frames
    // (10 frames, 1 s apart) ends 9 s in, so a photo at +20 s is 11 s away: not near
    assert_eq!(get(near[0])["nearTrained"], false);
    let r2 = fx.run("detector.apply", json!({"name": "T", "ids": &scope, "excludeTrained": true, "wait": true}));
    assert_eq!(r2["result"]["excludedTrained"], 240, "{r2}");
    assert_eq!(r2["counts"]["scored"], 244);
    // no label file in this library: both flags are null, excludeTrained is ignored
    std::fs::remove_file(fx.labels_file("T")).unwrap();
    let r3 = fx.run("detector.apply", json!({"name": "T", "ids": &scope, "excludeTrained": true, "wait": true}));
    let ranked = fx.run("detector.status", json!({"job": r3["job"], "include": "ranked"}))["result"]["ranked"].clone();
    assert_eq!(ranked.as_array().unwrap().len(), 244);
    assert!(ranked[0]["trained"].is_null() && ranked[0]["nearTrained"].is_null());
    assert!(r3["result"].get("excludedTrained").is_none());
}

#[test]
fn near_trained_follows_the_ten_second_chain() {
    let mut fx = Fx::new("near");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("Near", &pos, &neg);
    // the first trained burst spans +0..+9 s; photos at +19 (10 s after its last frame), +30 (11 s after +19), and
    // one reached only through the first
    let base = 1_800_000_000i64;
    let ids: Vec<u64> = fx
        .bursts(&[
            Burst { positive: true, frames: 1, start: base + 19, embed: true, dated: true },
            Burst { positive: true, frames: 1, start: base + 28, embed: true, dated: true },
            Burst { positive: true, frames: 1, start: base + 500, embed: true, dated: true },
        ])
        .concat();
    let r = fx.run("detector.apply", json!({"name": "Near", "ids": &ids, "wait": true}));
    let ranked = fx.run("detector.status", json!({"job": r["job"], "include": "ranked"}))["result"]["ranked"].clone();
    let near = |id: u64| ranked.as_array().unwrap().iter().find(|x| x["id"] == id).unwrap()["nearTrained"].clone();
    assert_eq!(near(ids[0]), true, "10 s from the last trained frame");
    assert_eq!(near(ids[1]), true, "9 s from +19, which is in the chain: the chain rule carries it");
    assert_eq!(near(ids[2]), false);
}

// ----- stale detectors, labels, restricted (criteria 3, 4, 13, 17)

#[test]
fn a_stale_tag_refuses_apply_and_refit_rebuilds_a_stale_pipeline_needs_acknowledgement() {
    let mut fx = Fx::new("stale");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("Stale", &pos, &neg);
    // another model selected: the vectors of the old tag are gone from the store (it reloads for the new tag)
    let src2 = fx.dir.join("clip-src2");
    lcc_ml::Clip::write_synthetic_dir(&src2, "test-clip-2").unwrap();
    fx.run("ml.models.install", json!({"path": src2.to_string_lossy(), "acknowledged": true}));
    fx.run("ml.models.select", json!({"id": "test-clip-2"}));
    let l = fx.run("detector.list", json!({}));
    assert_eq!(l["detectors"][0]["stale"], true, "{l}");
    assert_eq!(l["detectors"][0]["staleReason"], "tag");
    let r = fx.run("detector.apply", json!({"name": "Stale", "ids": &pos[..5], "wait": true}));
    assert_eq!(refused(&r), "StaleDetector", "{r}");
    assert!(r["message"].as_str().unwrap().contains("test-clip"));
    // refit onto the new tag needs vectors for it: index them (inserted by hand), then it rebuilds
    let r = fx.run("detector.refit", json!({"name": "Stale", "wait": true}));
    assert_eq!(refused(&r), "TooFewExamples", "nothing is indexed for the new model yet: {r}");
    fx.s.ml_attach_store().unwrap();
    let mut rng = SplitMix64::new(5);
    let fps: Vec<(u64, bool, u64)> = all(&pos, &neg)
        .iter()
        .map(|id| (*id, pos.contains(id), super::super::photo_fingerprint(fx.s.catalog.photo(PhotoId(*id)).unwrap())))
        .collect();
    for (id, p, fp) in fps {
        fx.s.ml.store.as_mut().unwrap().insert(id, fp, class_vector(p, &mut rng, 0.1)).unwrap();
    }
    let st = fx.run("detector.refit", json!({"name": "Stale", "wait": true}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(fx.run("detector.list", json!({}))["detectors"][0]["stale"], false);
    assert_eq!(fx.run("detector.apply", json!({"name": "Stale", "ids": &pos[..5], "wait": true}))["state"], "done");
    // pipeline-stale: apply and refit refuse, acknowledgement stamps the current version
    edit_detector(&fx, "Stale", |f| f.pipeline_version = "old".into());
    assert_eq!(refused(&fx.run("detector.apply", json!({"name": "Stale", "ids": &pos[..5]}))), "StaleDetector");
    assert_eq!(refused(&fx.run("detector.refit", json!({"name": "Stale"}))), "StaleDetector");
    let st = fx.run("detector.refit", json!({"name": "Stale", "acknowledgeRebuilt": true, "wait": true}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(files::read_detector(&fx.detector_file("Stale")).unwrap().pipeline_version, PIPELINE_VERSION);
}

#[test]
fn refit_equals_fit_on_the_edited_labels_and_a_changed_fingerprint_keeps_the_label_out_of_training() {
    let mut fx = Fx::new("refit");
    let (pos, neg) = fx.labelled(16, 8);
    assert_eq!(refused(&fx.run("detector.refit", json!({"name": "None"}))), "NoSuchDetector");
    fx.fit("Re", &pos[..100], &neg);
    let st = fx.run(
        "detector.refit",
        json!({"name": "Re", "add": {"positives": {"ids": &pos[100..]}}, "remove": {"negatives": {"ids": &neg[..8]}}, "wait": true}),
    );
    assert_eq!(st["state"], "done", "{st}");
    let refit = files::read_detector(&fx.detector_file("Re")).unwrap();
    fx.fit_overwrite("Direct", &pos, &neg[8..]);
    let direct = files::read_detector(&fx.detector_file("Direct")).unwrap();
    for (a, b) in refit.head.weights.iter().zip(&direct.head.weights) {
        assert!((f64::from(*a) - f64::from(*b)).abs() < 1e-9);
    }
    assert!(!st["result"]["smallData"].as_bool().unwrap(), "16 groups per class, 128 frames: the inner search ran");
    assert_ne!(refit.fit_id, direct.fit_id);
    // a photo whose file changed: its label stays, as it was made, and the photo is left out of the training
    let victim = pos[3];
    fx.s.commit(
        "changed on disk",
        Op::SetContent {
            id: PhotoId(victim),
            width: 16,
            height: 16,
            file_size: 999,
            content_hash: Some("deadbeef".into()),
            preview_only: None,
            preview_checked: String::new(),
        },
    )
    .unwrap();
    let st = fx.run("detector.refit", json!({"name": "Re", "wait": true}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["counts"]["positives"]["changedFingerprint"], 1, "the changed photo is counted apart: {st}");
    assert_eq!(st["counts"]["positives"]["notIndexed"], 0, "{st}");
    assert!(files::read_labels(&fx.labels_file("Re")).unwrap().positives.iter().any(|(i, _)| *i == victim));
    // no label file in this library
    std::fs::remove_file(fx.labels_file("Re")).unwrap();
    assert_eq!(refused(&fx.run("detector.refit", json!({"name": "Re"}))), "NoLabelFile");
}

#[test]
fn a_label_file_of_another_fit_is_stale_until_adopted() {
    let mut fx = Fx::new("adopt");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("A", &pos, &neg);
    let mut l = files::read_labels(&fx.labels_file("A")).unwrap();
    l.fit_id = "00ff".into();
    std::fs::write(fx.labels_file("A"), files::label_bytes(&l).unwrap()).unwrap();
    assert_eq!(refused(&fx.run("detector.refit", json!({"name": "A"}))), "StaleLabelFile");
    let st = fx.run("detector.refit", json!({"name": "A", "adoptLabels": true, "wait": true}));
    assert_eq!(st["state"], "done", "{st}");
    let (d, l) = (files::read_detector(&fx.detector_file("A")).unwrap(), files::read_labels(&fx.labels_file("A")).unwrap());
    assert_eq!(d.fit_id, l.fit_id, "a new shared fit id");
    // the same detector without trained flags: the stale label file is not used for them
    let r = fx.run("detector.apply", json!({"name": "A", "ids": &pos[..3], "wait": true}));
    assert_eq!(r["refused"], false);
}

#[test]
fn restricted_is_recorded_inherited_and_only_cleared_by_an_explicit_false() {
    let mut fx = Fx::new("restricted");
    let (pos, neg) = fx.labelled(12, 10);
    let fit = |fx: &mut Fx, extra: Value| {
        let mut p = json!({"name": "Art", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "wait": true});
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        fx.run("detector.fit", p)
    };
    let st = fit(&mut fx, json!({"restricted": true}));
    assert_eq!(st["result"]["restricted"], true, "{st}");
    assert!(files::read_detector(&fx.detector_file("Art")).unwrap().restricted);
    assert!(files::read_labels(&fx.labels_file("Art")).unwrap().restricted, "both files");
    assert_eq!(fx.run("detector.list", json!({}))["detectors"][0]["restricted"], true);
    assert_eq!(fx.run("detector.info", json!({"name": "Art"}))["restricted"], true);
    // overwrite with `restricted` omitted inherits
    let st = fit(&mut fx, json!({"overwrite": true}));
    assert_eq!(st["result"]["restricted"], true, "{st}");
    // refit always inherits
    let st = fx.run("detector.refit", json!({"name": "Art", "wait": true}));
    assert_eq!(st["result"]["restricted"], true);
    // rename keeps it
    fx.run("detector.rename", json!({"name": "Art", "to": "Art 2"}));
    assert!(files::read_detector(&fx.detector_file("Art 2")).unwrap().restricted);
    assert!(files::read_labels(&fx.labels_file("Art 2")).unwrap().restricted);
    fx.run("detector.rename", json!({"name": "Art 2", "to": "Art"}));
    // an explicit false on an overwrite clears it
    let st = fit(&mut fx, json!({"overwrite": true, "restricted": false}));
    assert_eq!(st["result"]["restricted"], false, "{st}");
    // a fresh fit with it omitted is false
    let st = fx.run("detector.fit", json!({"name": "Mine", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "wait": true}));
    assert_eq!(st["result"]["restricted"], false);
}

#[test]
fn hostile_files_on_disk_are_bad_file_results_not_panics() {
    let mut fx = Fx::new("hostile");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("H", &pos, &neg);
    let good = std::fs::read(fx.detector_file("H")).unwrap();
    for broken in [good[..good.len() / 2].to_vec(), b"{}".to_vec(), vec![b' '; (files::MAX_DETECTOR_BYTES + 1) as usize]] {
        std::fs::write(fx.detector_file("H"), &broken).unwrap();
        assert_eq!(refused(&fx.run("detector.info", json!({"name": "H"}))), "BadFile");
        assert_eq!(refused(&fx.run("detector.apply", json!({"name": "H", "ids": [1]}))), "BadFile");
        assert_eq!(refused(&fx.run("detector.refit", json!({"name": "H"}))), "BadFile");
        let l = fx.run("detector.list", json!({}));
        assert_eq!(l["skipped"][0]["fault"], "BadFile", "{l}");
        assert!(l["detectors"].as_array().unwrap().is_empty());
    }
    // overwriting a detector that cannot be read is refused: remove it first; remove works on a bad file
    assert_eq!(
        refused(&fx.run("detector.fit", json!({"name": "H", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "overwrite": true}))),
        "BadFile"
    );
    assert_eq!(fx.run("detector.remove", json!({"name": "H"}))["removed"].as_array().unwrap().len(), 2);
    assert_eq!(fx.fit("H", &pos, &neg)["state"], "done", "a removed name can be fitted again at once");
}

#[test]
fn the_write_protocol_failing_at_a_step_leaves_the_old_pair_through_the_job() {
    use files::WriteStep::*;
    for step in [StageDetector, StageLabels, CopyPrev, PutDetector, PutLabels] {
        let mut fx = Fx::new(&format!("wfail-{step:?}"));
        let (pos, neg) = fx.labelled(12, 10);
        fx.fit("W", &pos, &neg);
        let (d, l) = (std::fs::read(fx.detector_file("W")).unwrap(), std::fs::read(fx.labels_file("W")).unwrap());
        fx.s.ml.detect.seams.fail_write = Some(step);
        let st =
            fx.run("detector.fit", json!({"name": "W", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "overwrite": true, "wait": true}));
        assert_eq!(st["state"], "failed", "{step:?}: {st}");
        assert_eq!(st["error"]["fault"], "WriteFailed");
        assert_eq!(std::fs::read(fx.detector_file("W")).unwrap(), d, "{step:?}");
        assert_eq!(std::fs::read(fx.labels_file("W")).unwrap(), l, "{step:?}");
        assert!(fx.run("detector.apply", json!({"name": "W", "ids": &pos[..3], "wait": true}))["state"] == "done");
    }
}

// ----- remove, rename, trash (criteria 15, 17e)

#[test]
fn remove_is_recoverable_and_rename_moves_the_old_files_to_the_trash() {
    let mut fx = Fx::new("trash");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("Keep", &pos, &neg);
    fx.fit_overwrite("Keep", &pos, &neg); // makes a .prev
    let r = fx.run("detector.rename", json!({"name": "Keep", "to": "Moved"}));
    assert_eq!(r["renamed"]["to"], "Moved", "{r}");
    assert!(!fx.detector_file("Keep").exists() && fx.detector_file("Moved").is_file());
    assert!(files::prev_path(&fx.labels_file("Moved")).is_file(), "the backup generation moves with the labels");
    assert!(fx.models.join("trash").read_dir().unwrap().count() == 1 && fx.lib.join("detector-labels/trash").read_dir().unwrap().count() == 2);
    assert_eq!(files::read_detector(&fx.detector_file("Moved")).unwrap().name, "Moved");
    // another detector's name is refused
    fx.fit("Other", &pos, &neg);
    assert_eq!(refused(&fx.run("detector.rename", json!({"name": "Moved", "to": "other"}))), "NameTaken");
    // a case-only change rewrites the name in place and removes nothing
    let trash_before = fx.models.join("trash").read_dir().unwrap().count();
    fx.run("detector.rename", json!({"name": "Moved", "to": "MOVED"}));
    assert_eq!(files::read_detector(&fx.detector_file("Moved")).unwrap().name, "MOVED");
    assert_eq!(fx.models.join("trash").read_dir().unwrap().count(), trash_before);
    // list ignores trash; remove then restore by renaming back
    let r = fx.run("detector.remove", json!({"name": "moved"}));
    let removed = r["removed"].as_array().unwrap();
    assert_eq!(removed.len(), 3, "{r}");
    assert_eq!(fx.run("detector.list", json!({}))["detectors"].as_array().unwrap().len(), 1);
    for x in removed {
        let (from, to) = (x["file"].as_str().unwrap(), x["trashedTo"].as_str().unwrap());
        std::fs::rename(to, from).unwrap();
    }
    assert_eq!(fx.run("detector.info", json!({"name": "moved"}))["detector"]["name"], "MOVED");
    assert_eq!(fx.run("detector.apply", json!({"name": "Moved", "ids": &pos[..3], "wait": true}))["state"], "done");
    assert_eq!(refused(&fx.run("detector.remove", json!({"name": "Nope"}))), "NoSuchDetector");
}

#[test]
fn list_and_info_need_no_clip_model_and_the_models_folder_may_be_unset() {
    let mut fx = Fx::new("nomodel");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("M", &pos, &neg);
    fx.run("ml.models.select", json!({"id": null}));
    fx.run("ml.models.remove", json!({"id": "test-clip"}));
    let l = fx.run("detector.list", json!({}));
    assert_eq!(l["detectors"][0]["name"], "M", "{l}");
    assert!(l["detectors"][0]["stale"].is_null(), "{l}");
    assert_eq!(fx.run("detector.info", json!({"name": "M"}))["detector"]["name"], "M");
    // fit and apply need the model
    let e = fx.s.execute("detector.fit", &json!({"name": "X", "positives": {"ids": &pos}, "negatives": {"ids": &neg}})).unwrap_err();
    assert_eq!(e.kind(), crate::ErrorKind::ModelMissing(AiModel::Clip), "{e}");
    // an unset models folder
    fx.s.ml_models_dir = None;
    assert_eq!(refused(&fx.run("detector.list", json!({}))), "ModelsFolderUnset");
    assert_eq!(refused(&fx.run("detector.info", json!({"name": "M"}))), "ModelsFolderUnset");
}

// ----- jobs: cancel, rows, headless drain, mid-job changes (criteria 8, 9, 14)

#[test]
fn a_job_finishes_without_ml_pump_and_the_row_goes_by_itself() {
    let mut fx = Fx::new("headless");
    let (pos, neg) = fx.labelled(12, 10);
    let r = fx.run("detector.fit", json!({"name": "Bg", "positives": {"ids": &pos}, "negatives": {"ids": &neg}}));
    assert_eq!(r["refused"], false);
    let job = r["job"].as_u64().unwrap();
    assert!(r["taskId"].is_u64(), "{r}");
    wait_for(|| fx.run("detector.status", json!({"job": job}))["state"] == "done");
    wait_for(|| no_row(&fx.s));
    assert_eq!(fx.run("detector.status", json!({}))["job"], job, "no job means the latest");
}

#[test]
fn cancelling_a_queued_job_by_its_row_leaves_nothing_and_does_not_touch_pause() {
    let mut fx = Fx::new("cancel-queued");
    let (pos, neg) = fx.labelled(12, 10);
    fx.s.ml.paused_by_user = true;
    let release = gate(&mut fx, "gate");
    let r = fx.run("detector.fit", json!({"name": "Q", "positives": {"ids": &pos}, "negatives": {"ids": &neg}}));
    let job = r["job"].as_u64().unwrap();
    assert_eq!(fx.run("detector.status", json!({"job": job}))["state"], "queued");
    let row = fx.s.activity.list().into_iter().find(|t| t.kind == ROW_KIND).expect("the row").id;
    assert_eq!(row, r["taskId"].as_u64().unwrap());
    // a second job while one waits: JobRunning
    assert_eq!(refused(&fx.run("detector.apply", json!({"name": "Q", "ids": [1]}))), "JobRunning");
    fx.run("activity.cancel", json!({"id": row}));
    wait_for(|| fx.run("detector.status", json!({"job": job}))["state"] == "cancelled");
    release.store(true, Ordering::SeqCst);
    wait_for(|| no_row(&fx.s));
    assert!(!fx.detector_file("Q").exists() && !fx.labels_file("Q").exists());
    assert!(fx.s.ml.paused_by_user, "pause is not touched");
    assert_eq!(std::fs::read_dir(&fx.models).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".tmp")).count(), 0);
}

#[test]
fn a_running_job_sees_the_cancel_and_ml_pause_does_not_delay_it() {
    let mut fx = Fx::new("cancel-running");
    let (pos, neg) = fx.labelled(16, 8);
    fx.run("ml.pause", json!({}));
    let r = fx.run("detector.fit", json!({"name": "C", "positives": {"ids": &pos}, "negatives": {"ids": &neg}}));
    let job = r["job"].as_u64().unwrap();
    fx.run("activity.cancel", json!({"id": r["taskId"]}));
    wait_for(|| matches!(fx.run("detector.status", json!({"job": job}))["state"].as_str(), Some("cancelled" | "done")));
    // whichever it was (a tiny fit can finish first), a cancelled job left no files
    if fx.run("detector.status", json!({"job": job}))["state"] == "cancelled" {
        assert!(!fx.detector_file("C").exists());
    }
    let st = fx.fit("D", &pos, &neg);
    assert_eq!(st["state"], "done", "paused indexing does not hold a detector job: {st}");
}

#[test]
fn a_panic_is_job_crashed_lost_is_an_invariant_and_no_worker_runs_nothing() {
    let mut fx = Fx::new("seams");
    let (pos, neg) = fx.labelled(12, 10);
    fx.s.ml.detect.seams.panic_in_job = true;
    let st = fx.run("detector.fit", json!({"name": "P", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "wait": true}));
    assert_eq!((st["state"].as_str().unwrap(), st["error"]["fault"].as_str().unwrap()), ("failed", "JobCrashed"), "{st}");
    // Lost: a record whose key is nowhere in the queue
    fx.s.detect_queue();
    let (rec, ..) = fx.s.detect_new_record(Kind::Apply, "X", "t", 0);
    let id = rec.id;
    fx.s.ml.detect.jobs.push_back(rec);
    // a worker that has never run a job has no device yet: not lost; after one ran, it is
    wait_for(|| {
        fx.s.drain_detect();
        fx.s.ml.detect.record(id).is_some_and(|r| r.state == JobState::Failed)
    });
    assert_eq!(fx.s.ml.detect.record(id).unwrap().error.as_ref().unwrap().0, DetectorFault::Lost);
    // NoWorker: the post-submit read says the worker did not start; the job is cancelled and never runs
    let release = gate(&mut fx, "gate2");
    fx.s.ml.detect.seams.no_worker = true;
    let r = fx.run("detector.fit", json!({"name": "NW", "positives": {"ids": &pos}, "negatives": {"ids": &neg}}));
    release.store(true, Ordering::SeqCst);
    assert_eq!(refused(&r), "NoWorker", "{r}");
    assert!(fx.s.ml.detect.in_flight().is_none(), "the job record is cleared");
    wait_for(|| no_row(&fx.s));
    assert!(!fx.detector_file("NW").exists());
}

#[test]
fn switching_library_or_model_mid_job_and_a_stale_ranking() {
    let mut fx = Fx::new("midjob");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("L", &pos, &neg);
    // apply, then open another library: the held ranking is from the old one
    let st = fx.run("detector.apply", json!({"name": "L", "ids": all(&pos, &neg), "wait": true}));
    assert_eq!(st["state"], "done");
    let other = fx.dir.join("lib2");
    fx.s.open_library(&other, false).unwrap();
    fx.s.ml_attach_store().unwrap();
    assert_eq!(refused(&fx.run("detector.show", json!({}))), "LibraryChanged");
    let e = fx.s.execute("detector.commit", &json!({"into": {}})).unwrap_err();
    assert_eq!(e.kind(), crate::ErrorKind::Detector(DetectorFault::LibraryChanged), "{e}");
    assert_eq!(refused(&fx.run("detector.status", json!({"job": st["job"], "include": "ranked"}))), "LibraryChanged");
    assert_eq!(fx.run("detector.status", json!({"job": st["job"]}))["state"], "done", "without paging the state is plain");
    // a ranking from another model
    let mut fx = Fx::new("midjob2");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("L", &pos, &neg);
    let st = fx.run("detector.apply", json!({"name": "L", "ids": all(&pos, &neg), "wait": true}));
    let src2 = fx.dir.join("clip-src2");
    lcc_ml::Clip::write_synthetic_dir(&src2, "test-clip-2").unwrap();
    fx.run("ml.models.install", json!({"path": src2.to_string_lossy(), "acknowledged": true}));
    fx.run("ml.models.select", json!({"id": "test-clip-2"}));
    assert_eq!(refused(&fx.run("detector.show", json!({"job": st["job"]}))), "ModelChanged");
    // a fit that finishes after the model changed is done with a warning, and stale at once
    let mut fx = Fx::new("midjob3");
    let (pos, neg) = fx.labelled(12, 10);
    let release = gate(&mut fx, "g");
    let r = fx.run("detector.fit", json!({"name": "M", "positives": {"ids": &pos}, "negatives": {"ids": &neg}}));
    let src2 = fx.dir.join("clip-src2");
    lcc_ml::Clip::write_synthetic_dir(&src2, "test-clip-2").unwrap();
    fx.run("ml.models.install", json!({"path": src2.to_string_lossy(), "acknowledged": true}));
    fx.run("ml.models.select", json!({"id": "test-clip-2"}));
    release.store(true, Ordering::SeqCst);
    wait_for(|| fx.run("detector.status", json!({"job": r["job"]}))["state"] == "done");
    let st = fx.run("detector.status", json!({"job": r["job"]}));
    assert!(st["warnings"].as_array().unwrap().iter().any(|w| w == "ModelChangedDuringJob"), "{st}");
    assert_eq!(fx.run("detector.list", json!({}))["detectors"][0]["stale"], true);
}

#[test]
fn held_results_are_replaced_at_finish_discard_clears_and_status_never_does() {
    let mut fx = Fx::new("held");
    let (pos, neg) = fx.labelled(12, 10);
    let fit = fx.fit("H", &pos, &neg);
    let a1 = fx.run("detector.apply", json!({"name": "H", "ids": &pos[..20], "wait": true}));
    // a fit job has no ranking
    assert_eq!(refused(&fx.run("detector.show", json!({"job": fit["job"]}))), "NoResult");
    assert!(fx.s.execute("detector.commit", &json!({"job": fit["job"], "into": {}})).unwrap_err().to_string().contains("NoResult"));
    // a second apply replaces the slot only at finish
    let release = gate(&mut fx, "g");
    let a2 = fx.run("detector.apply", json!({"name": "H", "ids": &neg[..20]}));
    assert_eq!(refused(&fx.run("detector.show", json!({}))), "JobRunning", "an apply is in flight");
    assert_eq!(
        fx.run("detector.status", json!({"job": a1["job"], "include": "ranked"}))["result"]["ranked"].as_array().unwrap().len(),
        20,
        "still held"
    );
    release.store(true, Ordering::SeqCst);
    wait_for(|| fx.run("detector.status", json!({"job": a2["job"]}))["state"] == "done");
    let old = fx.run("detector.status", json!({"job": a1["job"]}));
    assert_eq!(old["resultReplaced"], true, "{old}");
    assert!(old.get("result").is_none());
    assert_eq!(refused(&fx.run("detector.show", json!({"job": a1["job"]}))), "NoResult");
    // discard clears; status never does
    assert_eq!(fx.run("detector.discard", json!({"kind": "apply"}))["discarded"], json!([a2["job"]]));
    assert_eq!(refused(&fx.run("detector.show", json!({}))), "NoResult");
    assert_eq!(fx.run("detector.status", json!({"job": a2["job"]}))["resultDiscarded"], true);
    assert_eq!(fx.run("detector.discard", json!({"job": fit["job"]}))["discarded"], json!([fit["job"]]));
    assert!(fx.s.execute("detector.discard", &json!({"job": fit["job"], "kind": "apply"})).is_err());
    // job records: the latest 20 are kept
    for _ in 0..21 {
        fx.run("detector.apply", json!({"name": "H", "ids": &pos[..3], "wait": true}));
    }
    assert_eq!(refused(&fx.run("detector.status", json!({"job": fit["job"]}))), "NoSuchJob");
    assert_eq!(fx.s.ml.detect.jobs.len(), 20);
}

#[test]
fn wait_returns_a_non_terminal_status_at_its_budget() {
    let mut fx = Fx::new("wait");
    let (pos, neg) = fx.labelled(12, 10);
    let release = gate(&mut fx, "g");
    fx.s.ml.detect.limits.wait_ms = 30;
    let st = fx.run("detector.fit", json!({"name": "Wt", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "wait": true}));
    assert_eq!(st["state"], "queued", "{st}");
    release.store(true, Ordering::SeqCst);
}

// ----- show and commit (criteria 10, 11, 16)

fn applied(fx: &mut Fx, name: &str) -> (Vec<u64>, Vec<u64>, u64) {
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit(name, &pos, &neg);
    let st = fx.run("detector.apply", json!({"name": name, "ids": all(&pos, &neg), "wait": true}));
    (pos, neg, st["job"].as_u64().unwrap())
}

#[test]
fn show_is_a_view_in_rank_order_and_writes_nothing() {
    let mut fx = Fx::new("show");
    let (pos, neg, _job) = applied(&mut fx, "V");
    for key in ["captureDate", "rating", "fileName"] {
        fx.run("library.sort", json!({"key": key}));
        let (undo_before, revision) = (fx.s.undo.len(), fx.s.catalog.revision);
        let r = fx.run("detector.show", json!({"top": 50}));
        assert_eq!(r["matched"], 240, "{r}");
        assert_eq!(r["returned"], 50);
        assert_eq!(r["truncated"], true);
        assert_eq!(r["visibleCount"], 50);
        assert_eq!(r["otherFiltersActive"], false);
        assert_eq!(r["sourceRestricts"], false);
        assert_eq!(r["rankHonoured"], true);
        assert_eq!(r["scoresUncalibrated"], true);
        let shown = fx.s.visible_cloned();
        assert_eq!(shown.len(), 50);
        assert!(shown.iter().all(|p| pos.contains(&p.0)), "the best 50 are positives, in that order");
        assert_eq!(shown, fx.s.filter.only, "the grid list is the rank");
        assert_eq!(fx.s.catalog.revision, revision, "nothing written to the catalog");
        assert!(fx.s.undo.len() <= undo_before + 1, "at most one navigation step");
        if key == "captureDate" {
            assert_eq!(fx.s.undo.len(), undo_before + 1, "the first show records one view step");
        }
        assert_eq!(fx.s.sort.key, serde_json::from_value(json!(key)).unwrap(), "sort unchanged");
    }
    assert!(fx.s.catalog.albums().next().is_none(), "no collection until commit");
    // a second show replaces the list; undo restores the previous order, redo the ranked one
    let before = fx.s.visible_cloned();
    fx.run("detector.show", json!({"top": 7}));
    let top7 = fx.s.visible_cloned();
    assert_eq!(top7.len(), 7);
    fx.run("edit.undo", json!({}));
    assert_eq!(fx.s.visible_cloned(), before);
    fx.run("edit.redo", json!({}));
    assert_eq!(fx.s.visible_cloned(), top7, "redo brings back the same photos in the same order");
    // a later index does not overwrite the list; clear ends it
    fx.run("library.clearFilter", json!({}));
    assert_eq!(fx.s.visible_cloned().len(), 240);
    // minScore
    let r = fx.run("detector.show", json!({"minScore": 0.5}));
    assert_eq!(r["matched"], 120, "{r}");
    // an empty match is NothingToShow and changes no view: the negatives all score far below 0.99
    fx.run("detector.apply", json!({"name": "V", "ids": &neg, "wait": true}));
    fx.run("library.clearFilter", json!({}));
    let (list, view_steps) = (fx.s.visible_cloned(), fx.s.undo.len());
    let r = fx.run("detector.show", json!({"minScore": 0.99}));
    assert_eq!(r["refused"], true, "{r}");
    assert_eq!(r["fault"], "NothingToShow");
    assert_eq!(fx.s.visible_cloned(), list, "the view is as it was");
    assert_eq!(fx.s.undo.len(), view_steps);
    assert!(!fx.s.filter.ordered_only);
}

#[test]
fn show_reports_what_hides_the_ranked_photos_and_a_discarded_result_leaves_the_view() {
    let mut fx = Fx::new("show2");
    let (pos, _neg, _job) = applied(&mut fx, "V");
    fx.run("library.filter", json!({"rating": 3, "ratingOp": "atLeast"}));
    let r = fx.run("detector.show", json!({}));
    assert_eq!(r["otherFiltersActive"], true, "{r}");
    assert_eq!(r["visibleCount"], 0);
    assert!(r["message"].is_string());
    fx.run("library.clearFilter", json!({}));
    let r = fx.run("detector.show", json!({"top": 20}));
    assert_eq!(r["visibleCount"], 20);
    fx.run("detector.discard", json!({}));
    assert_eq!(fx.s.visible_cloned().len(), 20, "the view is a snapshot of ids");
    assert!(pos.len() > 20);
    // recently added keeps its own order: the command says so
    let (_p, _n, _j) = applied(&mut fx, "V2");
    fx.s.source = crate::LibrarySource::RecentlyAdded;
    let r = fx.run("detector.show", json!({"top": 10}));
    assert_eq!(r["rankHonoured"], false, "{r}");
    assert_eq!(r["sourceRestricts"], true);
}

#[test]
fn show_caps_at_4999_5000_5001_and_the_ceiling_is_20000() {
    let mut fx = Fx::new("showcap");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("Big", &pos, &neg);
    // 4,800 more embedded photos, none of them labelled: 5,040 in all
    let extra = fx.bursts(&[Burst { positive: true, frames: 4_800, start: 2_000_000_000, embed: true, dated: false }]).remove(0);
    let everyone = [all(&pos, &neg), extra].concat();
    assert_eq!(everyone.len(), 5_040);
    for (n, returned, truncated) in [(4_999usize, 4_999usize, false), (5_000, 5_000, false), (5_001, 5_000, true)] {
        let st = fx.run("detector.apply", json!({"name": "Big", "ids": &everyone[..n], "wait": true}));
        assert_eq!(st["state"], "done", "{n}: {st}");
        let r = fx.run("detector.show", json!({}));
        assert_eq!(
            (r["matched"].as_u64().unwrap(), r["returned"].as_u64().unwrap(), r["truncated"].as_bool().unwrap()),
            (n as u64, returned as u64, truncated),
            "{r}"
        );
        assert_eq!(r["visibleCount"], returned as u64, "{r}");
        assert_eq!(fx.s.filter.only.len(), returned);
        assert_eq!(fx.s.visible_cloned().len(), returned);
    }
    // an explicit `top` goes past the default up to the ceiling: 20,000 is accepted, 20,001 and 0 are command errors
    let r = fx.run("detector.show", json!({"top": 20_000}));
    assert_eq!((r["returned"].as_u64().unwrap(), r["truncated"].as_bool().unwrap()), (5_001, false), "{r}");
    let before = fx.s.filter.clone();
    for bad in [20_001u64, 0, 1_000_000] {
        assert!(fx.s.execute("detector.show", &json!({"top": bad})).is_err(), "top {bad}");
    }
    assert_eq!(fx.s.filter, before, "a refused show changes nothing");
    // and on a small list: top at, below and above the held count
    let st = fx.run("detector.apply", json!({"name": "Big", "ids": &everyone[..240], "wait": true}));
    assert_eq!(st["state"], "done");
    for (top, truncated) in [(239usize, true), (240, false), (241, false), (1, true)] {
        let r = fx.run("detector.show", json!({"top": top}));
        assert_eq!((r["returned"].as_u64().unwrap(), r["truncated"].as_bool().unwrap()), (top.min(240) as u64, truncated), "{top}: {r}");
    }
}

#[test]
fn show_leaves_the_selection_and_ends_a_semantic_search_with_its_cached_query() {
    let mut fx = Fx::new("showsel");
    let (pos, _neg, _job) = applied(&mut fx, "V");
    fx.run("library.select", json!({"ids": [pos[3], pos[4]], "active": pos[4]}));
    let sel = (fx.s.selection.ids.clone(), fx.s.selection.active);
    fx.s.filter.semantic = Some("smoke".into());
    fx.s.ml.last_query =
        Some(crate::ml::CachedQuery { text: "smoke".into(), tag: "t".into(), vec: vec![1.0, 0.0, 0.0, 0.0], top_k: 10, threshold: 0.0 });
    fx.run("detector.show", json!({"top": 50}));
    assert!(
        fx.s.filter.semantic.is_none() && fx.s.ml.last_query.is_none(),
        "the search and its cache are gone, so an index run cannot refresh the list"
    );
    assert_eq!((fx.s.selection.ids.clone(), fx.s.selection.active), sel, "the selection is not touched by show");
    assert!(fx.s.filter.ordered_only);
}

#[test]
fn the_rank_is_honoured_by_each_source_that_follows_it_and_not_by_a_published_collection() {
    use crate::LibrarySource as S;
    let mut fx = Fx::new("honoured");
    let (pos, neg, _job) = applied(&mut fx, "V");
    // a folder of the library: the list in its own order
    fx.run("library.source", json!({"kind": "libraryFolder", "path": "/lib"}));
    let r = fx.run("detector.show", json!({"top": 30}));
    assert_eq!((r["rankHonoured"].clone(), r["sourceRestricts"].clone(), r["visibleCount"].clone()), (json!(true), json!(true), json!(30)), "{r}");
    assert_eq!(fx.s.visible_cloned(), fx.s.filter.only, "a library folder shows the rank order");
    // an ordinary collection, and the sources the grid does not re-sort
    fx.run("library.select", json!({"ids": &pos[..5], "active": pos[0]}));
    let album = fx.run("album.create", json!({"name": "Plain", "addSelected": true}))["id"].as_u64().unwrap();
    fx.run("library.source", json!({"kind": "album", "id": album}));
    let r = fx.run("detector.show", json!({}));
    assert_eq!(r["rankHonoured"], true, "{r}");
    for source in [S::Memories, S::Folder, S::Picks, S::All] {
        fx.s.source = source;
        assert_eq!(fx.run("detector.show", json!({"top": 5}))["rankHonoured"], true, "{source:?}");
    }
    fx.s.source = S::RecentlyAdded;
    assert_eq!(fx.run("detector.show", json!({"top": 5}))["rankHonoured"], false, "Recently Added keeps its import order");
    // a published collection keeps its sections (new, modified, published)
    fx.run("library.source", json!({"kind": "all"}));
    let dir = fx.dir.join("published");
    std::fs::create_dir_all(&dir).unwrap();
    let svc = fx.run("publish.createService", json!({"kind": "hardDrive", "name": "Disk", "dir": dir.to_string_lossy()}));
    fx.run("library.select", json!({"ids": &neg[..5], "active": neg[0]}));
    let published = fx.run("publish.createCollection", json!({"service": svc["id"], "name": "Web", "addSelected": true}));
    let coll = published["collection"].as_u64().or_else(|| published["id"].as_u64()).expect("the published collection's id");
    fx.run("library.source", json!({"kind": "album", "id": coll}));
    let r = fx.run("detector.show", json!({"top": 5}));
    assert_eq!(r["rankHonoured"], false, "{r}");
    assert!(r["message"].as_str().unwrap().contains("own order"), "{r}");
}

#[test]
fn commit_makes_one_undoable_collection_in_score_order_and_tiered_keywords() {
    let mut fx = Fx::new("commit");
    let (_pos, _neg, job) = applied(&mut fx, "Wheels");
    fx.run("library.select", json!({"ids": [1], "active": 1}));
    let sel = fx.s.selection.ids.clone();
    let steps = fx.s.undo.len();
    let c = fx.run(
        "detector.commit",
        json!({"job": job, "minScore": 0.5, "into": {"album": "Found"}, "keywords": {"tiers": [{"minScore": 0.9, "keyword": "high"}, {"minScore": 0.5, "keyword": "maybe"}]}}),
    );
    assert_eq!(c["matched"], 120, "{c}");
    assert_eq!(c["added"], 120);
    assert_eq!(c["keywordsWritten"], 120);
    assert_eq!(c["keywordsExportByDefault"], true);
    assert_eq!(c["orderShownWhenSort"], "Custom Order");
    assert_eq!(fx.s.undo.len(), steps + 1, "one undo step");
    assert_eq!(fx.s.selection.ids, sel, "selection untouched");
    let score = fx.run("detector.status", json!({"job": job, "include": "ranked", "limit": 1000}))["result"]["ranked"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["id"] == 1)
        .unwrap()["score"]
        .as_f64()
        .unwrap();
    let tier = if score >= 0.9 { "high" } else { "maybe" };
    let p1 = fx.s.catalog.photo(PhotoId(1)).unwrap();
    assert!(p1.meta.keywords.iter().any(|k| k == &format!("AI Keywords|Wheels|{tier}")), "{score} {:?}", p1.meta.keywords);
    assert_eq!(p1.meta.keywords.iter().filter(|k| k.starts_with("AI Keywords|Wheels")).count(), 1, "only the highest tier");
    // a second commit with the same name: refused unless uniqueName
    let e = fx.s.execute("detector.commit", &json!({"into": {"album": "found"}})).unwrap_err();
    assert_eq!(e.kind(), crate::ErrorKind::Detector(DetectorFault::AlbumNameTaken), "{e}");
    assert_eq!(fx.s.undo.len(), steps + 1, "a refusal makes no undo entry");
    let c2 = fx.run("detector.commit", json!({"into": {"album": "Found", "uniqueName": true}, "top": 3}));
    assert_eq!(c2["album"]["name"], "Found 2");
    assert_eq!(c2["truncated"], true);
    // keywords only: no album
    let c3 = fx.run("detector.commit", json!({"keywords": {"root": "Mine", "tiers": [{"minScore": 0.5, "keyword": "x"}]}, "top": 4}));
    assert!(c3["album"].is_null() && c3["added"] == 0, "{c3}");
    // the default name is `<detector> <date time>`
    let c4 = fx.run("detector.commit", json!({"into": {}, "top": 1}));
    assert!(c4["album"]["name"].as_str().unwrap().starts_with("Wheels 2026-09-30 12:00"), "{c4}");
    // undo removes the album and its keywords together
    fx.run("edit.undo", json!({}));
    fx.run("edit.undo", json!({}));
    fx.run("edit.undo", json!({}));
    fx.run("edit.undo", json!({}));
    assert!(fx.s.catalog.albums().next().is_none());
    assert!(fx.s.catalog.photo(PhotoId(1)).unwrap().meta.keywords.is_empty());
    // MAX_KEYWORD_PHOTOS, lowered: at and one over
    fx.s.ml.detect.limits.max_keyword_photos = 5;
    let kw = |n: usize| json!({"keywords": {"tiers": [{"minScore": 0.5, "keyword": "k"}]}, "top": n});
    assert_eq!(fx.run("detector.commit", kw(5))["keywordsWritten"], 5);
    let e = fx.s.execute("detector.commit", &kw(6)).unwrap_err();
    assert_eq!(e.kind(), crate::ErrorKind::Detector(DetectorFault::ScopeTooLarge));
}

#[test]
fn commit_drops_photos_deleted_since_and_counts_them() {
    let mut fx = Fx::new("commit2");
    let (pos, _neg, _job) = applied(&mut fx, "D");
    for id in &pos[..3] {
        fx.s.commit("del", Op::SetDeleted { id: PhotoId(*id), deleted: true }).unwrap();
    }
    let c = fx.run("detector.commit", json!({"into": {"album": "X"}}));
    assert_eq!(c["changedDuringCommit"], 3, "{c}");
    assert_eq!(c["matched"], 237);
}

#[test]
fn commit_and_show_are_scoped_by_their_flags_in_the_journal() {
    let mut fx = Fx::new("journal");
    applied(&mut fx, "J");
    let specs = crate::command_specs();
    let by = |id: &str| specs.iter().find(|c| c.id == id).unwrap();
    assert!(by("detector.commit").journal, "the one command that writes the catalog is journalled");
    for id in ["fit", "refit", "apply", "show", "list", "info", "remove", "rename", "emptyTrash", "status", "discard"] {
        assert!(!by(&format!("detector.{id}")).journal, "{id}");
    }
}

#[test]
fn nothing_is_written_by_read_only_commands_and_the_shared_queue_is_left_alone() {
    let mut fx = Fx::new("writes");
    let (pos, _neg, job) = applied(&mut fx, "Wr");
    let snapshot = |fx: &Fx| -> Vec<(String, u64)> {
        let mut v = Vec::new();
        for d in [fx.models.clone(), fx.lib.clone(), fx.lib.join("detector-labels")] {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                // (the catalog writes its own log when it likes; its contents are checked by the revision below)
                if e.file_name().to_string_lossy().starts_with("catalog") {
                    continue;
                }
                if e.path().is_file() {
                    v.push((e.path().display().to_string(), e.metadata().unwrap().len()));
                }
            }
        }
        v.sort();
        v
    };
    let revision = fx.s.catalog.revision;
    let before = snapshot(&fx);
    fx.run("detector.list", json!({}));
    fx.run("detector.info", json!({"name": "Wr"}));
    fx.run("detector.status", json!({"job": job, "include": "ranked"}));
    fx.run("detector.apply", json!({"name": "Wr", "ids": &pos[..4], "wait": true}));
    fx.run("detector.show", json!({"top": 3}));
    fx.run("detector.discard", json!({}));
    assert_eq!(snapshot(&fx), before);
    assert_eq!(fx.s.catalog.revision, revision, "the catalog is not touched");
    // detector commands never drain the shared queue: a pending job on it is still pending
    fx.s.ml_queue_with(lcc_ml::Config { preference: lcc_ml::Preference::Cpu, ..lcc_ml::Config::default() }, Box::new(|| Err("cpu".into())));
    let ran = Arc::new(AtomicBool::new(false));
    let r2 = Arc::clone(&ran);
    fx.s.ml_submit(Job::new("embed:99999", move |_: &Ctx| -> Result<crate::ml::Output, JobError> {
        r2.store(true, Ordering::SeqCst);
        Ok(Box::new(()))
    }))
    .unwrap();
    wait_for(|| ran.load(Ordering::SeqCst));
    fx.run("detector.list", json!({}));
    fx.run("detector.status", json!({}));
    assert!(fx.s.ml.queue.as_ref().unwrap().status().done >= 1);
    let finished_still_there = fx.s.ml.queue.as_ref().unwrap().drain();
    assert_eq!(finished_still_there.len(), 1, "the shared queue's result was not drained by a detector command");
}

#[test]
fn remembered_per_source_filters_follow_a_source_switch_and_do_not_outlive_their_library() {
    let mut fx = Fx::new("remember");
    let (_p, _n, _j) = applied(&mut fx, "V");
    fx.s.remember_filters = true;
    fx.s.lock_filters = false;
    fx.run("detector.show", json!({"top": 5}));
    let shown = fx.s.visible_cloned();
    // away and back: the same id snapshot, still ranked
    fx.run("library.source", json!({"kind": "recentlyAdded"}));
    assert!(!fx.s.filter.ordered_only, "another source starts unfiltered");
    fx.run("library.source", json!({"kind": "all"}));
    assert!(fx.s.filter.ordered_only);
    assert_eq!(fx.s.visible_cloned(), shown);
    // rank on a source other than the one a fresh library starts on, and leave it: the ranking is now
    // remembered under that source's key, which nothing in the other library overwrites on its first switch
    fx.run("library.source", json!({"kind": "recentlyAdded"}));
    fx.run("detector.show", json!({"top": 5}));
    assert!(fx.s.filter.ordered_only);
    fx.run("library.source", json!({"kind": "all"}));
    assert!(fx.s.source_filters.get("RecentlyAdded").is_some_and(|f| f.ordered_only), "the ranking is remembered under the source it was left from");
    let other = fx.dir.join("lib2");
    fx.s.open_library(&other, false).unwrap();
    fx.s.ml_attach_store().unwrap();
    assert!(fx.s.source_filters.is_empty(), "opening a library forgets the last one's remembered filters");
    let ids = fx.bursts(&[Burst { positive: true, frames: 8, start: 1_800_000_000, embed: false, dated: true }]).remove(0);
    fx.s.remember_filters = true;
    fx.s.lock_filters = false;
    fx.run("library.source", json!({"kind": "recentlyAdded"}));
    assert_eq!(fx.s.filter, Filter::default(), "the old library's ranking must not resurface");
    assert_eq!(fx.s.visible_cloned().len(), ids.len());
}

#[test]
fn the_fit_caps_at_below_and_above() {
    let mut fx = Fx::new("fitcaps");
    let (pos, neg) = fx.labelled(12, 10);
    let fit =
        |fx: &mut Fx, name: &str| fx.run("detector.fit", json!({"name": name, "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "wait": true}));
    // 240 labelled frames of dimension 4: 960 values
    for (frames, values, ok) in [(240usize, 960usize, true), (239, 960, false), (241, 960, true), (240, 959, false), (240, 961, true)] {
        fx.s.ml.detect.limits.fit = lcc_ml::detector::Limits { max_frames: frames, max_values: values };
        let r = fit(&mut fx, &format!("C{frames}-{values}"));
        assert_eq!(r["refused"] == false, ok, "{frames} frames, {values} values: {r}");
        if !ok {
            assert_eq!(refused(&r), "ScopeTooLarge");
        }
    }
}

#[test]
fn a_cancel_after_the_point_of_no_return_lets_the_job_finish_its_writes() {
    let mut fx = Fx::new("ponr");
    let (pos, neg) = fx.labelled(12, 10);
    let (reached, release) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    fx.s.ml.detect.seams.ponr_gate = Some((Arc::clone(&reached), Arc::clone(&release)));
    let r = fx.run("detector.fit", json!({"name": "P", "positives": {"ids": &pos}, "negatives": {"ids": &neg}}));
    wait_for(|| reached.load(Ordering::SeqCst));
    // the row has no cancel any more: `activity.cancel` refuses it, or it is ignored, but the job completes
    let _ = fx.s.execute("activity.cancel", &json!({"id": r["taskId"]}));
    release.store(true, Ordering::SeqCst);
    let job = r["job"].as_u64().unwrap();
    wait_for(|| matches!(fx.run("detector.status", json!({"job": job}))["state"].as_str(), Some("done" | "cancelled" | "failed")));
    assert_eq!(fx.run("detector.status", json!({"job": job}))["state"], "done");
    assert!(fx.detector_file("P").is_file() && fx.labels_file("P").is_file());
}

#[test]
fn a_prevalence_adds_the_deployment_figures_and_their_caveat() {
    let mut fx = Fx::new("prevalence");
    let (pos, neg) = fx.labelled(16, 8);
    let st = fx.run("detector.fit", json!({"name": "Pv", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "prevalence": 0.05, "wait": true}));
    assert_eq!(st["state"], "done", "{st}");
    let note = st["result"]["atPrevalenceNote"].as_str().unwrap();
    assert!(note.contains("resemble"), "{note}");
    assert!(st["result"]["folds"][0]["atPrevalence"].is_object(), "{st}");
    let plain = fx.fit_overwrite("Pv", &pos, &neg);
    assert!(plain["result"].get("atPrevalenceNote").is_none() && plain["result"]["folds"][0].get("atPrevalence").is_none());
    assert_eq!(st["result"]["grouping"], "burst");
    assert!(st["result"]["shootDays"]["positive"].as_u64().unwrap() >= 1);
}

// ----- commit's remaining refusals, status paging, and the source families (review fix list 13)

fn tag(fx: &mut Fx, ids: &[u64], keyword: &str) {
    let ops: Vec<Op> = ids
        .iter()
        .map(|id| {
            let mut meta = fx.s.catalog.photo(PhotoId(*id)).unwrap().meta.clone();
            meta.keywords.push(keyword.to_string());
            Op::SetMeta { id: PhotoId(*id), meta: Box::new(meta) }
        })
        .collect();
    fx.s.commit("tag", Op::Batch { ops }).unwrap();
}

#[test]
fn a_keywords_only_commit_that_writes_nothing_is_nothing_to_commit() {
    let mut fx = Fx::new("emptybatch");
    let (_pos, neg, _job) = applied(&mut fx, "E");
    // the negatives all score far below the tier: no photo gets a keyword, and no album was asked for
    fx.run("detector.apply", json!({"name": "E", "ids": &neg, "wait": true}));
    let (revision, steps) = (fx.s.catalog.revision, fx.s.undo.len());
    let tiers = json!({"tiers": [{"minScore": 0.9, "keyword": "high"}]});
    let e = fx.s.execute("detector.commit", &json!({"keywords": tiers})).unwrap_err();
    assert_eq!(e.kind(), crate::ErrorKind::Detector(DetectorFault::NothingToCommit), "{e}");
    assert_eq!((fx.s.catalog.revision, fx.s.undo.len()), (revision, steps), "no empty batch, no undo step");
    // the same photos tagged once already: the second commit changes nothing
    fx.run("detector.apply", json!({"name": "E", "ids": &neg, "wait": true}));
    let low = json!({"tiers": [{"minScore": 0.0001, "keyword": "any"}]});
    let first = fx.run("detector.commit", json!({"keywords": low, "top": 3}));
    assert_eq!(first["keywordsWritten"], 3, "{first}");
    let steps = fx.s.undo.len();
    let e = fx.s.execute("detector.commit", &json!({"keywords": low, "top": 3})).unwrap_err();
    assert_eq!(e.kind(), crate::ErrorKind::Detector(DetectorFault::NothingToCommit), "{e}");
    assert_eq!(fx.s.undo.len(), steps);
}

#[test]
fn a_commit_the_catalog_refuses_is_commit_failed_and_changes_nothing() {
    let mut fx = Fx::new("commitfail");
    let (_pos, _neg, _job) = applied(&mut fx, "F");
    let (revision, steps) = (fx.s.catalog.revision, fx.s.undo.len());
    fx.s.ml.detect.seams.fail_commit = true;
    let e = fx.s.execute("detector.commit", &json!({"into": {"album": "Nope"}})).unwrap_err();
    assert_eq!(e.kind(), crate::ErrorKind::Detector(DetectorFault::CommitFailed), "{e}");
    assert_eq!((fx.s.catalog.revision, fx.s.undo.len()), (revision, steps));
    assert!(fx.s.catalog.albums().next().is_none());
    // the seam fires once: the next commit is a real one
    assert!(fx.run("detector.commit", json!({"into": {"album": "Yes"}}))["album"]["id"].is_u64());
}

#[test]
fn a_keyword_root_with_a_bar_or_no_name_is_a_command_error() {
    let mut fx = Fx::new("kwroot");
    let (_pos, _neg, _job) = applied(&mut fx, "K");
    let revision = fx.s.catalog.revision;
    for root in ["a|b", "", " lead", "x/y"] {
        let r = fx.s.execute("detector.commit", &json!({"keywords": {"root": root, "tiers": [{"minScore": 0.5, "keyword": "k"}]}}));
        assert!(r.is_err(), "root {root:?}");
    }
    for keyword in ["a|b", ""] {
        let r = fx.s.execute("detector.commit", &json!({"keywords": {"tiers": [{"minScore": 0.5, "keyword": keyword}]}}));
        assert!(r.is_err(), "tier keyword {keyword:?}");
    }
    assert_eq!(fx.s.catalog.revision, revision);
}

#[test]
fn status_pages_the_ranking_by_offset_and_limit() {
    let mut fx = Fx::new("paging");
    let (pos, neg, job) = applied(&mut fx, "P");
    let page = |fx: &mut Fx, offset: u64, limit: u64| {
        fx.run("detector.status", json!({"job": job, "include": "ranked", "offset": offset, "limit": limit}))["result"].clone()
    };
    let whole = page(&mut fx, 0, 1000);
    let ids = |v: &Value| v["ranked"].as_array().unwrap().iter().map(|r| r["id"].as_u64().unwrap()).collect::<Vec<_>>();
    let all_ids = ids(&whole);
    assert_eq!(all_ids.len(), 240);
    assert_eq!(whole["matchedTotal"], 240);
    let mid = page(&mut fx, 100, 5);
    assert_eq!(ids(&mid), all_ids[100..105], "{mid}");
    assert_eq!(mid["offset"], 100);
    assert_eq!(mid["matchedTotal"], 240, "the total is the whole ranking, not the page");
    // the last page is short, a page past the end is empty, the limit is at least 1
    assert_eq!(ids(&page(&mut fx, 238, 10)), all_ids[238..]);
    assert!(ids(&page(&mut fx, 240, 10)).is_empty());
    assert!(ids(&page(&mut fx, 10_000, 10)).is_empty());
    assert_eq!(ids(&page(&mut fx, 0, 1)).len(), 1);
    assert!(all_ids[..120].iter().all(|i| pos.contains(i)) && all_ids[120..].iter().all(|i| neg.contains(i)));
}

#[test]
fn fit_takes_its_examples_from_keywords_flags_ratings_albums_and_within() {
    let mut fx = Fx::new("sources");
    let (pos, neg) = fx.labelled(12, 10);
    tag(&mut fx, &pos, "Smoke|Heavy");
    tag(&mut fx, &neg[..60], "Other");
    let ops: Vec<Op> = neg.iter().map(|id| Op::SetFlag { id: PhotoId(*id), flag: Flag::Pick }).collect();
    fx.s.commit("flag", Op::Batch { ops }).unwrap();
    let ops: Vec<Op> = pos.iter().map(|id| Op::SetRating { id: PhotoId(*id), rating: 4 }).collect();
    fx.s.commit("rate", Op::Batch { ops }).unwrap();
    fx.run("library.select", json!({"ids": &pos[..80], "active": pos[0]}));
    fx.run("album.create", json!({"name": "Eighty", "addSelected": true}));
    let labels = |fx: &Fx, name: &str| {
        let l = files::read_labels(&fx.labels_file(name)).unwrap();
        (l.positives.iter().map(|(i, _)| *i).collect::<Vec<_>>(), l.negatives.iter().map(|(i, _)| *i).collect::<Vec<_>>())
    };
    let sorted = |v: &[u64]| {
        let mut v = v.to_vec();
        v.sort_unstable();
        v
    };
    let fit =
        |fx: &mut Fx, name: &str, p: Value, n: Value| fx.run("detector.fit", json!({"name": name, "positives": p, "negatives": n, "wait": true}));
    // a keyword, and everything under it (the parent keyword names its children), against a flag
    let st = fit(&mut fx, "KwFlag", json!({"keyword": "Smoke"}), json!({"flag": "pick"}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(labels(&fx, "KwFlag"), (sorted(&pos), sorted(&neg)));
    assert_eq!(st["counts"]["positives"]["requested"], 120, "{st}");
    // a rating range against a keyword
    let st = fit(&mut fx, "Rating", json!({"rating": {"min": 4}}), json!({"keyword": "Other"}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(labels(&fx, "Rating"), (sorted(&pos), sorted(&neg[..60])));
    // a collection, and the keyword limited to ids with `within`
    let st = fit(&mut fx, "AlbWithin", json!({"album": "Eighty"}), json!({"keyword": "Other", "within": {"ids": &neg[..50]}}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(labels(&fx, "AlbWithin"), (sorted(&pos[..80]), sorted(&neg[..50])));
    // within needs a keyword, flag or rating to limit, and a source that names photos is required
    assert!(
        fx.s.execute("detector.fit", &json!({"name": "X", "positives": {"ids": &pos, "within": {"ids": [1]}}, "negatives": {"ids": &neg}})).is_err()
    );
    assert!(fx.s.execute("detector.fit", &json!({"name": "X", "positives": {"within": {"ids": [1]}}, "negatives": {"ids": &neg}})).is_err());
    // refit takes the same families through add and remove
    let st = fx.run("detector.refit", json!({"name": "AlbWithin", "remove": {"positives": {"ids": &pos[..20]}}, "wait": true}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(labels(&fx, "AlbWithin").0, sorted(&pos[20..80]));
}

#[test]
fn apply_counts_rejects_and_leaves_them_out_when_asked() {
    let mut fx = Fx::new("rejects");
    let (pos, neg, _job) = applied(&mut fx, "R");
    let ops: Vec<Op> = pos[..7].iter().map(|id| Op::SetFlag { id: PhotoId(*id), flag: Flag::Reject }).collect();
    fx.s.commit("reject", Op::Batch { ops }).unwrap();
    let ids = all(&pos, &neg);
    let kept = fx.run("detector.apply", json!({"name": "R", "ids": &ids, "wait": true}));
    assert_eq!((kept["counts"]["scored"].clone(), kept["counts"]["skippedRejected"].clone()), (json!(240), json!(0)), "{kept}");
    let st = fx.run("detector.apply", json!({"name": "R", "ids": &ids, "excludeRejected": true, "wait": true}));
    assert_eq!((st["counts"]["scored"].clone(), st["counts"]["skippedRejected"].clone()), (json!(233), json!(7)), "{st}");
    let ranked = fx.run("detector.status", json!({"job": st["job"], "include": "ranked", "limit": 1000}))["result"]["ranked"].clone();
    assert!(ranked.as_array().unwrap().iter().all(|r| !pos[..7].contains(&r["id"].as_u64().unwrap())));
}

#[test]
fn a_smart_collection_scopes_apply_by_its_current_matches() {
    let mut fx = Fx::new("smart");
    let (pos, neg, _job) = applied(&mut fx, "S");
    let ops: Vec<Op> = pos[..25].iter().map(|id| Op::SetRating { id: PhotoId(*id), rating: 5 }).collect();
    fx.s.commit("rate", Op::Batch { ops }).unwrap();
    let smart = fx.run("album.createSmart", json!({"name": "Fives", "rules": {"rating": 5, "ratingOp": "exactly"}}));
    assert_eq!(smart["count"], 25, "{smart}");
    let st = fx.run("detector.apply", json!({"name": "S", "album": "Fives", "wait": true}));
    assert_eq!((st["counts"]["named"].clone(), st["counts"]["scored"].clone()), (json!(25), json!(25)), "{st}");
    // the matches are worked out now: more photos rated 5 later join the scope
    let ops: Vec<Op> = neg[..5].iter().map(|id| Op::SetRating { id: PhotoId(*id), rating: 5 }).collect();
    fx.s.commit("rate", Op::Batch { ops }).unwrap();
    let st = fx.run("detector.apply", json!({"name": "S", "album": smart["id"], "wait": true}));
    assert_eq!(st["counts"]["scored"], 30, "{st}");
    // a collection set holds collections, not photos: not a scope
    let set = fx.run("album.create", json!({"name": "A set", "folder": true}));
    assert!(fx.s.execute("detector.apply", &json!({"name": "S", "album": set["id"]})).is_err());
}

#[test]
fn a_folder_scope_is_recursive_only_when_asked() {
    let mut fx = Fx::new("recursive");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("Rec", &pos, &neg);
    fx.folder = "/lib/sub".into();
    let sub = fx.bursts(&[Burst { positive: true, frames: 6, start: 2_100_000_000, embed: true, dated: true }]).remove(0);
    fx.folder = "/lib/sub/deeper".into();
    let deeper = fx.bursts(&[Burst { positive: true, frames: 4, start: 2_200_000_000, embed: true, dated: true }]).remove(0);
    let scored = |fx: &mut Fx, path: &str, recursive: Option<bool>| {
        let mut p = json!({"name": "Rec", "path": path, "wait": true});
        if let Some(r) = recursive {
            p["recursive"] = json!(r);
        }
        fx.run("detector.apply", p)["counts"]["scored"].as_u64().unwrap()
    };
    assert_eq!(scored(&mut fx, "/lib", None), 240, "a folder alone is its own photos");
    assert_eq!(scored(&mut fx, "/lib", Some(false)), 240);
    assert_eq!(scored(&mut fx, "/lib", Some(true)), 240 + sub.len() as u64 + deeper.len() as u64);
    assert_eq!(scored(&mut fx, "/lib/sub", Some(false)), sub.len() as u64);
    assert_eq!(scored(&mut fx, "/lib/sub", Some(true)), (sub.len() + deeper.len()) as u64);
    // ids together with a folder intersect
    let st = fx.run("detector.apply", json!({"name": "Rec", "path": "/lib/sub", "ids": [sub[0], pos[0]], "wait": true}));
    assert_eq!((st["counts"]["scored"].clone(), st["counts"]["outsideScope"].clone()), (json!(1), json!(1)), "{st}");
}

// ----- cancel, a read-only folder, a library switched under a job

#[test]
fn a_cancel_part_way_through_a_fit_leaves_no_file_and_no_row() {
    let mut fx = Fx::new("midcancel");
    let (pos, neg) = fx.labelled(12, 10);
    let (reached, release) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    fx.s.ml.detect.seams.mid_fit_gate = Some((Arc::clone(&reached), Arc::clone(&release)));
    let r = fx.run("detector.fit", json!({"name": "Mid", "positives": {"ids": &pos}, "negatives": {"ids": &neg}}));
    wait_for(|| reached.load(Ordering::SeqCst));
    assert_eq!(fx.run("detector.status", json!({"job": r["job"]}))["state"], "running", "the fit is in the middle of its work");
    fx.run("activity.cancel", json!({"id": r["taskId"]}));
    release.store(true, Ordering::SeqCst);
    wait_for(|| fx.run("detector.status", json!({"job": r["job"]}))["state"] == "cancelled");
    assert!(!fx.detector_file("Mid").exists() && !fx.labels_file("Mid").exists());
    wait_for(|| no_row(&fx.s));
    assert_eq!(std::fs::read_dir(&fx.models).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".tmp")).count(), 0);
    assert_eq!(fx.fit("Mid", &pos, &neg)["state"], "done", "the name is free again");
}

#[cfg(unix)]
#[test]
fn a_read_only_models_folder_fails_the_job_with_write_failed_and_leaves_no_label_file() {
    use std::os::unix::fs::PermissionsExt;
    let mut fx = Fx::new("readonly");
    let (pos, neg) = fx.labelled(12, 10);
    std::fs::set_permissions(&fx.models, std::fs::Permissions::from_mode(0o500)).unwrap();
    let probe = std::fs::write(fx.models.join("probe"), b"x").is_ok();
    let st = fx.run("detector.fit", json!({"name": "Ro", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "wait": true}));
    std::fs::set_permissions(&fx.models, std::fs::Permissions::from_mode(0o700)).unwrap();
    if probe {
        lcc_testkit::skip!(System, "the folder can be written despite its mode (running as root?)");
        return;
    }
    assert_eq!((st["state"].as_str().unwrap(), st["error"]["fault"].as_str().unwrap()), ("failed", "WriteFailed"), "{st}");
    assert!(!fx.detector_file("Ro").exists());
    assert!(!fx.labels_file("Ro").exists(), "the labels were not written before the detector could be");
    assert_eq!(fx.fit("Ro", &pos, &neg)["state"], "done", "and once the folder is writable again, the same name fits");
}

#[test]
fn a_library_switched_under_a_job_warns_a_fit_and_fails_an_apply() {
    let mut fx = Fx::new("libswitch");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("Keep", &pos, &neg);
    // an apply in flight when the library is opened elsewhere
    let release = gate(&mut fx, "g");
    let a = fx.run("detector.apply", json!({"name": "Keep", "ids": all(&pos, &neg)}));
    let other = fx.dir.join("lib2");
    fx.s.open_library(&other, false).unwrap();
    fx.s.ml_attach_store().unwrap();
    release.store(true, Ordering::SeqCst);
    wait_for(|| {
        fx.s.drain_detect();
        fx.s.ml.detect.record(a["job"].as_u64().unwrap()).is_none_or(|r| r.state != JobState::Waiting)
    });
    if let Some(r) = fx.s.ml.detect.record(a["job"].as_u64().unwrap()) {
        assert_eq!((r.state, r.error.as_ref().map(|e| e.0)), (JobState::Failed, Some(DetectorFault::LibraryChanged)), "{:?}", r.error);
    }
    assert_eq!(refused(&fx.run("detector.show", json!({}))), "NoResult", "no ranking from the old library is held");
    // a fit in flight: done, with the warning, its label file in the library it began in
    let (pos2, neg2) = fx.labelled(12, 10);
    let release = gate(&mut fx, "g2");
    let f = fx.run("detector.fit", json!({"name": "Moved", "positives": {"ids": &pos2}, "negatives": {"ids": &neg2}}));
    let third = fx.dir.join("lib3");
    fx.s.open_library(&third, false).unwrap();
    fx.s.ml_attach_store().unwrap();
    release.store(true, Ordering::SeqCst);
    wait_for(|| fx.run("detector.status", json!({"job": f["job"]}))["state"] == "done");
    let st = fx.run("detector.status", json!({"job": f["job"]}));
    assert!(st["warnings"].as_array().unwrap().iter().any(|w| w == "LibraryChangedDuringJob"), "{st}");
    assert!(fx.detector_file("Moved").is_file());
    assert!(files::labels_path(&other, "Moved").is_file(), "the labels went to the library the fit began in");
    assert!(!files::labels_path(&third, "Moved").exists(), "and not to the library switched to");
}

#[test]
fn a_fit_that_would_overwrite_an_unreadable_detector_is_refused_at_once_even_with_restricted_given() {
    let mut fx = Fx::new("badold");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("B", &pos, &neg);
    std::fs::write(fx.detector_file("B"), b"not json").unwrap();
    let (before_labels, steps) = (std::fs::read(fx.labels_file("B")).unwrap(), fx.s.ml.detect.jobs.len());
    for restricted in [json!(true), json!(false)] {
        let r = fx.run(
            "detector.fit",
            json!({"name": "B", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "overwrite": true, "restricted": restricted}),
        );
        assert_eq!(refused(&r), "BadFile", "{r}");
    }
    assert_eq!(fx.s.ml.detect.jobs.len(), steps, "no job was started, so no fit was run first");
    assert_eq!(std::fs::read(fx.labels_file("B")).unwrap(), before_labels);
}

// ----- emptying the trash

/// The names in `dir`, sorted (none when there is no folder).
fn names(dir: &std::path::Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

/// Fits and removes `n` detectors, so each trash holds `n` files; returns the two trash folders.
fn trashed(fx: &mut Fx, pos: &[u64], neg: &[u64], n: usize) -> (PathBuf, PathBuf) {
    for i in 0..n {
        assert_eq!(fx.fit(&format!("Gone {i}"), pos, neg)["state"], "done");
        fx.run("detector.remove", json!({"name": format!("Gone {i}")}));
    }
    (fx.models.join("trash"), fx.lib.join("detector-labels").join("trash"))
}

fn empty(fx: &mut Fx) -> Value {
    fx.run("detector.emptyTrash", json!({"confirm": true}))
}

#[test]
fn emptying_the_trash_needs_confirm_and_deletes_both_folders_but_nothing_live() {
    let mut fx = Fx::new("trashboth");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("Stays", &pos, &neg);
    fx.fit_overwrite("Stays", &pos, &neg); // a `.prev` beside the live labels
    fx.fit("Goes", &pos, &neg);
    fx.fit_overwrite("Goes", &pos, &neg); // and one that goes to the trash with its detector
    fx.run("detector.remove", json!({"name": "Goes"}));
    fx.fit("Renamed", &pos, &neg);
    fx.run("detector.rename", json!({"name": "Renamed", "to": "Kept Name"}));
    let (models_trash, label_trash) = (fx.models.join("trash"), fx.lib.join("detector-labels").join("trash"));
    let (in_models, in_labels) = (names(&models_trash), names(&label_trash));
    assert_eq!((in_models.len(), in_labels.len()), (2, 3), "{in_models:?} {in_labels:?}");
    let live = (names(&fx.models), names(&fx.lib.join("detector-labels")));
    for bad in [json!(null), json!({}), json!({"confirm": false}), json!({"confirm": "yes"})] {
        let e = fx.s.execute("detector.emptyTrash", &bad).unwrap_err().to_string();
        assert!(e.contains("confirm"), "{bad}: {e}");
    }
    assert_eq!((names(&models_trash), names(&label_trash)), (in_models, in_labels), "nothing deleted without confirm");
    let revision = fx.s.catalog.revision;
    let r = empty(&mut fx);
    assert_eq!(
        (r["refused"].clone(), r["deleted"].clone(), r["kept"].clone(), r["truncated"].clone()),
        (json!(false), json!(5), json!(0), json!(false)),
        "{r}"
    );
    assert_eq!(r["failed"], json!([]));
    assert!(r["note"].as_str().unwrap().contains("other libraries"), "{r}");
    assert!(names(&models_trash).is_empty() && names(&label_trash).is_empty());
    assert_eq!((names(&fx.models), names(&fx.lib.join("detector-labels"))), live, "the live files are as they were");
    assert_eq!(fx.run("detector.list", json!({}))["detectors"].as_array().unwrap().len(), 2);
    assert_eq!(fx.s.catalog.revision, revision, "the catalog is not touched");
    // an empty trash is a success with nothing to do
    assert_eq!(empty(&mut fx)["deleted"], 0);
}

#[test]
fn a_missing_trash_an_unset_models_folder_and_a_library_in_memory() {
    let mut fx = Fx::new("trashnone");
    let r = empty(&mut fx);
    assert_eq!((r["refused"].clone(), r["deleted"].clone(), r["kept"].clone()), (json!(false), json!(0), json!(0)), "{r}");
    // no CLIP model is needed: a session that never installed one empties a trash it finds
    let dir = temp_dir("trashbare");
    let models = dir.join("ml-models");
    let trash = models.join("trash");
    std::fs::create_dir_all(&trash).unwrap();
    let name = format!("{}.20261216T101010000-0", files::detector_path(&models, "Old").file_name().unwrap().to_str().unwrap());
    std::fs::write(trash.join(&name), b"x").unwrap();
    let mut s = Session::new(); // a library in memory: there is no label trash to look for
    s.ml_models_dir = Some(models);
    let r = s.execute("detector.emptyTrash", &json!({"confirm": true})).unwrap();
    assert_eq!(r["deleted"], 1, "{r}");
    s.ml_models_dir = None;
    let r = s.execute("detector.emptyTrash", &json!({"confirm": true})).unwrap();
    assert_eq!(refused(&r), "ModelsFolderUnset");
}

#[test]
fn only_trashed_detector_files_are_deleted_and_everything_else_is_kept() {
    let mut fx = Fx::new("trashforeign");
    let (pos, neg) = fx.labelled(12, 10);
    let (models_trash, label_trash) = trashed(&mut fx, &pos, &neg, 1);
    let det = files::detector_path(&fx.models, "Other").file_name().unwrap().to_str().unwrap().to_string();
    let lab = files::labels_path(&fx.lib, "Other").file_name().unwrap().to_str().unwrap().to_string();
    let stamp = "20261216T101010000";
    // files that are not ours, or not trashed names, in each folder
    let foreign_models =
        vec!["notes.txt".to_string(), det.clone(), format!("{det}.backup"), format!("photo.jpg.{stamp}-0"), format!("{lab}.{stamp}-0")];
    let foreign_labels =
        vec![".DS_Store".to_string(), lab.clone(), format!("{lab}.prev"), format!("notes.json.{stamp}-0"), format!("{det}.{stamp}-x")];
    for n in &foreign_models {
        std::fs::write(models_trash.join(n), b"theirs").unwrap();
    }
    for n in &foreign_labels {
        std::fs::write(label_trash.join(n), b"theirs").unwrap();
    }
    // a folder with a trashed file's name, holding a file
    let sub = models_trash.join(format!("{det}.{stamp}-1"));
    std::fs::create_dir(&sub).unwrap();
    std::fs::write(sub.join(format!("{det}.{stamp}-2")), b"deeper").unwrap();
    let mut kept_models = foreign_models.clone();
    kept_models.push(format!("{det}.{stamp}-1"));
    let outside = fx.dir.join("outside.json");
    std::fs::write(&outside, b"precious").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, models_trash.join(format!("{det}.{stamp}-3"))).unwrap();
        kept_models.push(format!("{det}.{stamp}-3"));
    }
    kept_models.sort();
    let mut kept_labels = foreign_labels.clone();
    kept_labels.sort();
    let r = empty(&mut fx);
    assert_eq!(r["deleted"], 2, "the two files remove trashed: {r}");
    assert_eq!(r["kept"].as_u64().unwrap() as usize, kept_models.len() + kept_labels.len(), "{r}");
    assert_eq!(r["failed"], json!([]));
    assert_eq!(names(&models_trash), kept_models);
    assert_eq!(names(&label_trash), kept_labels);
    assert_eq!(std::fs::read(&outside).unwrap(), b"precious", "no link is followed");
    assert_eq!(std::fs::read(sub.join(format!("{det}.{stamp}-2"))).unwrap(), b"deeper", "nothing below the folder is touched");
}

#[cfg(unix)]
#[test]
fn a_linked_trash_folder_is_refused_before_anything_is_deleted() {
    for (i, which) in ["models", "labels", "labels folder"].into_iter().enumerate() {
        let mut fx = Fx::new(&format!("trashlink-{i}"));
        let (pos, neg) = fx.labelled(12, 10);
        let (models_trash, label_trash) = trashed(&mut fx, &pos, &neg, 1);
        let linked = match which {
            "models" => models_trash.clone(),
            "labels" => label_trash.clone(),
            _ => fx.lib.join("detector-labels"),
        };
        let elsewhere = fx.dir.join("elsewhere");
        std::fs::rename(&linked, &elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &linked).unwrap();
        let before = (names(&models_trash), names(&label_trash));
        let r = empty(&mut fx);
        assert_eq!(refused(&r), "BadFile", "{which}: {r}");
        assert!(r["message"].as_str().unwrap().contains("nothing was deleted"), "{r}");
        assert_eq!((names(&models_trash), names(&label_trash)), before, "{which}: neither folder was emptied");
        assert_eq!(before.0.len() + before.1.len(), 2);
    }
}

#[cfg(unix)]
#[test]
fn a_delete_that_fails_is_reported_with_its_path() {
    use std::os::unix::fs::PermissionsExt;
    let mut fx = Fx::new("trashfail");
    let (pos, neg) = fx.labelled(12, 10);
    let (models_trash, label_trash) = trashed(&mut fx, &pos, &neg, 1);
    std::fs::set_permissions(&models_trash, std::fs::Permissions::from_mode(0o500)).unwrap();
    let writable = std::fs::write(models_trash.join("probe"), b"x").is_ok();
    let r = empty(&mut fx);
    std::fs::set_permissions(&models_trash, std::fs::Permissions::from_mode(0o700)).unwrap();
    if writable {
        lcc_testkit::skip!(System, "the folder can be written despite its mode (running as root?)");
        return;
    }
    assert_eq!((r["refused"].clone(), r["deleted"].clone()), (json!(false), json!(1)), "the other folder is still emptied: {r}");
    let failed = r["failed"].as_array().unwrap();
    assert_eq!(failed.len(), 1, "{r}");
    let left = names(&models_trash);
    assert_eq!(failed[0]["file"], models_trash.join(&left[0]).display().to_string());
    assert!(!failed[0]["message"].as_str().unwrap().is_empty());
    assert!(names(&label_trash).is_empty());
    assert_eq!(empty(&mut fx)["deleted"], 1, "and it goes once the folder can be written");
}

#[test]
fn another_librarys_label_trash_is_left_alone() {
    let mut fx = Fx::new("trashother");
    let (pos, neg) = fx.labelled(12, 10);
    let (models_trash, first_labels) = trashed(&mut fx, &pos, &neg, 1);
    let held = names(&first_labels);
    assert_eq!(held.len(), 1);
    let other = fx.dir.join("lib2");
    fx.s.open_library(&other, false).unwrap();
    let r = empty(&mut fx);
    assert_eq!(r["deleted"], 1, "only the shared models trash: {r}");
    assert!(names(&models_trash).is_empty());
    assert_eq!(names(&first_labels), held);
}

#[test]
fn a_very_full_trash_is_emptied_in_bounded_passes() {
    let mut fx = Fx::new("trashmany");
    let (pos, neg) = fx.labelled(12, 10);
    let (models_trash, label_trash) = trashed(&mut fx, &pos, &neg, 3);
    fx.s.ml.detect.limits.max_trash_entries = 3;
    let r = empty(&mut fx);
    assert_eq!((r["deleted"].clone(), r["truncated"].clone()), (json!(6), json!(false)), "exactly at the bound: {r}");
    let _ = trashed(&mut fx, &pos, &neg, 3);
    fx.s.ml.detect.limits.max_trash_entries = 2;
    let r = empty(&mut fx);
    assert_eq!((r["deleted"].clone(), r["truncated"].clone()), (json!(4), json!(true)), "one over: {r}");
    assert_eq!((names(&models_trash).len(), names(&label_trash).len()), (1, 1));
    let r = empty(&mut fx);
    assert_eq!((r["deleted"].clone(), r["truncated"].clone()), (json!(2), json!(false)), "{r}");
}

// ----- a refit keeps every saved label

/// The ways a labelled photo can stop being usable, and back.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Gone {
    Deleted,
    Local,
    Unknown,
    Changed,
}

impl Gone {
    fn count_key(self) -> &'static str {
        match self {
            Gone::Deleted => "skippedDeleted",
            Gone::Local => "skippedLocal",
            Gone::Unknown => "unknownIds",
            Gone::Changed => "changedFingerprint",
        }
    }

    /// Makes `id` unusable this way; returns what brings it back.
    fn apply(self, fx: &mut Fx, id: u64) -> Op {
        let id = PhotoId(id);
        let photo = fx.s.catalog.photo(id).unwrap().clone();
        let content = |width, height, file_size, content_hash| Op::SetContent {
            id,
            width,
            height,
            file_size,
            content_hash,
            preview_only: None,
            preview_checked: String::new(),
        };
        let (op, back) = match self {
            Gone::Deleted => (Op::SetDeleted { id, deleted: true }, Op::SetDeleted { id, deleted: false }),
            Gone::Local => (Op::SetLocal { id, local: true }, Op::SetLocal { id, local: false }),
            Gone::Unknown => (Op::RemovePhoto { id }, Op::AddPhoto { photo: Box::new((*photo).clone()) }),
            Gone::Changed => (
                content(photo.width, photo.height, 999, Some("other content".into())),
                content(photo.width, photo.height, photo.file_size, photo.content_hash.clone()),
            ),
        };
        fx.s.commit("gone", op).unwrap();
        back
    }
}

fn refit(fx: &mut Fx, extra: Value) -> Value {
    let mut p = json!({"name": "Keep", "wait": true});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    fx.run("detector.refit", p)
}

fn saved(fx: &Fx) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let l = files::read_labels(&fx.labels_file("Keep")).unwrap();
    (l.positives, l.negatives)
}

#[test]
fn a_label_survives_two_refits_while_its_photo_is_unusable_and_counts_again_after() {
    for gone in [Gone::Deleted, Gone::Local, Gone::Unknown, Gone::Changed] {
        let mut fx = Fx::new(&format!("keep-{gone:?}"));
        let (pos, neg) = fx.labelled(12, 10);
        fx.fit("Keep", &pos, &neg);
        let labels = saved(&fx);
        assert_eq!((labels.0.len(), labels.1.len()), (120, 120));
        let vectors: Vec<(u64, u64, Vec<f32>)> = [pos[5], neg[25]]
            .into_iter()
            .map(|i| {
                let fp = super::super::photo_fingerprint(fx.s.catalog.photo(PhotoId(i)).unwrap());
                (i, fp, fx.s.ml.store.as_ref().unwrap().get(i, fp).unwrap().to_vec())
            })
            .collect();
        // one photo of each class goes
        let back = [gone.apply(&mut fx, pos[5]), gone.apply(&mut fx, neg[25])];
        for round in 1..=2 {
            let st = refit(&mut fx, json!({}));
            assert_eq!(st["state"], "done", "{gone:?} {round}: {st}");
            for class in ["positives", "negatives"] {
                let c = &st["counts"][class];
                assert_eq!(c[gone.count_key()], 1, "{gone:?} {round} {class}: {st}");
                assert_eq!(
                    (c["featurised"].clone(), c["notIndexed"].clone(), c["requested"].clone()),
                    (json!(119), json!(0), json!(120)),
                    "{gone:?}: {st}"
                );
            }
            assert_eq!(saved(&fx), labels, "{gone:?} {round}: every label is there, with the fingerprint it was made on");
        }
        for op in back {
            fx.s.commit("back", op).unwrap();
        }
        if gone == Gone::Changed {
            // a replaced file loses its vector (`content_replaced`), also when it is put back: index it again
            let store = fx.s.ml.store.as_mut().unwrap();
            for (i, fp, v) in vectors {
                assert!(store.get(i, fp).is_none());
                store.insert(i, fp, v).unwrap();
            }
        }
        let st = refit(&mut fx, json!({}));
        for class in ["positives", "negatives"] {
            let c = &st["counts"][class];
            assert_eq!((c["featurised"].clone(), c[gone.count_key()].clone()), (json!(120), json!(0)), "{gone:?} back: {st}");
        }
        assert_eq!(saved(&fx), labels);
    }
}

#[test]
fn a_refused_refit_leaves_the_label_file_as_it_is() {
    let mut fx = Fx::new("keeprefused");
    let (pos, neg) = fx.labelled(12, 10);
    fx.run("detector.fit", json!({"name": "Keep", "positives": {"ids": &pos}, "negatives": {"ids": &neg}, "restricted": true, "wait": true}));
    refit(&mut fx, json!({})); // so that there is a `.prev` generation to leave alone as well
    let label = fx.labels_file("Keep");
    let prev = files::prev_path(&label);
    let detector = fx.detector_file("Keep");
    let bytes = |p: &std::path::Path| std::fs::read(p).unwrap();
    let before = (bytes(&label), bytes(&prev), bytes(&detector));
    // nearly every positive is deleted: too few to train on
    let ops: Vec<Op> = pos[..110].iter().map(|i| Op::SetDeleted { id: PhotoId(*i), deleted: true }).collect();
    fx.s.commit("delete", Op::Batch { ops }).unwrap();
    let r = refit(&mut fx, json!({}));
    assert_eq!(refused(&r), "TooFewExamples", "{r}");
    assert_eq!((bytes(&label), bytes(&prev), bytes(&detector)), before);
    // the fit cap counts every saved label, and says how to start over
    fx.s.ml.detect.limits.fit.max_frames = 239;
    let r = refit(&mut fx, json!({}));
    assert_eq!(refused(&r), "ScopeTooLarge", "{r}");
    assert!(r["message"].as_str().unwrap().contains("overwrite"), "{r}");
    assert_eq!((bytes(&label), bytes(&prev), bytes(&detector)), before);
    fx.s.ml.detect.limits.fit.max_frames = 240;
    let ops: Vec<Op> = pos[..100].iter().map(|i| Op::SetDeleted { id: PhotoId(*i), deleted: false }).collect();
    fx.s.commit("restore", Op::Batch { ops }).unwrap();
    let st = refit(&mut fx, json!({}));
    assert_eq!(st["state"], "done", "exactly at the cap, with ten still deleted: {st}");
    assert_eq!(st["result"]["restricted"], true, "restricted is inherited as before");
    assert!(files::read_labels(&label).unwrap().restricted);
    assert_eq!(saved(&fx).0.len(), 120);
    // a fresh `fit` with `overwrite` is how stale entries are cleared: it is exactly its sources
    fx.fit_overwrite("Keep", &pos, &neg);
    assert_eq!(saved(&fx).0.len(), 110);
}

#[test]
fn only_remove_takes_a_label_out_and_add_labels_a_changed_photo_as_it_is_now() {
    let mut fx = Fx::new("keepedit");
    let (pos, neg) = fx.labelled(12, 10);
    fx.fit("Keep", &pos, &neg);
    let old = saved(&fx).0;
    let fp_of = |v: &[(u64, u64)], id: u64| v.iter().find(|(i, _)| *i == id).map(|(_, f)| *f);
    let _ = Gone::Deleted.apply(&mut fx, pos[1]);
    let _ = Gone::Changed.apply(&mut fx, pos[2]);
    let now = super::super::photo_fingerprint(fx.s.catalog.photo(PhotoId(pos[2])).unwrap());
    assert_ne!(Some(now), fp_of(&old, pos[2]));
    // the changed photo has a vector of its own now, but nobody has labelled it
    fx.s.ml.store.as_mut().unwrap().insert(pos[2], now, vec![1.0, 0.0, 0.0, 0.0]).unwrap();
    let r = fx.run("detector.apply", json!({"name": "Keep", "ids": [pos[0], pos[2]], "wait": true}));
    let ranked = fx.run("detector.status", json!({"job": r["job"], "include": "ranked"}))["result"]["ranked"].clone();
    let trained = |id: u64| ranked.as_array().unwrap().iter().find(|x| x["id"] == id).unwrap()["trained"].clone();
    assert_eq!((trained(pos[0]), trained(pos[2])), (json!(true), json!(false)), "a kept label does not mark other content as trained on");
    let st = refit(&mut fx, json!({}));
    assert_eq!(st["counts"]["positives"]["changedFingerprint"], 1, "{st}");
    assert_eq!(fp_of(&saved(&fx).0, pos[2]), fp_of(&old, pos[2]), "never re-stamped by a refit");
    // naming it again labels the photo as it is now; `remove` takes a deleted photo's label out by id
    let st = refit(&mut fx, json!({"add": {"positives": {"ids": [pos[2]]}}, "remove": {"positives": {"ids": [pos[1]]}}}));
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["counts"]["positives"]["changedFingerprint"], 0, "{st}");
    let after = saved(&fx).0;
    assert_eq!(fp_of(&after, pos[2]), Some(now));
    assert_eq!(fp_of(&after, pos[1]), None);
    assert_eq!(after.len(), 119);
    // an add of a photo that cannot be used keeps the label it already has, and makes none where there is none
    let _ = Gone::Deleted.apply(&mut fx, pos[3]);
    let st = refit(&mut fx, json!({"add": {"positives": {"ids": [pos[3], 999_999]}}}));
    assert_eq!(st["counts"]["positives"]["unknownIds"], 1, "{st}");
    let last = saved(&fx).0;
    assert_eq!(fp_of(&last, pos[3]), fp_of(&old, pos[3]));
    assert_eq!(last.len(), 119);
}

// ----- best match is one order among others, and the scores go with the ranking

/// The shown photos.
fn shown(fx: &mut Fx) -> Vec<u64> {
    fx.s.visible_cloned().iter().map(|p| p.0).collect()
}

/// An apply over everything, shown: the detector's job number and the ids best first.
fn ranked_view(fx: &mut Fx, top: usize) -> (u64, Vec<u64>, Vec<u64>, Vec<u64>) {
    let (pos, neg, job) = applied(fx, "Order");
    fx.run("detector.show", json!({"top": top}));
    let best = shown(fx);
    (job, best, pos, neg)
}

#[test]
fn another_sort_reorders_the_same_set_and_best_match_brings_the_ranking_back() {
    let mut fx = Fx::new("bestmatch");
    let (job, best, ..) = ranked_view(&mut fx, 40);
    assert_eq!(best.len(), 40);
    assert_eq!(fx.s.filter.ranked_by, Some(job));
    assert!(fx.s.rank_order_shown() && fx.s.ranked_list_shown());
    let only = fx.s.filter.only.clone();
    let mut by_time = best.clone();
    by_time.sort_unstable(); // ids were given out in capture order
    let chip = |fx: &mut Fx| crate::filter_chips(&fx.s.filter, &fx.s.catalog).iter().any(|c| c.label == "Only 40 photos");
    fx.run("library.sort", json!({"key": "captureDate", "ascending": true}));
    assert_eq!(shown(&mut fx), by_time, "the same photos by capture time");
    assert!(!fx.s.filter.ordered_only && !fx.s.rank_order_shown());
    assert!(fx.s.ranked_list_shown() && fx.s.filter.only == only && chip(&mut fx), "the set and its chip stay");
    // the direction alone re-orders it too
    fx.run("library.sort", json!({"ascending": false}));
    let mut reversed = by_time.clone();
    reversed.reverse();
    assert_eq!(shown(&mut fx), reversed);
    fx.run("library.sort", json!({"key": "bestMatch"}));
    assert_eq!(shown(&mut fx), best, "exactly the ranking's order");
    assert_eq!((fx.s.sort.key, fx.s.sort.ascending), (lcc_catalog::SortKey::CaptureDate, false), "the chosen sort is kept for after");
    // a direction from best match leaves it, on the sort kept underneath
    fx.run("library.sort", json!({"ascending": true}));
    assert_eq!(shown(&mut fx), by_time);
    // Best match is one undoable view step, like any other order
    fx.run("library.sort", json!({"key": "bestMatch"}));
    fx.run("edit.undo", json!({}));
    assert!(!fx.s.filter.ordered_only);
    // a shuffle is another order as well
    fx.run("library.sort", json!({"key": "bestMatch"}));
    fx.run("library.shuffle", json!({"seed": 5}));
    assert!(!fx.s.filter.ordered_only && fx.s.ranked_list_shown());
    // only a date grouping keeps best match
    fx.run("library.sort", json!({"key": "bestMatch"}));
    fx.run("library.sort", json!({"group": "day"}));
    assert!(fx.s.filter.ordered_only);
    assert_eq!(shown(&mut fx), best);
    // Clear Filter ends it all
    fx.run("library.clearFilter", json!({}));
    assert!(fx.s.filter.ranked_by.is_none() && !fx.s.filter.ordered_only);
    assert!(fx.s.execute("library.sort", &json!({"key": "bestMatch"})).is_err());
}

#[test]
fn best_match_is_refused_without_a_ranking_and_has_no_direction() {
    let mut fx = Fx::new("nobest");
    let (pos, _neg) = fx.labelled(12, 10);
    let refused_sort = |fx: &mut Fx| fx.s.execute("library.sort", &json!({"key": "bestMatch"})).is_err();
    assert!(refused_sort(&mut fx), "nothing is ranked");
    // a list that is not a detector's ranking (Find Similar, a script's `only`)
    fx.s.show_only(pos[..5].iter().map(|i| PhotoId(*i)).collect());
    assert!(refused_sort(&mut fx));
    let (_job, ..) = ranked_view(&mut fx, 10);
    for bad in [json!({"key": "bestMatch", "ascending": true}), json!({"key": "bestMatch", "seed": 1}), json!({"key": "bestMatch", "group": "week"})]
    {
        assert!(fx.s.execute("library.sort", &bad).is_err(), "{bad}");
    }
    assert!(!refused_sort(&mut fx));
    // a script that sets its own list takes the ranking away with it
    fx.run("library.filter", json!({"only": [pos[0], pos[1]]}));
    assert!(fx.s.filter.ranked_by.is_none() && !fx.s.filter.ordered_only && refused_sort(&mut fx));
    // while other filters on top of a ranking keep it
    let (..) = ranked_view(&mut fx, 10);
    fx.run("library.filter", json!({"rating": 1, "ratingOp": "atLeast"}));
    assert!(fx.s.filter.ranked_by.is_some() && fx.s.filter.ordered_only);
}

#[test]
fn a_stack_is_collapsed_again_under_a_sort_and_open_in_best_match() {
    let mut fx = Fx::new("beststack");
    let (pos, neg, _job) = applied(&mut fx, "Order");
    fx.run("library.select", json!({"ids": &pos[..3], "active": pos[0]}));
    fx.run("stack.group", json!({"ids": &pos[..3], "collapsed": true}));
    fx.run("detector.show", json!({"top": 400}));
    let members = |v: &[u64]| v.iter().filter(|i| pos[..3].contains(i)).count();
    assert_eq!(members(&shown(&mut fx)), 3, "best match shows every member where it ranks");
    fx.run("library.sort", json!({"key": "captureDate", "ascending": true}));
    assert_eq!(members(&shown(&mut fx)), 1, "a sort shows the stack as it shows it everywhere");
    assert_eq!(shown(&mut fx).len(), pos.len() + neg.len() - 2);
    fx.run("library.sort", json!({"key": "bestMatch"}));
    assert_eq!(members(&shown(&mut fx)), 3);
}

#[test]
fn sources_custom_order_date_headers_and_the_ranking() {
    let mut fx = Fx::new("bestsource");
    let (pos, _neg, _job) = applied(&mut fx, "Order");
    fx.run("library.select", json!({"ids": &pos[..4], "active": pos[0]}));
    let album = fx.run("album.create", json!({"name": "Mine", "addSelected": true}))["id"].as_u64().unwrap();
    fx.run("detector.show", json!({"top": 30}));
    let best = shown(&mut fx);
    // no date headers over best match; they are back with a date sort
    assert_eq!(fx.run("library.groups", json!({"by": "day"})), json!([]));
    fx.run("library.sort", json!({"key": "captureDate"}));
    assert!(!fx.run("library.groups", json!({"by": "day"})).as_array().unwrap().is_empty());
    fx.run("library.sort", json!({"key": "bestMatch"}));
    // Custom Order has nothing to sort in All Photos: refused, and best match stays
    assert!(fx.s.execute("library.sort", &json!({"key": "custom"})).is_err());
    assert!(fx.s.filter.ordered_only);
    assert_eq!(shown(&mut fx), best);
    // in a collection it is one more order to choose
    fx.run("library.source", json!({"kind": "album", "id": album}));
    fx.run("detector.show", json!({"top": 30}));
    fx.run("library.sort", json!({"key": "custom"}));
    assert_eq!((fx.s.sort.key, fx.s.filter.ordered_only), (lcc_catalog::SortKey::Custom, false));
    fx.run("library.sort", json!({"key": "captureDate"}));
    fx.run("library.sort", json!({"key": "bestMatch"}));
    // Recently Added keeps its own order and its headers
    fx.s.source = crate::LibrarySource::RecentlyAdded;
    assert!(!fx.s.rank_order_shown() && !fx.s.source_keeps_rank() && fx.s.ranked_list_shown());
    assert!(!fx.run("library.groups", json!({"by": "day"})).as_array().unwrap().is_empty());
    // the ranking is remembered with its source like the rest of the filter
    fx.s.source = crate::LibrarySource::All;
    fx.s.remember_filters = true;
    fx.s.lock_filters = false;
    fx.run("library.clearFilter", json!({}));
    fx.run("detector.show", json!({"top": 30}));
    fx.run("library.source", json!({"kind": "recentlyAdded"}));
    assert!(!fx.s.ranked_list_shown());
    fx.run("library.source", json!({"kind": "all"}));
    assert_eq!(shown(&mut fx), best);
    assert!(fx.s.rank_order_shown());
}

#[test]
fn saved_rules_carry_no_ranking() {
    let mut fx = Fx::new("bestsaved");
    let (..) = ranked_view(&mut fx, 6);
    fx.run("library.filter", json!({"rating": 0, "kind": "image"}));
    assert!(fx.s.filter.ranked_by.is_some() && fx.s.filter.ordered_only);
    fx.run("filter.savePreset", json!({"name": "P"}));
    let preset = serde_json::to_string(&fx.s.filter_presets).unwrap();
    assert!(!preset.contains("rankedBy") && !preset.contains("orderedOnly"), "{preset}");
    // a smart collection from the ranked view, and rules given by hand, store neither field
    let a = fx.run("album.createSmart", json!({"name": "From view"}))["id"].as_u64().unwrap();
    let b =
        fx.run("album.createSmart", json!({"name": "By hand", "rules": {"rating": 1, "orderedOnly": true, "rankedBy": 3}}))["id"].as_u64().unwrap();
    for id in [a, b] {
        let rules = fx.s.catalog.album(AlbumId(id)).unwrap().smart.clone().unwrap();
        assert!(!rules.ordered_only && rules.ranked_by.is_none(), "{rules:?}");
        let text = serde_json::to_string(&rules).unwrap();
        assert!(!text.contains("rankedBy") && !text.contains("orderedOnly"), "{text}");
    }
}

#[test]
fn scores_are_the_results_scores_and_only_while_they_are_held() {
    let mut fx = Fx::new("scores");
    let (job, best, pos, neg) = ranked_view(&mut fx, 50);
    let ranked = fx.run("detector.status", json!({"job": job, "include": "ranked", "limit": 1000}))["result"]["ranked"].clone();
    let scores = fx.s.detector_shown_scores().expect("scores of the shown ranking");
    for r in ranked.as_array().unwrap() {
        let id = PhotoId(r["id"].as_u64().unwrap());
        assert_eq!(scores.get(&id).copied(), r["score"].as_f64(), "{id:?}");
    }
    assert!(best.iter().all(|i| scores.contains_key(&PhotoId(*i))));
    // another order keeps them
    fx.run("library.sort", json!({"key": "fileName"}));
    assert!(fx.s.detector_shown_scores().is_some());
    // no ranking shown: none
    fx.run("library.clearFilter", json!({}));
    assert!(fx.s.detector_shown_scores().is_none());
    fx.run("detector.show", json!({"top": 50}));
    assert!(fx.s.detector_shown_scores().is_some());
    // a later apply replaces the held result: the shown set is the old job's, so it has none (never the new one's)
    let other = fx.run("detector.apply", json!({"name": "Order", "ids": all(&pos, &neg), "wait": true}));
    assert_eq!(other["state"], "done");
    assert!(fx.s.detector_shown_scores().is_none());
    assert!(fx.s.ranked_list_shown(), "the order can still be brought back: it is in the list");
    fx.run("detector.show", json!({"top": 50}));
    assert!(fx.s.detector_shown_scores().is_some());
    fx.run("detector.discard", json!({}));
    assert!(fx.s.detector_shown_scores().is_none(), "discarded");
    fx.run("library.sort", json!({"key": "fileName"}));
    fx.run("library.sort", json!({"key": "bestMatch"}));
    // another model: none
    let (..) =
        (fx.run("detector.apply", json!({"name": "Order", "ids": all(&pos, &neg), "wait": true})), fx.run("detector.show", json!({"top": 50})));
    assert!(fx.s.detector_shown_scores().is_some());
    let src2 = fx.dir.join("clip-src2");
    lcc_ml::Clip::write_synthetic_dir(&src2, "test-clip-2").unwrap();
    fx.run("ml.models.install", json!({"path": src2.to_string_lossy(), "acknowledged": true}));
    fx.run("ml.models.select", json!({"id": "test-clip-2"}));
    assert!(fx.s.detector_shown_scores().is_none(), "another model");
    fx.run("ml.models.select", json!({"id": "test-clip"}));
    assert!(fx.s.detector_shown_scores().is_some());
    // another library: none, whatever filter it is given
    let kept = fx.s.filter.clone();
    let third = fx.dir.join("lib3");
    fx.s.open_library(&third, false).unwrap();
    assert!(fx.s.detector_shown_scores().is_none());
    fx.s.filter = kept;
    assert!(fx.s.detector_shown_scores().is_none(), "the held ranking belongs to the other library");
}
