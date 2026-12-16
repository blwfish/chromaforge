//! Headless tests of a detector's ranked view in the grid: best match has no date headers, any sort brings them back,
//! the score badges follow the held ranking and their View-menu toggle, and Sort offers Best Match only for a ranking.

use std::time::Duration;

use lcc_catalog::{Op, Photo, PhotoId, Source};
use lcc_engine::Session;
use serde_json::{Value, json};

use crate::headless::Headless;
use crate::state::ViewMode;
use crate::{LccApp, Services};

const T: Duration = Duration::from_secs(30);
const SETTLE: Duration = Duration::from_secs(120);

/// A library of 48 demo-scene photos, 12 bursts of 4 on 12 days, the first six bursts of one scene and the rest of
/// another, indexed with the synthetic CLIP; a detector fitted on the two halves and applied to all of them.
fn ranked_library(dir: &std::path::Path) -> (Session, u64) {
    let src = dir.join("synthetic-src");
    lcc_engine::ml::write_synthetic_clip_dir(&src, "test-clip").unwrap();
    let mut s = Session::new();
    s.ml_models_dir = Some(dir.join("ml-models"));
    s.execute("ml.models.install", &json!({"path": src.to_string_lossy(), "acknowledged": true})).unwrap();
    let mut ops = Vec::new();
    for i in 0..48u64 {
        let id = PhotoId(i + 1);
        let burst = i / 4;
        let scene = if burst < 6 { 3 } else { 4 };
        let name = format!("p{i:02}.jpg");
        let photo = Photo::new(id, Source::Demo { scene }, &name, "JPEG", 600, 400, "2026-01-01T00:00:00");
        ops.push(Op::AddPhoto { photo: Box::new(photo) });
        ops.push(Op::SetCaptured { id, captured: Some(format!("2026-03-{:02}T10:00:{:02}", burst + 1, i % 4)) });
    }
    s.catalog.apply(Op::Batch { ops }).unwrap();
    s.execute("ml.index", &json!({"wait": true})).unwrap();
    let (pos, neg): (Vec<u64>, Vec<u64>) = ((1..=24).collect(), (25..=48).collect());
    let fit = s.execute("detector.fit", &json!({"name": "Scene", "positives": {"ids": pos}, "negatives": {"ids": neg}, "wait": true})).unwrap();
    assert_eq!(fit["state"], "done", "{fit}");
    let all: Vec<u64> = (1..=48).collect();
    let apply = s.execute("detector.apply", &json!({"name": "Scene", "ids": all, "wait": true})).unwrap();
    assert_eq!(apply["state"], "done", "{apply}");
    let job = apply["job"].as_u64().unwrap();
    (s, job)
}

fn harness(s: Session) -> Headless {
    let app = LccApp::new(s, Services { png: None, ..Default::default() });
    let mut h = Headless::new(app, [1600.0, 1000.0], 1.0);
    h.app.ui.view = ViewMode::PhotoGrid;
    h.settle(SETTLE);
    h
}

fn run(h: &mut Headless, id: &str, params: Value) {
    let r = h.request("engine.execute", json!({"command": id, "params": params}), T);
    assert_eq!(r["ok"], true, "{id}: {r}");
    h.settle(SETTLE);
}

fn headers(h: &Headless) -> usize {
    h.app.caches.grid.laid_out().expect("grid laid out").headers.len()
}

fn score_badges(h: &Headless) -> usize {
    h.app.widgets.iter().filter(|(w, _)| w.starts_with("badge:score:")).count()
}

fn thumbs(h: &Headless) -> usize {
    h.app.widgets.iter().filter(|(w, _)| w.starts_with("thumb:")).count()
}

#[test]
fn best_match_has_no_headers_and_scores_follow_the_ranking_and_the_toggle() {
    let dir = lcc_testkit::TempDir::new("lc-ui-detector-view");
    let (s, _job) = ranked_library(&dir);
    let mut h = harness(s);
    run(&mut h, "library.sort", json!({"group": "day"}));
    assert!(headers(&h) > 0, "by capture day to begin with: one header a day");
    assert_eq!(score_badges(&h), 0, "no ranking is shown");

    run(&mut h, "detector.show", json!({"top": 20}));
    assert_eq!(h.app.session.visible().len(), 20);
    assert_eq!(headers(&h), 0, "best match: no date headers");
    assert!(score_badges(&h) > 0 && score_badges(&h) <= thumbs(&h), "{} badges for {} thumbnails", score_badges(&h), thumbs(&h));

    run(&mut h, "library.sort", json!({"key": "captureDate"}));
    assert!(headers(&h) > 0, "a date sort has its headers again");
    assert!(score_badges(&h) > 0, "the scores stay under any sort");

    run(&mut h, "library.sort", json!({"key": "bestMatch"}));
    assert_eq!(headers(&h), 0);

    // the View menu toggle hides them, and the choice is part of the saved interface state
    let r = h.request("ui.menu.invoke", json!({"id": "view.detectorScores"}), T);
    assert_eq!(r["ok"], true, "{r}");
    h.settle(SETTLE);
    assert!(!h.app.ui.show_detector_scores);
    assert_eq!(score_badges(&h), 0);
    let saved = serde_json::to_value(&h.app.ui).unwrap();
    assert_eq!(saved["showDetectorScores"], false, "remembered");
    let back: crate::state::UiState = serde_json::from_value(saved).unwrap();
    assert!(!back.show_detector_scores);
    assert!(crate::state::UiState::default().show_detector_scores, "shown unless chosen otherwise");
    let old: crate::state::UiState = serde_json::from_value(json!({})).unwrap();
    assert!(old.show_detector_scores, "a settings file from before has no choice: shown");
    let r = h.request("ui.menu.invoke", json!({"id": "view.detectorScores", "params": {"show": true}}), T);
    assert_eq!(r["ok"], true, "{r}");
    h.settle(SETTLE);
    assert!(score_badges(&h) > 0);

    // no longer held: no badges, no error
    run(&mut h, "detector.discard", json!({}));
    assert_eq!(score_badges(&h), 0);
    run(&mut h, "library.clearFilter", json!({}));
    assert!(headers(&h) > 0);
}

#[test]
fn sort_offers_best_match_only_for_a_ranking_and_checks_one_order() {
    let dir = lcc_testkit::TempDir::new("lc-ui-detector-sort");
    let (s, _job) = ranked_library(&dir);
    let mut h = harness(s);
    let items = |h: &mut Headless| {
        let mut found = Vec::new();
        fn walk(nodes: &[crate::menubar::MenuNode], found: &mut Vec<(String, bool, Option<bool>)>) {
            for n in nodes {
                match n {
                    crate::menubar::MenuNode::Submenu { children, .. } => walk(children, found),
                    crate::menubar::MenuNode::Item { label, enabled, checked, .. } => found.push((label.clone(), *enabled, *checked)),
                    _ => {}
                }
            }
        }
        let menus = crate::menubar::menu_bar(&h.app);
        for (_, nodes) in &menus {
            walk(nodes, &mut found);
        }
        found
    };
    let get = |v: &[(String, bool, Option<bool>)], l: &str| v.iter().find(|(n, ..)| n == l).cloned().unwrap_or_else(|| panic!("no menu item {l}"));
    let before = items(&mut h);
    assert!(!get(&before, "Best Match").1, "nothing ranked: greyed");
    run(&mut h, "detector.show", json!({"top": 20}));
    let v = items(&mut h);
    assert_eq!((get(&v, "Best Match").1, get(&v, "Best Match").2), (true, Some(true)), "{:?}", get(&v, "Best Match"));
    assert_eq!(get(&v, "Capture Date").2, Some(false), "the sort underneath is not what is shown");
    assert_eq!((get(&v, "Ascending").2, get(&v, "Descending").2), (Some(false), Some(false)));
    run(&mut h, "library.sort", json!({"key": "fileName"}));
    let v = items(&mut h);
    assert_eq!((get(&v, "Best Match").1, get(&v, "Best Match").2), (true, Some(false)), "still offered");
    assert_eq!(get(&v, "File Name").2, Some(true));
}
