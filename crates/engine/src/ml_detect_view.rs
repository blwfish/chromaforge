//! `detector.show` and `detector.commit`: what is done with a held ranking. `show` is a view (the grid shows the
//! ranked photos, best first; nothing is written); `commit` ("Save as Collection") is the only write to the catalog
//! and happens only when asked (spec 5.3, decision D2).

use super::*;
use lcc_catalog::{Album, AlbumId, Op};

/// `show`'s default and largest list (each `show` step holds two copies of the id list in the view history).
const SHOW_DEFAULT_TOP: usize = 5_000;
const SHOW_MAX_TOP: usize = 20_000;

impl Session {
    /// The finished `apply` a command means: the one named, else the latest. Refusals: `JobRunning`
    /// (the job is still in flight), `NoResult` (an unknown job, a fit job, a failed or cancelled one, one whose ranking was replaced
    /// or discarded), then the library and model stamps (`LibraryChanged`, `ModelChanged`).
    fn detect_pick_held(&mut self, job: Option<u64>) -> Result<u64, Out> {
        let id = match job {
            Some(j) => {
                let Some(r) = self.ml.detect.record(j) else {
                    // (`status` says `NoSuchJob`; a command that needs a ranking has none for a job it does not know)
                    return Err(refuse(
                        DetectorFault::NoResult,
                        format!("no job {j} (only the latest {} are kept), so it has no ranking", self.ml.detect.limits.jobs_kept),
                    ));
                };
                if r.state == JobState::Waiting {
                    return Err(refuse(DetectorFault::JobRunning, format!("job {j} is still running")));
                }
                if r.kind != Kind::Apply {
                    return Err(refuse(DetectorFault::NoResult, format!("job {j} is a fit: it has no ranking (use `detector.apply`)")));
                }
                j
            }
            None => {
                if self.ml.detect.in_flight().is_some_and(|r| r.kind == Kind::Apply) {
                    return Err(refuse(DetectorFault::JobRunning, "an apply is still running"));
                }
                match &self.ml.detect.apply_slot {
                    Some(h) => h.job,
                    None => {
                        return Err(refuse(
                            DetectorFault::NoResult,
                            "no detector has been applied (or its ranking was discarded): run `detector.apply`",
                        ));
                    }
                }
            }
        };
        let Some(held) = self.ml.detect.apply_slot.take_if(|h| h.job == id) else {
            return Err(refuse(DetectorFault::NoResult, format!("job {id} has no ranking any more (replaced by a later apply, or discarded)")));
        };
        let checked = self.detect_stamp_check(&held);
        self.ml.detect.apply_slot = Some(held);
        checked?;
        Ok(id)
    }

    /// The held ranking's photos at or above `min_score`, without those deleted or gone since: `(ids, dropped)`.
    fn detect_ranked_ids(&self, min_score: Option<f64>) -> (Vec<(PhotoId, f64)>, usize) {
        let Some(h) = self.ml.detect.apply_slot.as_ref() else { return (Vec::new(), 0) };
        let (mut out, mut dropped) = (Vec::new(), 0usize);
        for r in &h.ranked {
            let score = jobs::score_of(r.z);
            if min_score.is_some_and(|m| score < m) {
                continue;
            }
            if self.catalog.photo(r.id).is_some_and(|p| !p.deleted) {
                out.push((r.id, score));
            } else {
                dropped += 1;
            }
        }
        (out, dropped)
    }

    /// `detector.show {job?, minScore?, top?}`.
    pub(crate) fn detector_show(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_show_inner(p))
    }

    fn detector_show_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.show";
        let m = params(p, C, &["job", "minScore", "top"])?;
        let job = opt_u64(m, "job", C)?;
        let min_score = opt_unit(m, "minScore", C)?;
        let top = match m.get("top") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .filter(|t| (1..=SHOW_MAX_TOP as u64).contains(t))
                    .ok_or_else(|| bad(C, format!("`top` is 1 to {SHOW_MAX_TOP}: a longer list makes every grid redraw slower")))?
                    as usize,
            ),
        };
        self.drain_detect();
        let id = self.detect_pick_held(job)?;
        let (mut ids, dropped) = self.detect_ranked_ids(min_score);
        let matched = ids.len();
        if matched == 0 {
            return Err(refuse(DetectorFault::NothingToShow, "no photo is left to show after the strength cutoff and the photos deleted since"));
        }
        let cap = top.unwrap_or(SHOW_DEFAULT_TOP);
        ids.truncate(cap);
        let returned = ids.len();
        let shown: HashSet<PhotoId> = ids.iter().map(|(i, _)| *i).collect();
        let detector = self.ml.detect.apply_slot.as_ref().map(|h| h.detector.clone()).unwrap_or_default();
        self.show_ranked(ids.into_iter().map(|(i, _)| i).collect(), id);
        let visible_count = self.visible().iter().filter(|i| shown.contains(i)).count();
        let mut rest = self.filter.clone();
        rest.only.clear();
        rest.only_none = false;
        rest.forget_rank();
        let other_filters = rest != lcc_catalog::Filter::default();
        let source_restricts = self.source != crate::LibrarySource::All;
        let rank_honoured = self.source_keeps_rank();
        let mut out = json!({
            "job": id,
            "detector": detector,
            "matched": matched,
            "returned": returned,
            "truncated": matched > returned,
            "dropped": dropped,
            "visibleCount": visible_count,
            "otherFiltersActive": other_filters,
            "sourceRestricts": source_restricts,
            "rankHonoured": rank_honoured,
            "scoresUncalibrated": true,
        });
        if let Some(o) = out.as_object_mut() {
            if !rank_honoured {
                o.insert("message".into(), json!("this source keeps its own order (Recently Added, a published collection), so the grid is not in rank order; show the ranking from All Photos or a folder"));
            } else if visible_count < returned {
                o.insert(
                    "message".into(),
                    json!(format!("{visible_count} of the {returned} ranked photos are visible: the source or another filter hides the rest")),
                );
            }
        }
        Ok(out)
    }

    /// The scores of the ranked set the grid shows, by photo, as `detector.show` and `status` give them: `None` when
    /// the view is no ranking, or the job that scored it is no longer held (discarded, replaced by a later apply, made
    /// in another library or under another model).
    pub fn detector_shown_scores(&mut self) -> Option<Arc<HashMap<PhotoId, f64>>> {
        if !self.ranked_list_shown() {
            return None;
        }
        let job = self.filter.ranked_by?;
        let held = self.ml.detect.apply_slot.as_ref().filter(|h| h.job == job && Arc::ptr_eq(&h.library, &self.library_identity))?;
        let (tag, scores) = (held.tag.clone(), Arc::clone(&held.scores));
        (self.detect_active_tag().as_deref() == Some(tag.as_str())).then_some(scores)
    }

    /// `detector.commit` ("Save as Collection"): the one command that writes the catalog.
    pub(crate) fn detector_commit(&mut self, p: &Value) -> crate::Result<Value> {
        finish_command(self.detector_commit_inner(p))
    }

    fn detector_commit_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.commit";
        let m = params(p, C, &["job", "minScore", "top", "into", "keywords"])?;
        let job = opt_u64(m, "job", C)?;
        let min_score = opt_unit(m, "minScore", C)?;
        let top = match m.get("top") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_u64().filter(|t| *t >= 1).ok_or_else(|| bad(C, "`top` is a whole number, 1 or more"))? as usize),
        };
        let into = match m.get("into") {
            None | Some(Value::Null) => None,
            Some(Value::Object(o)) => {
                if let Some(k) = o.keys().find(|k| !["album", "uniqueName"].contains(&k.as_str())) {
                    return Err(bad(C, format!("`into`: unknown key `{k}` (album, uniqueName)")).into());
                }
                let name = match o.get("album").filter(|v| !v.is_null()) {
                    None => None,
                    Some(Value::String(s)) if !s.trim().is_empty() && !s.chars().any(char::is_control) => Some(s.trim().to_string()),
                    Some(_) => return Err(bad(C, "`into.album` is a collection name").into()),
                };
                let unique = opt_bool(o, "uniqueName", C)?.unwrap_or(false);
                Some((name, unique))
            }
            Some(_) => return Err(bad(C, "`into` is {album?, uniqueName?}").into()),
        };
        let keywords = match m.get("keywords") {
            None | Some(Value::Null) => None,
            Some(Value::Object(o)) => {
                if let Some(k) = o.keys().find(|k| !["root", "tiers"].contains(&k.as_str())) {
                    return Err(bad(C, format!("`keywords`: unknown key `{k}` (root, tiers)")).into());
                }
                let root = match o.get("root").filter(|v| !v.is_null()) {
                    None => "AI Keywords".to_string(),
                    Some(Value::String(s)) => files::valid_name(s).map_err(|why| bad(C, format!("`keywords.root`: {why}")))?,
                    Some(_) => return Err(bad(C, "`keywords.root` is a name").into()),
                };
                let Some(Value::Array(tiers)) = o.get("tiers") else {
                    return Err(bad(C, "`keywords.tiers` is a list of {minScore, keyword}").into());
                };
                if tiers.is_empty() {
                    return Err(bad(C, "`keywords.tiers` names no tier").into());
                }
                let mut parsed: Vec<(f64, String)> = Vec::new();
                for t in tiers {
                    let Value::Object(t) = t else { return Err(bad(C, "a tier is {minScore, keyword}").into()) };
                    if let Some(k) = t.keys().find(|k| !["minScore", "keyword"].contains(&k.as_str())) {
                        return Err(bad(C, format!("a tier: unknown key `{k}`")).into());
                    }
                    let ms = opt_unit(t, "minScore", C)?.ok_or_else(|| bad(C, "a tier needs `minScore`, a number above 0 and below 1"))?;
                    let kw = req_name(t, "keyword", C)?;
                    parsed.push((ms, kw));
                }
                parsed.sort_by(|a, b| b.0.total_cmp(&a.0));
                Some((root, parsed))
            }
            Some(_) => return Err(bad(C, "`keywords` is {root?, tiers}").into()),
        };
        if into.is_none() && keywords.is_none() {
            return Err(bad(C, "give `into` (a collection) or `keywords` (tiered keywords), or both").into());
        }
        self.drain_detect();
        let id = self.detect_pick_held(job)?;
        let detector = self.ml.detect.apply_slot.as_ref().map(|h| h.detector.clone()).unwrap_or_default();
        let (all, changed) = self.detect_ranked_ids(min_score);
        let matched = all.len();
        if matched == 0 {
            return Err(refuse(DetectorFault::NothingToCommit, "no photo is left to save after the strength cutoff and the photos deleted since"));
        }
        let mut chosen = all;
        if let Some(t) = top {
            chosen.truncate(t);
        }
        let returned = chosen.len();
        // keywords: each photo gets only the highest tier it reaches
        let mut tagged: Vec<(PhotoId, String)> = Vec::new();
        if let Some((root, tiers)) = &keywords {
            for (pid, score) in &chosen {
                if let Some((_, kw)) = tiers.iter().find(|(ms, _)| *score >= *ms) {
                    tagged.push((*pid, format!("{root}|{detector}|{kw}")));
                }
            }
            if tagged.len() > self.ml.detect.limits.max_keyword_photos {
                return Err(refuse_with(
                    DetectorFault::ScopeTooLarge,
                    format!(
                        "{} photos would get keywords, at most {} are written at once: raise `minScore` or give `top`",
                        tagged.len(),
                        self.ml.detect.limits.max_keyword_photos
                    ),
                    json!({"photos": tagged.len(), "max": self.ml.detect.limits.max_keyword_photos}),
                ));
            }
        }
        let mut ops: Vec<Op> = Vec::new();
        let (mut album_out, mut added, mut skipped) = (Value::Null, 0usize, 0usize);
        if let Some((name, unique)) = &into {
            let base = name.clone().unwrap_or_else(|| {
                let now = self.detect_now();
                let stamp: String = now.chars().take(16).map(|c| if c == 'T' { ' ' } else { c }).collect();
                format!("{detector} {stamp}")
            });
            let taken = |n: &str| self.catalog.albums().any(|a| a.parent.is_none() && a.name.to_lowercase() == n.to_lowercase());
            let final_name = if !taken(&base) {
                base
            } else if *unique {
                (2..10_000)
                    .map(|n| format!("{base} {n}"))
                    .find(|n| !taken(n))
                    .ok_or_else(|| refuse(DetectorFault::AlbumNameTaken, "no free collection name"))?
            } else {
                return Err(refuse(
                    DetectorFault::AlbumNameTaken,
                    format!("a collection named `{base}` exists; give `uniqueName: true` or another name"),
                ));
            };
            let (photos, skip) = crate::cmd::library::album_targets(self, chosen.iter().map(|(i, _)| *i).collect());
            added = photos.len();
            skipped = skip;
            let aid: AlbumId = self.catalog.alloc_album_id();
            album_out = json!({"id": aid.0, "name": final_name});
            ops.push(Op::AddAlbum {
                album: Album {
                    id: aid,
                    name: final_name,
                    parent: None,
                    folder: false,
                    cover: photos.first().copied(),
                    photo_order: photos.clone(),
                    photos,
                    smart: None,
                    quick: false,
                    order: None,
                    creation: None,
                },
            });
        }
        let mut keywords_written = 0usize;
        for (pid, kw) in &tagged {
            let Some(ph) = self.catalog.photo(*pid) else { continue };
            let mut meta = ph.meta.clone();
            crate::cmd::library::edit_meta(&mut meta, &json!({"addKeywords": [kw]}), (None, None));
            if meta != ph.meta {
                ops.push(Op::SetMeta { id: *pid, meta: Box::new(meta) });
                keywords_written += 1;
            }
        }
        if ops.is_empty() {
            // keywords only, and no photo reaches a tier or every one that does has its keyword already
            return Err(refuse(
                DetectorFault::NothingToCommit,
                "no photo reaches a keyword tier, or each one that does already has its keyword: the catalog was not changed",
            ));
        }
        let op = if ops.len() == 1 { ops.remove(0) } else { Op::Batch { ops } };
        #[cfg(test)]
        if std::mem::take(&mut self.ml.detect.seams.fail_commit) {
            return Err(refuse(DetectorFault::CommitFailed, "the catalog refused the change: an injected failure"));
        }
        if let Err(e) = self.commit("Save as Collection", op) {
            return Err(refuse(DetectorFault::CommitFailed, format!("the catalog refused the change: {e}")));
        }
        Ok(json!({
            "job": id,
            "detector": detector,
            "album": album_out,
            "added": added,
            "skipped": skipped,
            "matched": matched,
            "returned": returned,
            "truncated": top.is_some() && matched > returned,
            "changedDuringCommit": changed,
            "keywordsWritten": keywords_written,
            "keywordsExportByDefault": true,
            "scoresUncalibrated": true,
            "orderShownWhenSort": "Custom Order",
        }))
    }
}
