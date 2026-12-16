//! The detector jobs: scope and source resolution, `fit`, `refit`, `apply`, `status` and `discard` (spec 4.4, 4.5, 4.8,
//! 5.1; the files and the pure math are in `files` and `lcc_ml::detector`).

use super::*;
use lcc_catalog::AlbumId;
use lcc_ml::detector::{FitInput, Head, Plan, Refusal};

// ---------------------------------------------------------------------------------------------------------------
// Scopes

pub(crate) enum AlbumRef {
    Id(u64),
    Name(String),
}

/// Where a command looks: listed ids, a collection, or a library folder; ids together with the other two intersect.
pub(crate) struct Scope {
    pub ids: Option<Vec<u64>>,
    pub album: Option<AlbumRef>,
    pub path: Option<String>,
    pub recursive: bool,
}

fn parse_ids(v: &Value, cmd: &str) -> Result<Vec<u64>, Out> {
    let Some(a) = v.as_array() else { return Err(bad(cmd, "`ids` is a list of photo ids").into()) };
    a.iter().map(|x| x.as_u64().ok_or_else(|| bad(cmd, "`ids` holds whole photo ids only").into())).collect()
}

/// A scope from the keys `ids`, `album`, `path`, `recursive` of `m` (already checked against the command's key list).
pub(crate) fn parse_scope(m: &Map<String, Value>, cmd: &str) -> Result<Scope, Out> {
    let ids = match m.get("ids") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_ids(v, cmd)?),
    };
    let album = match m.get("album") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(AlbumRef::Name(s.clone())),
        Some(v) => Some(AlbumRef::Id(v.as_u64().ok_or_else(|| bad(cmd, "`album` is a name or an id"))?)),
    };
    let path = match m.get("path") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(_) => return Err(bad(cmd, "`path` is a library folder").into()),
    };
    let recursive = match m.get("recursive") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(bad(cmd, "`recursive` is true or false").into()),
    };
    if album.is_some() && path.is_some() {
        return Err(bad(cmd, "give `album` or `path`, not both").into());
    }
    if ids.is_none() && album.is_none() && path.is_none() {
        return Err(bad(cmd, "no scope: give `ids`, `album` or `path` (a selection is never implicit)").into());
    }
    if ids.as_ref().is_some_and(Vec::is_empty) && album.is_none() && path.is_none() {
        return Err(bad(cmd, "`ids` is empty").into());
    }
    Ok(Scope { ids, album, path, recursive })
}

fn scope_json(s: &Scope) -> Value {
    let mut o = Map::new();
    if let Some(i) = &s.ids {
        o.insert("ids".into(), json!(i));
    }
    match &s.album {
        Some(AlbumRef::Id(n)) => {
            o.insert("album".into(), json!(n));
        }
        Some(AlbumRef::Name(n)) => {
            o.insert("album".into(), json!(n));
        }
        None => {}
    }
    if let Some(p) = &s.path {
        o.insert("path".into(), json!(p));
        o.insert("recursive".into(), json!(s.recursive));
    }
    Value::Object(o)
}

/// How a photo counts as stated time and folder in a group: its capture time when it is a full stated date.
pub(crate) fn stated_secs(p: &lcc_catalog::Photo) -> Option<i64> {
    let iso = p.captured_stated()?;
    lcc_meta::DateTime::parse_iso(iso).filter(lcc_meta::DateTime::is_full).map(|d| d.unix_seconds())
}

fn folder_key_of(p: &lcc_catalog::Photo) -> u64 {
    lcc_catalog::local::folder_of(p).map_or(0, |f| det::fnv1a64(f.as_bytes()))
}

impl Session {
    fn detect_album(&self, r: &AlbumRef, cmd: &str) -> Result<AlbumId, Out> {
        match r {
            AlbumRef::Id(n) => match self.catalog.album(AlbumId(*n)) {
                Some(a) if !a.folder => Ok(a.id),
                Some(_) => Err(bad(cmd, format!("collection {n} is a collection set, which holds collections, not photos")).into()),
                None => Err(bad(cmd, format!("no collection {n}")).into()),
            },
            AlbumRef::Name(name) => {
                let hits: Vec<AlbumId> = self.catalog.albums().filter(|a| !a.folder && a.name == *name).map(|a| a.id).collect();
                match hits.as_slice() {
                    [one] => Ok(*one),
                    [] => Err(bad(cmd, format!("no collection named `{name}`")).into()),
                    _ => Err(bad(cmd, format!("{} collections are named `{name}`: ambiguous, use the id", hits.len())).into()),
                }
            }
        }
    }

    /// The photos of the album or folder of `scope` (`None` when it names ids only).
    pub(crate) fn detect_scope_base(&self, scope: &Scope, cmd: &str) -> Result<Option<Vec<PhotoId>>, Out> {
        if let Some(a) = &scope.album {
            let id = self.detect_album(a, cmd)?;
            return Ok(Some(self.catalog.album_photos(id)));
        }
        if let Some(path) = &scope.path {
            let f = lcc_catalog::Filter {
                library_folder: Some(lcc_catalog::query::folder_key(path)),
                library_folder_only: !scope.recursive,
                ..lcc_catalog::Filter::default()
            };
            return Ok(Some(self.catalog.query(&f, &lcc_catalog::Sort::default())));
        }
        Ok(None)
    }

    /// Every library photo of the scope for use as a candidate pool (ids, album members or folder members; all library
    /// photos for no scope), in id order, library photos only.
    fn detect_pool(&self, scope: Option<&Scope>, cmd: &str) -> Result<Vec<u64>, Out> {
        let mut out: Vec<u64> = match scope {
            None => self.catalog.photos().filter(|p| p.in_library()).map(|p| p.id.0).collect(),
            Some(sc) => {
                let base = self.detect_scope_base(sc, cmd)?;
                let base_set: Option<HashSet<u64>> = base.as_ref().map(|b| b.iter().map(|i| i.0).collect());
                let mut v: Vec<u64> = match (&sc.ids, &base) {
                    (Some(ids), Some(_)) => ids.iter().copied().filter(|i| base_set.as_ref().is_some_and(|s| s.contains(i))).collect(),
                    (Some(ids), None) => ids.clone(),
                    (None, Some(b)) => b.iter().map(|i| i.0).collect(),
                    (None, None) => Vec::new(),
                };
                v.retain(|i| self.catalog.photo(PhotoId(*i)).is_some_and(|p| p.in_library()));
                v
            }
        };
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    /// The ids one class's sources name, in source order (`ids`, `album`, `keyword`, `flag`, `rating`, `random`), and the
    /// sources as run (`random` frozen to the ids drawn).
    fn detect_named(
        &self,
        src: &Value,
        class: &str,
        allow_random: bool,
        exclude: &HashSet<u64>,
        seed: u64,
        store: &lcc_ml::Store,
        cmd: &str,
    ) -> Result<Named, Out> {
        let m = match src {
            Value::Object(m) => m,
            _ => return Err(bad(cmd, format!("`{class}` is an object of sources (ids, album, keyword, flag, rating, within, random)")).into()),
        };
        const KEYS: [&str; 7] = ["ids", "album", "keyword", "flag", "rating", "within", "random"];
        if let Some(k) = m.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(bad(cmd, format!("`{class}`: unknown source `{k}` (known: {})", KEYS.join(", "))).into());
        }
        if !allow_random && m.contains_key("random") {
            return Err(bad(cmd, format!("`{class}`: `random` is only for negatives")).into());
        }
        let has = |k: &str| m.get(k).is_some_and(|v| !v.is_null());
        if !["ids", "album", "keyword", "flag", "rating", "random"].iter().any(|k| has(k)) {
            return Err(bad(
                cmd,
                format!(
                    "`{class}` names no photos: give at least one of ids, album, keyword, flag, rating{}",
                    if allow_random { ", random" } else { "" }
                ),
            )
            .into());
        }
        let within: Option<Scope> = match m.get("within") {
            None | Some(Value::Null) => None,
            Some(Value::Object(w)) => {
                if let Some(k) = w.keys().find(|k| !["ids", "album", "path", "recursive"].contains(&k.as_str())) {
                    return Err(bad(cmd, format!("`{class}.within`: unknown key `{k}`")).into());
                }
                Some(parse_scope(w, cmd)?)
            }
            Some(_) => return Err(bad(cmd, format!("`{class}.within` is a scope (ids, album or path)")).into()),
        };
        if within.is_some() && !(has("keyword") || has("flag") || has("rating")) {
            return Err(bad(cmd, format!("`{class}.within` limits keyword, flag and rating; none is given")).into());
        }
        let mut named: Vec<u64> = Vec::new();
        let mut frozen = m.clone();
        let mut shortfall = None;
        if let Some(v) = m.get("ids").filter(|v| !v.is_null()) {
            named.extend(parse_ids(v, cmd)?);
        }
        if let Some(v) = m.get("album").filter(|v| !v.is_null()) {
            let r = match v {
                Value::String(s) => AlbumRef::Name(s.clone()),
                other => AlbumRef::Id(other.as_u64().ok_or_else(|| bad(cmd, format!("`{class}.album` is a name or an id")))?),
            };
            let id = self.detect_album(&r, cmd)?;
            named.extend(self.catalog.album_photos(id).into_iter().map(|i| i.0));
        }
        if has("keyword") || has("flag") || has("rating") {
            let pool = self.detect_pool(within.as_ref(), cmd)?;
            let keyword = match m.get("keyword").filter(|v| !v.is_null()) {
                Some(Value::String(k)) if !k.trim().is_empty() => Some(k.trim().to_string()),
                Some(_) => return Err(bad(cmd, format!("`{class}.keyword` is a keyword")).into()),
                None => None,
            };
            let flag = match m.get("flag").filter(|v| !v.is_null()) {
                Some(Value::String(s)) if s == "pick" => Some(Flag::Pick),
                Some(Value::String(s)) if s == "reject" => Some(Flag::Reject),
                Some(_) => return Err(bad(cmd, format!("`{class}.flag` is \"pick\" or \"reject\"")).into()),
                None => None,
            };
            let rating = match m.get("rating").filter(|v| !v.is_null()) {
                Some(Value::Object(r)) => {
                    if let Some(k) = r.keys().find(|k| !["min", "max"].contains(&k.as_str())) {
                        return Err(bad(cmd, format!("`{class}.rating`: unknown key `{k}`")).into());
                    }
                    let get = |k: &str| -> Result<Option<u8>, Out> {
                        match r.get(k).filter(|v| !v.is_null()) {
                            None => Ok(None),
                            Some(v) => v
                                .as_u64()
                                .filter(|n| *n <= 5)
                                .map(|n| Some(n as u8))
                                .ok_or_else(|| bad(cmd, format!("`{class}.rating.{k}` is 0 to 5")).into()),
                        }
                    };
                    let (lo, hi) = (get("min")?, get("max")?);
                    if lo.is_none() && hi.is_none() {
                        return Err(bad(cmd, format!("`{class}.rating` needs `min` or `max`")).into());
                    }
                    Some((lo.unwrap_or(0), hi.unwrap_or(5)))
                }
                Some(_) => return Err(bad(cmd, format!("`{class}.rating` is {{min?, max?}}")).into()),
                None => None,
            };
            // each given source names its own photos; they are unioned (a photo named twice is a duplicate)
            let pick = |keep: &dyn Fn(&lcc_catalog::Photo) -> bool| -> Vec<u64> {
                pool.iter().copied().filter(|i| self.catalog.photo(PhotoId(*i)).is_some_and(|p| keep(p))).collect()
            };
            if let Some(k) = &keyword {
                named.extend(pick(&|p| p.meta.keywords.iter().any(|x| lcc_catalog::keywords::is_under(x, k))));
            }
            if let Some(f) = flag {
                named.extend(pick(&|p| p.flag == f));
            }
            if let Some((lo, hi)) = rating {
                named.extend(pick(&|p| p.rating >= lo && p.rating <= hi));
            }
        }
        if let Some(r) = m.get("random").filter(|v| !v.is_null()) {
            let Value::Object(r) = r else { return Err(bad(cmd, format!("`{class}.random` is {{count, from}}")).into()) };
            if let Some(k) = r.keys().find(|k| !["count", "from"].contains(&k.as_str())) {
                return Err(bad(cmd, format!("`{class}.random`: unknown key `{k}`")).into());
            }
            let count = r
                .get("count")
                .and_then(Value::as_u64)
                .filter(|c| *c >= 1)
                .ok_or_else(|| bad(cmd, format!("`{class}.random.count` is a whole number, 1 or more")))? as usize;
            let from = match r.get("from") {
                Some(Value::Object(f)) => {
                    if let Some(k) = f.keys().find(|k| !["ids", "album", "path", "recursive"].contains(&k.as_str())) {
                        return Err(bad(cmd, format!("`{class}.random.from`: unknown key `{k}`")).into());
                    }
                    parse_scope(f, cmd)?
                }
                _ => return Err(bad(cmd, format!("`{class}.random.from` is a scope (ids, album or path)")).into()),
            };
            let pool = self.detect_pool(Some(&from), cmd)?;
            let eligible: Vec<u64> = pool
                .into_iter()
                .filter(|i| !exclude.contains(i))
                .filter(|i| self.catalog.photo(PhotoId(*i)).is_some_and(|p| store.get(*i, super::super::photo_fingerprint(p)).is_some()))
                .collect();
            let drawn: Vec<u64> = det::sample_indices(eligible.len(), count, seed).into_iter().filter_map(|i| eligible.get(i).copied()).collect();
            if drawn.len() < count {
                shortfall = Some(count - drawn.len());
            }
            let mut sorted = drawn.clone();
            sorted.sort_unstable();
            frozen.insert("random".into(), json!({"count": count, "from": scope_json(&from), "drawn": sorted}));
            named.extend(drawn);
        }
        Ok(Named { ids: named, frozen: Value::Object(frozen), shortfall })
    }
}

pub(crate) struct Named {
    pub ids: Vec<u64>,
    pub frozen: Value,
    pub shortfall: Option<usize>,
}

/// One class ready to train: its labels (all library photos named, with their current fingerprints, in id order), which
/// of them are indexed, and the accounting.
struct ClassSet {
    labels: Vec<(u64, u64)>,
    train: Vec<(u64, u64)>,
    tally: ClassTally,
}

impl Session {
    /// Classifies the ids a class names (4.5): the accounting, the labels to keep, the photos to train on.
    ///
    /// `stored` is a refit's saved labels (id to the fingerprint the label was made on). A saved label is never dropped
    /// for being unusable now (deleted, browsed only, unknown, changed content): it is kept with its saved fingerprint
    /// and only left out of training, so a restored or reverted photo counts again at the next refit. A changed one is
    /// not re-stamped, so other content cannot take over a label by itself; `relabelled` holds the ids the caller named
    /// again in `add`, which are labels made now.
    fn detect_class(&self, named: &[u64], store: &lcc_ml::Store, stored: Option<&HashMap<u64, u64>>, relabelled: &HashSet<u64>) -> ClassSet {
        let mut seen: HashSet<u64> = HashSet::new();
        let mut set = ClassSet { labels: Vec::new(), train: Vec::new(), tally: ClassTally { requested: named.len(), ..ClassTally::default() } };
        for &raw in named {
            if !seen.insert(raw) {
                set.tally.duplicates += 1;
                continue;
            }
            let held = stored.and_then(|s| s.get(&raw)).copied();
            let photo = self.catalog.photo(PhotoId(raw));
            let unusable = match photo {
                None => Some(&mut set.tally.unknown_ids),
                Some(p) if p.local => Some(&mut set.tally.skipped_local),
                Some(p) if p.deleted => Some(&mut set.tally.skipped_deleted),
                Some(_) => None,
            };
            if let Some(count) = unusable {
                *count += 1;
                set.labels.extend(held.map(|fp| (raw, fp)));
                continue;
            }
            let Some(p) = photo else { continue };
            let fp = super::super::photo_fingerprint(p);
            if let Some(old) = held
                && old != fp
                && !relabelled.contains(&raw)
            {
                set.tally.changed_fingerprint += 1;
                set.labels.push((raw, old));
                continue;
            }
            set.labels.push((raw, fp));
            if store.get(raw, fp).is_some() {
                set.train.push((raw, fp));
                set.tally.featurised += 1;
            } else {
                set.tally.not_indexed += 1;
            }
        }
        set.labels.sort_unstable();
        set.train.sort_unstable();
        set
    }
}

// ---------------------------------------------------------------------------------------------------------------
// fit and refit

/// What `fit` and `refit` agree on once their inputs are resolved.
struct FitRequest {
    cmd: &'static str,
    kind: Kind,
    name: String,
    positives: ClassSet,
    negatives: ClassSet,
    sources: Value,
    shortfall: Option<usize>,
    seed: u64,
    prevalence: Option<f64>,
    restricted: bool,
    overwrite: bool,
    wait: bool,
    started: web_time::Instant,
}

fn refusal_to_out(r: Refusal, pos: &ClassTally, neg: &ClassTally) -> Out {
    let counts = json!({"positives": pos.json(), "negatives": neg.json()});
    match r {
        Refusal::BadShape(m) => {
            refuse(DetectorFault::BadIndex, format!("the stored vectors do not fit together: {m}; clear the index and index again"))
        }
        Refusal::NonFinite { frames } => {
            refuse(DetectorFault::BadIndex, format!("{frames} stored vectors are not finite numbers; clear the index and index again"))
        }
        Refusal::TooLarge { frames, values } => refuse_with(
            DetectorFault::ScopeTooLarge,
            format!("{frames} labelled photos ({values} numbers) are over the cap of one fit; use fewer labels"),
            counts,
        ),
        Refusal::TooFewExamples { positives, negatives } => refuse_with(
            DetectorFault::TooFewExamples,
            format!(
                "{positives} positive and {negatives} negative photos are indexed; each class needs at least {} (index more of the labelled photos with `ml.index`)",
                det::MIN_FRAMES_PER_CLASS
            ),
            counts,
        ),
        Refusal::TooFewGroups { positive_groups, negative_groups } => refuse_with(
            DetectorFault::TooFewGroups,
            format!(
                "the examples fall in {positive_groups} bursts of positives and {negative_groups} of negatives; each class needs at least {}: add examples from other bursts",
                det::MIN_GROUPS_PER_CLASS
            ),
            counts,
        ),
        Refusal::DominantGroup { largest, positives } => refuse_with(
            DetectorFault::TooFewGroups,
            format!("one burst holds {largest} of the {positives} positives ({}%); add examples from other bursts", largest * 100 / positives.max(1)),
            counts,
        ),
        Refusal::FoldsInfeasible => refuse_with(DetectorFault::FoldsInfeasible, "the folds could not be assigned (an internal invariant)", counts),
    }
}

/// Everything the fit job needs, moved into the closure.
struct FitJob {
    frames: Vec<Frame>,
    features: Vec<f32>,
    dim: usize,
    plan: Plan,
    seed: u64,
    prevalence: Option<f64>,
    name: String,
    fit_id: String,
    restricted: bool,
    created: String,
    tag: String,
    detector_path: PathBuf,
    detector_exists: bool,
    labels: Option<(PathBuf, Vec<u8>)>,
    class_counts: ClassCounts,
    counts: Value,
    prevalence_given: bool,
    fail_write: Option<files::WriteStep>,
    #[cfg(test)]
    panic: bool,
    #[cfg(test)]
    ponr_gate: Option<(Arc<AtomicBool>, Arc<AtomicBool>)>,
    #[cfg(test)]
    mid_gate: Option<(Arc<AtomicBool>, Arc<AtomicBool>)>,
}

fn fit_report(job: &FitJob, out: &det::Output, labels_saved: bool) -> (Value, Vec<DetectorWarning>) {
    let mut warnings = Vec::new();
    if job.plan.lambda_dominated {
        warnings.push(DetectorWarning::LambdaDominated);
    }
    if job.plan.few_shoot_days() {
        warnings.push(DetectorWarning::FewShootDays);
    }
    let mut v = out.report.to_json();
    if let Some(o) = v.as_object_mut() {
        o.insert("name".into(), json!(job.name));
        o.insert("fitId".into(), json!(job.fit_id));
        o.insert("restricted".into(), json!(job.restricted));
        o.insert(
            "shootDays".into(),
            json!({"positive": job.plan.positive_days, "negative": job.plan.negative_days, "undatedPositive": job.plan.undated_positives, "undatedNegative": job.plan.undated_negatives}),
        );
        o.insert("grouping".into(), json!("burst"));
        o.insert("undatedGroupFrames".into(), json!(job.plan.grouping.undated_frames));
        o.insert("trainingRatio".into(), json!(job.plan.positives as f64 / (job.plan.positives + job.plan.negatives).max(1) as f64));
        o.insert("dominantGroupShare".into(), json!(job.plan.dominant_group_share));
        o.insert("maxTrainingSideShare".into(), json!(job.plan.max_training_side_share));
        o.insert("maxInnerSideShare".into(), json!(job.plan.max_inner_side_share));
        o.insert("dominantNegativeGroupShare".into(), json!(job.plan.dominant_negative_group_share));
        o.insert("positiveGroups".into(), json!(job.plan.positive_groups));
        o.insert("negativeGroups".into(), json!(job.plan.negative_groups));
        o.insert("warnings".into(), json!(warnings.iter().map(|w| w.as_str()).collect::<Vec<_>>()));
        o.insert("labelsSaved".into(), json!(labels_saved));
        o.insert("counts".into(), job.counts.clone());
        o.insert("weightedMeanAp".into(), out.report.mean_ap_weighted.map_or(Value::Null, |x| json!(x)));
        if job.prevalence_given {
            o.insert(
                "atPrevalenceNote".into(),
                json!("flagged fraction and precision at the given prevalence assume the labelled negatives resemble the photos the detector will be applied to; random negatives that contain unlabelled positives, or rejects mixed in, break that"),
            );
        }
        o.insert("scoresUncalibrated".into(), json!(true));
    }
    (v, warnings)
}

impl Session {
    /// Starts the fit job for a resolved request (the synchronous checks are done): plan, snapshot, submit.
    fn detect_start_fit(&mut self, req: FitRequest) -> Result<Value, Out> {
        let cmd = req.cmd;
        let FitRequest {
            name, mut positives, mut negatives, sources, shortfall, seed, prevalence, restricted, overwrite, wait, started, kind, ..
        } = req;
        let cap = self.ml.detect.limits.fit.max_frames;
        let named = positives.tally.requested.saturating_add(negatives.tally.requested);
        if named > cap {
            return Err(refuse_with(
                DetectorFault::ScopeTooLarge,
                if kind == Kind::Refit {
                    format!(
                        "the saved labels and additions name {named} photos, at most {cap} are used in one fit (a refit counts every saved label, used or not): remove some, or start a new set with `fit` and `overwrite: true`"
                    )
                } else {
                    format!("the sources name {named} photos, at most {cap} are used in one fit: name fewer")
                },
                json!({"named": named, "max": cap}),
            ));
        }
        let active = self.detect_active(cmd)?;
        let dim = active.manifest.embed_dim as usize;
        let models = self.detect_models_dir()?;
        let Some(store) = self.ml.store.as_ref() else { return Err(refuse(DetectorFault::BadIndex, "the embedding store is not loaded")) };
        // frames in photo-id order within the class, positives first: the same labels always give the same rows
        let mut frames = Vec::with_capacity(positives.train.len() + negatives.train.len());
        let mut features: Vec<f32> = Vec::with_capacity((positives.train.len() + negatives.train.len()).saturating_mul(dim));
        // (a stored row of another size than the model's is left out and counted `notIndexed`, as a missing one is)
        let mut unusable = [0usize; 2];
        for (slot, (positive, set)) in [(true, &positives), (false, &negatives)].into_iter().enumerate() {
            for &(id, fp) in &set.train {
                let (Some(p), Some(row)) = (self.catalog.photo(PhotoId(id)), store.get(id, fp)) else {
                    unusable[slot] += 1;
                    continue;
                };
                if row.len() != dim {
                    unusable[slot] += 1;
                    continue;
                }
                frames.push(Frame { id, time: stated_secs(p), folder: folder_key_of(p), positive });
                features.extend_from_slice(row);
            }
        }
        for (set, n) in [(&mut positives, unusable[0]), (&mut negatives, unusable[1])] {
            set.tally.featurised = set.tally.featurised.saturating_sub(n);
            set.tally.not_indexed = set.tally.not_indexed.saturating_add(n);
        }
        let input = FitInput { frames: &frames, features: &features, dim, seed, prevalence };
        let plan = det::plan(&input, &self.ml.detect.limits.fit).map_err(|r| refusal_to_out(r, &positives.tally, &negatives.tally))?;
        let fit_id = self.detect_fit_id(&name);
        let created = self.detect_now();
        let lib = self.detect_library_dir();
        let detector_path = files::detector_path(&models, &name);
        let labels = match lib {
            Some(dir) => {
                let lf = LabelFile {
                    version: files::FILE_VERSION,
                    fit_id: fit_id.clone(),
                    restricted,
                    seed,
                    positives: positives.labels.clone(),
                    negatives: negatives.labels.clone(),
                    sources,
                    random_shortfall: shortfall,
                };
                let bytes = files::label_bytes(&lf).map_err(|why| refuse(DetectorFault::WriteFailed, why))?;
                Some((files::labels_path(&dir, &name), bytes))
            }
            None => None,
        };
        let counts = json!({"positives": positives.tally.json(), "negatives": negatives.tally.json(), "randomShortfall": shortfall});
        let total = plan.total_fits() as u64;
        let fit = FitJob {
            frames,
            features,
            dim,
            plan,
            seed,
            prevalence,
            name: name.clone(),
            fit_id,
            restricted,
            created,
            tag: active.tag.clone(),
            detector_path,
            detector_exists: overwrite,
            labels,
            class_counts: ClassCounts {
                positives: positives.tally.featurised,
                negatives: negatives.tally.featurised,
                positive_groups: 0,
                negative_groups: 0,
            },
            counts: counts.clone(),
            prevalence_given: prevalence.is_some(),
            fail_write: self.ml.detect.fail_write_seam(),
            #[cfg(test)]
            panic: std::mem::take(&mut self.ml.detect.seams.panic_in_job),
            #[cfg(test)]
            ponr_gate: self.ml.detect.seams.ponr_gate.take(),
            #[cfg(test)]
            mid_gate: self.ml.detect.seams.mid_fit_gate.take(),
        };
        let (mut rec, guard, row_cancel, progress, started_flag) = self.detect_new_record(kind, &name, &active.tag, total);
        rec.counts = counts;
        let key = rec.key.clone();
        let handle = guard.handle();
        let pipeline = PIPELINE_VERSION.to_string();
        let job = Job::new(key, move |ctx: &Ctx| -> Result<DetectOutput, JobError> {
            started_flag.store(true, Ordering::Relaxed);
            let cancelled = || ctx.cancelled() || row_cancel.load(Ordering::Relaxed);
            #[cfg(test)]
            if fit.panic {
                std::panic::panic_any("a test panic in the detector job");
            }
            if cancelled() {
                return Err(JobError::Cancelled);
            }
            let input = FitInput { frames: &fit.frames, features: &fit.features, dim: fit.dim, seed: fit.seed, prevalence: fit.prevalence };
            let progress_cb = |done: usize, total: usize| {
                progress.done.store(done as u64, Ordering::Relaxed);
                progress.total.store(total as u64, Ordering::Relaxed);
                handle.progress(done as u64, total as u64);
                // (a test holds the fit here, part-way through, so a cancel certainly arrives while it runs)
                #[cfg(test)]
                if let Some((reached, release)) = &fit.mid_gate
                    && !reached.swap(true, Ordering::SeqCst)
                {
                    while !release.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
            };
            let out = match det::run(&input, &fit.plan, &cancelled, &progress_cb) {
                Ok(o) => o,
                Err(det::RunError::Cancelled) => return Err(JobError::Cancelled),
            };
            let file = DetectorFile {
                version: files::FILE_VERSION,
                name: fit.name.clone(),
                fit_id: fit.fit_id.clone(),
                created: fit.created.clone(),
                restricted: fit.restricted,
                feature_sets: vec![FeatureSet { name: FEATURE_SET.into(), tag: fit.tag.clone(), dim: fit.dim as u32 }],
                pipeline_version: pipeline.clone(),
                head: out.head.clone(),
                training_ratio: fit.plan.positives as f64 / (fit.plan.positives + fit.plan.negatives).max(1) as f64,
                class_counts: ClassCounts {
                    positive_groups: fit.plan.positive_groups,
                    negative_groups: fit.plan.negative_groups,
                    ..fit.class_counts.clone()
                },
                seed: fit.seed,
                report: Value::Object(Map::new()),
            };
            let labels_saved = fit.labels.is_some();
            let (report, warnings) = fit_report(&fit, &out, labels_saved);
            let file = DetectorFile { report: report.clone(), ..file };
            let bytes = match files::detector_bytes(&file) {
                Ok(b) => b,
                Err(why) => return Ok(DetectOutput::Fault { fault: DetectorFault::WriteFailed, message: why, details: None }),
            };
            // the point of no return: a cancel before this leaves nothing, after it the writes finish
            guard.set_cancellable(false);
            if cancelled() {
                return Err(JobError::Cancelled);
            }
            #[cfg(test)]
            if let Some((reached, release)) = &fit.ponr_gate {
                reached.store(true, Ordering::SeqCst);
                while !release.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            let pair = files::Pair {
                detector: &fit.detector_path,
                detector_bytes: &bytes,
                labels: fit.labels.as_ref().map(|(p, b)| (p.as_path(), b.as_slice())),
                overwrite: fit.detector_exists,
            };
            if let Err(f) = files::write_pair(&pair, fit.fail_write) {
                let details = (!f.surviving.is_empty())
                    .then(|| json!({"survivingFiles": f.surviving.iter().map(|p| p.display().to_string()).collect::<Vec<_>>()}));
                return Ok(DetectOutput::Fault { fault: DetectorFault::WriteFailed, message: f.message, details });
            }
            Ok(DetectOutput::Fit(Box::new(FitDone { report, warnings })))
        })
        .priority(Priority::Interactive);
        let id = self.detect_submit(rec, job)?;
        let _ = restricted;
        Ok(self.detect_after_submit(id, wait, started))
    }

    /// `detector.fit`.
    pub(crate) fn detector_fit(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_fit_inner(p))
    }

    fn detector_fit_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.fit";
        let started = web_time::Instant::now();
        let m = params(p, C, &["name", "positives", "negatives", "overwrite", "seed", "prevalence", "restricted", "wait"])?;
        let name = req_name(m, "name", C)?;
        let (Some(pos_src), Some(neg_src)) = (m.get("positives").filter(|v| !v.is_null()), m.get("negatives").filter(|v| !v.is_null())) else {
            return Err(bad(C, "give `positives` and `negatives`: each an object of sources").into());
        };
        let overwrite = opt_bool(m, "overwrite", C)?.unwrap_or(false);
        let seed = opt_u64(m, "seed", C)?.unwrap_or(1);
        let prevalence = opt_unit(m, "prevalence", C)?;
        let restricted_arg = opt_bool(m, "restricted", C)?;
        let wait = opt_bool(m, "wait", C)?.unwrap_or(false);
        self.drain_detect();
        let models = self.detect_models_dir()?;
        let _ = self.detect_active(C)?;
        if self.ml.detect.busy() || self.ml.orient.busy() {
            return Err(refuse(DetectorFault::JobRunning, "another detector job (or an orientation fit) is running; wait for it or cancel it"));
        }
        let path = files::detector_path(&models, &name);
        let exists = std::fs::symlink_metadata(&path).is_ok();
        if exists && !overwrite {
            return Err(refuse(
                DetectorFault::NameTaken,
                format!("a detector named `{name}` exists; give `overwrite: true` to replace it (its labels are kept as a backup)"),
            ));
        }
        // the old file is read even when `restricted` is given, so an unreadable one is refused now and not
        // after the whole fit (the write would refuse it then)
        let old_restricted = if exists {
            match files::read_detector(&path) {
                Ok(old) => old.restricted,
                Err(files::FileError::Bad(why)) => {
                    return Err(refuse(
                        DetectorFault::BadFile,
                        format!("the existing detector cannot be read ({why}); remove it first, then fit again"),
                    ));
                }
                Err(files::FileError::Missing) => false,
            }
        } else {
            false
        };
        let restricted = restricted_arg.unwrap_or(old_restricted);
        let Some(store) = self.ml.store.as_ref() else { return Err(refuse(DetectorFault::BadIndex, "the embedding store is not loaded")) };
        // positives first (the random negatives are drawn away from them)
        let pos_named = self.detect_named(pos_src, "positives", false, &HashSet::new(), seed, store, C)?;
        let pos_ids: HashSet<u64> = pos_named.ids.iter().copied().collect();
        let neg_named = self.detect_named(neg_src, "negatives", true, &pos_ids, seed, store, C)?;
        let overlap = neg_named.ids.iter().copied().collect::<HashSet<u64>>().intersection(&pos_ids).count();
        if overlap > 0 {
            return Err(refuse(DetectorFault::OverlappingClasses, format!("{overlap} photos are in both classes")));
        }
        let positives = self.detect_class(&pos_named.ids, store, None, &HashSet::new());
        let negatives = self.detect_class(&neg_named.ids, store, None, &HashSet::new());
        let sources = json!({"positives": pos_named.frozen, "negatives": neg_named.frozen});
        self.detect_start_fit(FitRequest {
            cmd: C,
            kind: Kind::Fit,
            name,
            positives,
            negatives,
            sources,
            shortfall: neg_named.shortfall,
            seed,
            prevalence,
            restricted,
            overwrite: exists,
            wait,
            started,
        })
    }

    /// `detector.refit`.
    pub(crate) fn detector_refit(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_refit_inner(p))
    }

    fn detector_refit_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.refit";
        let started = web_time::Instant::now();
        let m = params(p, C, &["name", "add", "remove", "seed", "prevalence", "adoptLabels", "acknowledgeRebuilt", "wait"])?;
        let name = req_name(m, "name", C)?;
        let edits = |k: &str| -> Result<(Option<Value>, Option<Value>), Out> {
            match m.get(k) {
                None | Some(Value::Null) => Ok((None, None)),
                Some(Value::Object(o)) => {
                    if let Some(bad_key) = o.keys().find(|x| !["positives", "negatives"].contains(&x.as_str())) {
                        return Err(bad(C, format!("`{k}`: unknown key `{bad_key}` (positives, negatives)")).into());
                    }
                    Ok((o.get("positives").filter(|v| !v.is_null()).cloned(), o.get("negatives").filter(|v| !v.is_null()).cloned()))
                }
                Some(_) => Err(bad(C, format!("`{k}` is {{positives?, negatives?}}")).into()),
            }
        };
        let (add_pos, add_neg) = edits("add")?;
        let (rem_pos, rem_neg) = edits("remove")?;
        let seed_arg = opt_u64(m, "seed", C)?;
        let prevalence = opt_unit(m, "prevalence", C)?;
        let adopt = opt_bool(m, "adoptLabels", C)?.unwrap_or(false);
        let acknowledge = opt_bool(m, "acknowledgeRebuilt", C)?.unwrap_or(false);
        let wait = opt_bool(m, "wait", C)?.unwrap_or(false);
        self.drain_detect();
        let models = self.detect_models_dir()?;
        let active = self.detect_active(C)?;
        if self.ml.detect.busy() || self.ml.orient.busy() {
            return Err(refuse(DetectorFault::JobRunning, "another detector job (or an orientation fit) is running; wait for it or cancel it"));
        }
        let path = files::detector_path(&models, &name);
        let old = match files::read_detector(&path) {
            Ok(d) => d,
            Err(files::FileError::Missing) => return Err(refuse(DetectorFault::NoSuchDetector, format!("no detector named `{name}`"))),
            Err(files::FileError::Bad(why)) => return Err(refuse(DetectorFault::BadFile, why)),
        };
        if old.pipeline_version != PIPELINE_VERSION && !acknowledge {
            return Err(refuse(
                DetectorFault::StaleDetector,
                format!(
                    "the detector was fitted with preview settings `{}`, now `{PIPELINE_VERSION}`; the stored vectors may predate the change: clear the index (`ml.clearIndex`), index again (`ml.index`), then refit with `acknowledgeRebuilt: true`",
                    old.pipeline_version
                ),
            ));
        }
        let Some(dir) = self.detect_library_dir() else {
            return Err(refuse(DetectorFault::NoLabelFile, "this library is not on disk, so it has no label file to refit from"));
        };
        let lpath = files::labels_path(&dir, &name);
        let labels = match files::read_labels(&lpath) {
            Ok(l) => l,
            Err(files::FileError::Missing) => {
                return Err(refuse(
                    DetectorFault::NoLabelFile,
                    format!("this library has no label file for `{name}`; refit needs the labels it was fitted from"),
                ));
            }
            Err(files::FileError::Bad(why)) => return Err(refuse(DetectorFault::BadFile, why)),
        };
        if labels.fit_id != old.fit_id && !adopt {
            return Err(refuse(
                DetectorFault::StaleLabelFile,
                "the label file belongs to an earlier fit of this name (another library, or a crash, replaced the detector); `adoptLabels: true` refits from these labels anyway",
            ));
        }
        let seed = seed_arg.unwrap_or(old.seed);
        let Some(store) = self.ml.store.as_ref() else { return Err(refuse(DetectorFault::BadIndex, "the embedding store is not loaded")) };
        let mut stored: HashMap<u64, u64> = HashMap::new();
        let mut pos_ids: Vec<u64> = labels
            .positives
            .iter()
            .map(|(i, f)| {
                stored.insert(*i, *f);
                *i
            })
            .collect();
        let mut neg_ids: Vec<u64> = labels
            .negatives
            .iter()
            .map(|(i, f)| {
                stored.insert(*i, *f);
                *i
            })
            .collect();
        let none = HashSet::new();
        let mut sources = labels.sources.clone();
        // removals first, then additions (an id both removed and added is added back)
        for (src, ids, class, allow_random) in
            [(&rem_pos, &mut pos_ids, "remove.positives", false), (&rem_neg, &mut neg_ids, "remove.negatives", false)]
        {
            if let Some(s) = src {
                let gone: HashSet<u64> = self.detect_named(s, class, allow_random, &none, seed, store, C)?.ids.into_iter().collect();
                ids.retain(|i| !gone.contains(i));
            }
        }
        let (mut add_pos_frozen, mut add_neg_frozen) = (None, None);
        // the ids `add` names are labels made now: their fingerprints are the photos' current ones
        let (mut relabel_pos, mut relabel_neg) = (HashSet::new(), HashSet::new());
        if let Some(s) = &add_pos {
            let n = self.detect_named(s, "add.positives", false, &none, seed, store, C)?;
            relabel_pos.extend(n.ids.iter().copied());
            pos_ids.extend(n.ids);
            add_pos_frozen = Some(n.frozen);
        }
        let pos_set: HashSet<u64> = pos_ids.iter().copied().collect();
        let mut shortfall = labels.random_shortfall;
        if let Some(s) = &add_neg {
            let n = self.detect_named(s, "add.negatives", true, &pos_set, seed, store, C)?;
            relabel_neg.extend(n.ids.iter().copied());
            neg_ids.extend(n.ids);
            if n.shortfall.is_some() {
                shortfall = n.shortfall;
            }
            add_neg_frozen = Some(n.frozen);
        }
        if let Some(o) = sources.as_object_mut()
            && (add_pos_frozen.is_some() || add_neg_frozen.is_some() || rem_pos.is_some() || rem_neg.is_some())
        {
            {
                o.insert(
                    "refit".into(),
                    json!({"addPositives": add_pos_frozen, "addNegatives": add_neg_frozen, "removePositives": rem_pos, "removeNegatives": rem_neg}),
                );
            }
        }
        let overlap = neg_ids.iter().copied().collect::<HashSet<u64>>().intersection(&pos_set).count();
        if overlap > 0 {
            return Err(refuse(DetectorFault::OverlappingClasses, format!("{overlap} photos are in both classes")));
        }
        let positives = self.detect_class(&pos_ids, store, Some(&stored), &relabel_pos);
        let negatives = self.detect_class(&neg_ids, store, Some(&stored), &relabel_neg);
        // a refit never lowers `restricted`
        let restricted = old.restricted || labels.restricted;
        let _ = active;
        self.detect_start_fit(FitRequest {
            cmd: C,
            kind: Kind::Refit,
            name,
            positives,
            negatives,
            sources,
            shortfall,
            seed,
            prevalence,
            restricted,
            overwrite: true,
            wait,
            started,
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------
// apply

struct ApplyJob {
    head: Head,
    ids: Vec<u64>,
    features: Vec<f32>,
    /// Per scoped photo: trained, near a trained photo (both `None` with no label file).
    flags: Option<Vec<(bool, bool)>>,
    exclude_trained: bool,
    #[cfg(test)]
    panic: bool,
}

/// The photos of `scope` that sit in a burst chain with a training photo: stated times only, the 4.4 chain rule.
fn near_trained(session: &Session, scope: &[u64], trained: &HashSet<u64>) -> HashSet<u64> {
    let mut frames: Vec<Frame> = Vec::new();
    let mut in_scope: HashSet<u64> = HashSet::new();
    for &id in scope {
        in_scope.insert(id);
        if let Some(p) = session.catalog.photo(PhotoId(id)) {
            frames.push(Frame { id, time: stated_secs(p), folder: folder_key_of(p), positive: trained.contains(&id) });
        }
    }
    for &id in trained {
        if !in_scope.contains(&id)
            && let Some(p) = session.catalog.photo(PhotoId(id))
        {
            frames.push(Frame { id, time: stated_secs(p), folder: folder_key_of(p), positive: true });
        }
    }
    // undated photos have no chain: they are never near
    frames.retain(|f| f.time.is_some());
    let g = det::group_frames(&frames);
    let mut near = HashSet::new();
    for (gi, members) in g.members.iter().enumerate() {
        if g.groups.get(gi).is_some_and(|x| x.pos > 0) {
            near.extend(members.iter().filter_map(|&i| frames.get(i)).filter(|f| in_scope.contains(&f.id)).map(|f| f.id));
        }
    }
    near
}

impl Session {
    /// `detector.apply`.
    pub(crate) fn detector_apply(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_apply_inner(p))
    }

    fn detector_apply_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.apply";
        let started = web_time::Instant::now();
        let m = params(p, C, &["name", "ids", "album", "path", "recursive", "excludeRejected", "excludeTrained", "wait"])?;
        let name = req_name(m, "name", C)?;
        let scope = parse_scope(m, C)?;
        let exclude_rejected = opt_bool(m, "excludeRejected", C)?.unwrap_or(false);
        let exclude_trained = opt_bool(m, "excludeTrained", C)?.unwrap_or(false);
        let wait = opt_bool(m, "wait", C)?.unwrap_or(false);
        self.drain_detect();
        let models = self.detect_models_dir()?;
        let active = self.detect_active(C)?;
        if self.ml.detect.busy() || self.ml.orient.busy() {
            return Err(refuse(DetectorFault::JobRunning, "another detector job (or an orientation fit) is running; wait for it or cancel it"));
        }
        let file = match files::read_detector(&files::detector_path(&models, &name)) {
            Ok(d) => d,
            Err(files::FileError::Missing) => return Err(refuse(DetectorFault::NoSuchDetector, format!("no detector named `{name}`"))),
            Err(files::FileError::Bad(why)) => return Err(refuse(DetectorFault::BadFile, why)),
        };
        let set_tag = file.feature_sets.first().map(|s| s.tag.clone()).unwrap_or_default();
        if set_tag != active.tag || file.pipeline_version != PIPELINE_VERSION {
            return Err(refuse_with(
                DetectorFault::StaleDetector,
                format!(
                    "the detector was fitted for {set_tag} with {}, the active model is {} with {PIPELINE_VERSION}; `detector.refit` rebuilds it",
                    file.pipeline_version, active.tag
                ),
                json!({"detector": {"tag": set_tag, "pipelineVersion": file.pipeline_version}, "active": {"tag": active.tag, "pipelineVersion": PIPELINE_VERSION}}),
            ));
        }
        let base = self.detect_scope_base(&scope, C)?;
        let named: Vec<u64> = match (&scope.ids, &base) {
            (Some(ids), _) => ids.clone(),
            (None, Some(b)) => b.iter().map(|i| i.0).collect(),
            (None, None) => Vec::new(),
        };
        if named.len() > self.ml.detect.limits.max_scope {
            return Err(refuse_with(
                DetectorFault::ScopeTooLarge,
                format!(
                    "{} photos are named, at most {} are scored at once: split the scope (a folder, a collection) and apply to each",
                    named.len(),
                    self.ml.detect.limits.max_scope
                ),
                json!({"named": named.len(), "max": self.ml.detect.limits.max_scope}),
            ));
        }
        let base_set: Option<HashSet<u64>> = base.as_ref().filter(|_| scope.ids.is_some()).map(|b| b.iter().map(|i| i.0).collect());
        let Some(store) = self.ml.store.as_ref() else { return Err(refuse(DetectorFault::BadIndex, "the embedding store is not loaded")) };
        let dim = file.head.dim();
        let mut seen: HashSet<u64> = HashSet::new();
        let (mut ids, mut features) = (Vec::new(), Vec::new());
        let mut c = ApplyCounts { named: named.len(), ..ApplyCounts::default() };
        for &raw in &named {
            if !seen.insert(raw) {
                c.duplicates += 1;
                continue;
            }
            let Some(ph) = self.catalog.photo(PhotoId(raw)) else {
                c.unknown_ids += 1;
                continue;
            };
            if base_set.as_ref().is_some_and(|s| !s.contains(&raw)) {
                c.outside_scope += 1;
                continue;
            }
            if ph.local {
                c.skipped_local += 1;
                continue;
            }
            if ph.deleted {
                c.skipped_deleted += 1;
                continue;
            }
            if exclude_rejected && ph.flag == Flag::Reject {
                c.skipped_rejected += 1;
                continue;
            }
            match store.get(raw, super::super::photo_fingerprint(ph)).filter(|r| r.len() == dim) {
                Some(row) => {
                    ids.push(raw);
                    features.extend_from_slice(row);
                    c.scored += 1;
                }
                None => c.not_indexed += 1,
            }
        }
        // the trained flags need this library's label file for this very fit
        let trained: Option<HashSet<u64>> = self.detect_library_dir().and_then(|dir| match files::read_labels(&files::labels_path(&dir, &name)) {
            // (a saved label whose photo now has other content is kept for a refit, but this is not that photo)
            Ok(l) if l.fit_id == file.fit_id => Some(
                l.positives
                    .iter()
                    .chain(&l.negatives)
                    .filter(|(i, fp)| self.catalog.photo(PhotoId(*i)).is_none_or(|p| super::super::photo_fingerprint(p) == *fp))
                    .map(|(i, _)| *i)
                    .collect(),
            ),
            _ => None,
        });
        let flags = trained.as_ref().map(|t| {
            let near = near_trained(self, &ids, t);
            ids.iter().map(|i| (t.contains(i), near.contains(i))).collect::<Vec<_>>()
        });
        let counts = c.json();
        let total = ids.len() as u64;
        let job = ApplyJob {
            head: file.head.clone(),
            ids,
            features,
            flags,
            exclude_trained,
            #[cfg(test)]
            panic: std::mem::take(&mut self.ml.detect.seams.panic_in_job),
        };
        let (mut rec, guard, row_cancel, progress, started_flag) = self.detect_new_record(Kind::Apply, &name, &active.tag, total);
        rec.counts = counts;
        let key = rec.key.clone();
        let handle = guard.handle();
        let queued = Job::new(key, move |ctx: &Ctx| -> Result<DetectOutput, JobError> {
            let _keep_row_until_the_job_is_dropped = &guard;
            started_flag.store(true, Ordering::Relaxed);
            let cancelled = || ctx.cancelled() || row_cancel.load(Ordering::Relaxed);
            #[cfg(test)]
            if job.panic {
                std::panic::panic_any("a test panic in the detector job");
            }
            let d = job.head.dim();
            let mut ranked: Vec<Ranked> = Vec::with_capacity(job.ids.len());
            let (mut excluded, mut unscorable) = (0usize, 0usize);
            for (i, (id, row)) in job.ids.iter().zip(job.features.chunks_exact(d.max(1))).enumerate() {
                if i % PROGRESS_EVERY == 0 {
                    if cancelled() {
                        return Err(JobError::Cancelled);
                    }
                    progress.done.store(i as u64, Ordering::Relaxed);
                    handle.progress(i as u64, job.ids.len() as u64);
                }
                let flag = job.flags.as_ref().and_then(|f| f.get(i)).copied();
                if job.exclude_trained && flag.is_some_and(|(t, n)| t || n) {
                    excluded += 1;
                    continue;
                }
                let Some(z) = job.head.score_z(row) else {
                    unscorable += 1;
                    continue;
                };
                ranked.push(Ranked { id: PhotoId(*id), z, trained: flag.map(|f| f.0), near_trained: flag.map(|f| f.1) });
            }
            ranked.sort_by(|a, b| b.z.total_cmp(&a.z).then(a.id.cmp(&b.id)));
            progress.done.store(job.ids.len() as u64, Ordering::Relaxed);
            handle.progress(job.ids.len() as u64, job.ids.len() as u64);
            Ok(DetectOutput::Apply(Box::new(ApplyDone {
                ranked,
                excluded_trained: (job.exclude_trained && job.flags.is_some()).then_some(excluded),
                unscorable,
            })))
        })
        .priority(Priority::Interactive);
        let id = self.detect_submit(rec, queued)?;
        Ok(self.detect_after_submit(id, wait, started))
    }
}

#[derive(Default)]
struct ApplyCounts {
    named: usize,
    scored: usize,
    not_indexed: usize,
    skipped_local: usize,
    skipped_deleted: usize,
    skipped_rejected: usize,
    unknown_ids: usize,
    duplicates: usize,
    outside_scope: usize,
}

impl ApplyCounts {
    fn json(&self) -> Value {
        json!({
            "named": self.named,
            "scored": self.scored,
            "notIndexed": self.not_indexed,
            "skippedLocal": self.skipped_local,
            "skippedDeleted": self.skipped_deleted,
            "skippedRejected": self.skipped_rejected,
            "unknownIds": self.unknown_ids,
            "duplicates": self.duplicates,
            "outsideScope": self.outside_scope,
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------
// status and discard

pub(crate) fn score_of(z: f64) -> f64 {
    det::sigmoid(z)
}

impl Session {
    /// Judges a held ranking against the library and model now: `LibraryChanged` or `ModelChanged`.
    pub(crate) fn detect_stamp_check(&mut self, held: &HeldApply) -> Result<(), Out> {
        if !Arc::ptr_eq(&held.library, &self.library_identity) {
            return Err(refuse(
                DetectorFault::LibraryChanged,
                "the ranking was made in another library; its photo ids mean nothing here: apply the detector again",
            ));
        }
        if self.detect_active_tag().as_deref() != Some(held.tag.as_str()) {
            return Err(refuse(DetectorFault::ModelChanged, "another AI model was selected since the ranking was made: apply the detector again"));
        }
        Ok(())
    }

    /// The status payload of `job` (optionally with a page of the ranking).
    pub(crate) fn detect_status_value(&mut self, job: u64, include_ranked: Option<()>, offset: usize, limit: usize) -> Value {
        let Some(r) = self.ml.detect.record(job) else { return json!({"job": job, "state": "gone"}) };
        let mut v = json!({
            "job": r.id,
            "taskId": r.task_id,
            "kind": r.kind.as_str(),
            "detector": r.detector,
            "state": state_name(r),
            "progress": {"checked": r.progress.done.load(Ordering::Relaxed), "total": r.progress.total.load(Ordering::Relaxed)},
            "counts": r.counts,
        });
        let o = v.as_object_mut();
        let Some(o) = o else { return v };
        if !r.warnings.is_empty() {
            o.insert("warnings".into(), json!(r.warnings.iter().map(|w| w.as_str()).collect::<Vec<_>>()));
        }
        if let Some((fault, message, details)) = &r.error {
            let mut e = json!({"fault": fault.as_str(), "message": message});
            if let (Some(d), Some(eo)) = (details, e.as_object_mut()) {
                eo.insert("details".into(), d.clone());
            }
            o.insert("error".into(), e);
        }
        if r.result_replaced {
            o.insert("resultReplaced".into(), json!(true));
        }
        if r.result_discarded {
            o.insert("resultDiscarded".into(), json!(true));
        }
        let kind = r.kind;
        let mut result = r.result.clone();
        let task_done = r.state == JobState::Done;
        let counts = r.counts.clone();
        if kind == Kind::Apply
            && task_done
            && let Some(h) = self.ml.detect.apply_slot.as_ref().filter(|h| h.job == job)
        {
            let mut res = json!({"total": h.ranked.len(), "counts": counts, "scoresUncalibrated": true});
            if let Some(ro) = res.as_object_mut() {
                if let Some(n) = self.ml.detect.record(job).and_then(|r| r.result.as_ref()).and_then(|x| x.get("excludedTrained")) {
                    ro.insert("excludedTrained".into(), n.clone());
                }
                if include_ranked.is_some() {
                    let page: Vec<Value> = h
                        .ranked
                        .iter()
                        .skip(offset)
                        .take(limit)
                        .map(|x| json!({"id": x.id.0, "score": score_of(x.z), "logit": x.z, "trained": x.trained, "nearTrained": x.near_trained}))
                        .collect();
                    ro.insert("ranked".into(), json!(page));
                    ro.insert("offset".into(), json!(offset));
                    ro.insert("matchedTotal".into(), json!(h.ranked.len()));
                }
            }
            result = Some(res);
        }
        if let Some(res) = result {
            o.insert("result".into(), res);
        }
        v
    }

    /// `detector.status`.
    pub(crate) fn detector_status(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_status_inner(p))
    }

    fn detector_status_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.status";
        let m = params(p, C, &["job", "include", "offset", "limit"])?;
        let job = opt_u64(m, "job", C)?;
        let include = match m.get("include") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if s == "ranked" => Some(()),
            Some(_) => return Err(bad(C, "`include` is \"ranked\"").into()),
        };
        let offset = opt_u64(m, "offset", C)?.unwrap_or(0) as usize;
        let limit = match m.get("limit") {
            None | Some(Value::Null) => 1000usize,
            Some(v) => v.as_u64().filter(|l| (1..=1000).contains(l)).ok_or_else(|| bad(C, "`limit` is 1 to 1000"))? as usize,
        };
        self.drain_detect();
        let id = match job {
            Some(j) => j,
            None => match self.ml.detect.jobs.back() {
                Some(r) => r.id,
                None => return Err(refuse(DetectorFault::NoSuchJob, "no detector job has been started in this session")),
            },
        };
        if self.ml.detect.record(id).is_none() {
            return Err(refuse(DetectorFault::NoSuchJob, format!("no job {id} (only the latest {} are kept)", self.ml.detect.limits.jobs_kept)));
        }
        if include.is_some()
            && let Some(h) = self.ml.detect.apply_slot.take_if(|h| h.job == id)
        {
            let checked = self.detect_stamp_check(&h);
            self.ml.detect.apply_slot = Some(h);
            checked?;
        }
        Ok(self.detect_status_value(id, include, offset, limit))
    }

    /// `detector.discard`.
    pub(crate) fn detector_discard(&mut self, p: &Value) -> crate::Result<Value> {
        finish(self.detector_discard_inner(p))
    }

    fn detector_discard_inner(&mut self, p: &Value) -> Result<Value, Out> {
        const C: &str = "detector.discard";
        let m = params(p, C, &["job", "kind"])?;
        let job = opt_u64(m, "job", C)?;
        let kind = match m.get("kind") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if s == "apply" => Some(Kind::Apply),
            Some(Value::String(s)) if s == "fit" => Some(Kind::Fit),
            Some(_) => return Err(bad(C, "`kind` is \"apply\" or \"fit\"").into()),
        };
        if let (Some(j), Some(k)) = (job, kind) {
            let actual = self.ml.detect.record(j).map(|r| if r.kind == Kind::Apply { Kind::Apply } else { Kind::Fit });
            if actual.is_some_and(|a| a != k) {
                return Err(bad(C, format!("job {j} is not a {} job", if k == Kind::Apply { "apply" } else { "fit" })).into());
            }
        }
        self.drain_detect();
        let mut discarded = Vec::new();
        let want_apply = match (job, kind) {
            (Some(j), _) => self.ml.detect.apply_slot.as_ref().is_some_and(|h| h.job == j),
            (None, Some(k)) => k == Kind::Apply,
            (None, None) => true,
        };
        let want_fit = match (job, kind) {
            (Some(j), _) => self.ml.detect.fit_slot == Some(j),
            (None, Some(k)) => k == Kind::Fit,
            (None, None) => true,
        };
        if want_apply && let Some(h) = self.ml.detect.apply_slot.take() {
            discarded.push(h.job);
            self.detect_result_gone(h.job, true);
        }
        if want_fit && let Some(j) = self.ml.detect.fit_slot.take() {
            discarded.push(j);
            self.detect_result_gone(j, true);
        }
        Ok(json!({"discarded": discarded}))
    }
}
