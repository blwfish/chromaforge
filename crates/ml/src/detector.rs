//! User-trained detectors: the pure fit, fold and metric code (no engine types, no files, no threads).
//!
//! A detector is a named linear head on the cached CLIP embeddings: binary logistic regression on standardised
//! features, `lambda` chosen by a grouped cross-validation, reported by a nested grouped cross-validation (the
//! exact procedure is the design's section 4.8):
//!
//! - [`group_frames`] puts the labelled frames in bursts (consecutive stated capture times at most [`GAP_SECONDS`]
//!   apart, a chain at most [`SPAN_SECONDS`] long; frames without a stated time group by folder), the unit the folds
//!   keep whole so a burst never sits on both sides of a split;
//! - [`assign_folds`] spreads the groups over K folds (greedy, then a repair pass; deterministic, `seed` only breaks
//!   ties);
//! - [`plan`] checks the minimums and computes every outer and inner fold assignment synchronously (cheap), and
//!   [`run`] then fits: 5 outer folds each with a 3-fold inner `lambda` search (114 fits, or 6 in small-data mode)
//!   and the final head on everything, calling `cancel` and `progress` between iterations and fits;
//! - [`evaluate`] turns one fold's scores into the per-fold metrics (average precision with tie blocks scored at
//!   their mid-rank, precision at `R/4, R/2, R`, recall at precision and at false-positive rate) and
//!   [`Report`] aggregates them with the spec's rules for the points that are undefined on a fold.
//!
//! Everything is `f64` accumulation over an `f32` matrix, single-threaded and in a fixed order, so the same inputs and
//! seed give the same weights. Hostile numbers (non-finite features, absurd sizes, odd shapes) are refusals, never
//! panics. Plain `std` plus `serde`: no `rand`, no `chrono`, no linear-algebra crate.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Outer cross-validation folds (the report) and inner folds (the `lambda` search).
pub const OUTER_FOLDS: usize = 5;
pub const INNER_FOLDS: usize = 3;
/// The `lambda` values the inner search chooses between (ties go to the larger).
pub const LAMBDAS: [f64; 6] = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0];
/// The `lambda` of small-data mode, where the inner search is skipped.
pub const SMALL_DATA_LAMBDA: f64 = 1.0;
/// Frames and groups needed per class.
pub const MIN_FRAMES_PER_CLASS: usize = 20;
pub const MIN_GROUPS_PER_CLASS: usize = 5;
/// Small-data mode: fewer than this many frames, or groups, in either class.
pub const SMALL_DATA_FRAMES: usize = 100;
pub const SMALL_DATA_GROUPS: usize = 15;
/// Consecutive frames at most this many seconds apart chain into one burst; a chain never spans more than the cap.
pub const GAP_SECONDS: i64 = 10;
pub const SPAN_SECONDS: i64 = 120;
/// The largest embedding a head takes (the aesthetic head's bound).
pub const MAX_DIM: usize = 4096;
/// Frames in one fit, and frames times dimension (the standardised matrix is held as `f32`, 400 MB at the cap).
pub const MAX_FIT_FRAMES: usize = 100_000;
pub const MAX_FIT_VALUES: usize = 100_000_000;
/// L-BFGS settings.
pub const MAX_ITERATIONS: usize = 500;
const LBFGS_MEMORY: usize = 10;
const GRAD_TOLERANCE: f64 = 1e-5;
const REL_F_TOLERANCE: f64 = 1e-7;
const ARMIJO_C1: f64 = 1e-4;
const MAX_HALVINGS: usize = 20;
const CURVATURE_EPS: f64 = 1e-10;
/// A feature whose standard deviation is below this is given scale 1 (a constant column).
pub const MIN_SCALE: f64 = 1e-8;
/// The largest positive share one group may hold of all positives, as the integer test `5 * largest <= 2 * P`.
pub const DOMINANT_NUM: usize = 2;
pub const DOMINANT_DEN: usize = 5;
/// A fold with fewer positives than this is `lowR`; fewer test negatives is `lowNeg`; a precision point with a
/// smaller k is `lowK`.
pub const LOW_R: usize = 5;
pub const LOW_NEG: usize = 10;
pub const LOW_K: usize = 5;
/// Precision-at points, as `(name, numerator, denominator)` of R: k = ceil(R * num / den).
pub const PRECISION_POINTS: [(&str, usize, usize); 3] = [("R/4", 1, 4), ("R/2", 1, 2), ("R", 1, 1)];
/// Recall-at-precision points `(name, per mille)`.
pub const PRECISION_FLOORS: [(&str, u64); 3] = [("0.5", 500), ("0.8", 800), ("0.9", 900)];
/// Recall-at-false-positive-rate points `(name, per mille)`.
pub const FPR_POINTS: [(&str, u64); 4] = [("0.001", 1), ("0.01", 10), ("0.05", 50), ("0.1", 100)];
/// Bins of the indicative score histogram.
pub const HISTOGRAM_BINS: usize = 20;

// ---------------------------------------------------------------------------------------------------------------
// Deterministic randomness

/// SplitMix64 (Steele, Lea & Flood, "Fast splittable pseudorandom number generators", 2014; public domain).
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> SplitMix64 {
        SplitMix64(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in `0..bound` without modulo bias (0 when `bound` is 0).
    pub fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            return 0;
        }
        let zone = (u64::MAX / bound) * bound;
        loop {
            let x = self.next_u64();
            if x < zone {
                return x % bound;
            }
        }
    }
}

/// FNV-1a, 64 bit.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// `count` distinct indices of `0..n`, drawn by a seeded partial Fisher-Yates (all of them when `count >= n`), in
/// draw order.
pub fn sample_indices(n: usize, count: usize, seed: u64) -> Vec<usize> {
    let take = count.min(n);
    let mut pool: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(seed);
    for i in 0..take {
        let span = (n - i) as u64;
        let j = i + usize::try_from(rng.below(span)).unwrap_or(0);
        pool.swap(i, j);
    }
    pool.truncate(take);
    pool
}

// ---------------------------------------------------------------------------------------------------------------
// Groups

/// One labelled frame: its photo id, stated capture time (whole seconds, `None` when the photo has no full stated
/// date), a folder key (undated frames group by it) and its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub id: u64,
    pub time: Option<i64>,
    pub folder: u64,
    pub positive: bool,
}

/// A burst: its labelled frames and their classes, and the sort key `(earliest stated time or i64::MAX, smallest
/// photo id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub frames: usize,
    pub pos: usize,
    pub neg: usize,
    pub key: (i64, u64),
}

/// The frames' groups: `group_of[frame]`, the groups, each group's frames, and how many frames have no stated time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grouping {
    pub group_of: Vec<usize>,
    pub groups: Vec<Group>,
    pub members: Vec<Vec<usize>>,
    pub undated_frames: usize,
}

/// Groups `frames` into bursts: dated frames sorted by (time, photo id) chain while the gap to the previous frame is
/// at most [`GAP_SECONDS`] and the time since the chain's first frame is at most [`SPAN_SECONDS`]; undated frames
/// form one group per folder with key time `i64::MAX`.
pub fn group_frames(frames: &[Frame]) -> Grouping {
    let mut dated: Vec<usize> = (0..frames.len()).filter(|&i| frames.get(i).is_some_and(|f| f.time.is_some())).collect();
    dated.sort_by_key(|&i| frames.get(i).map(|f| (f.time.unwrap_or(0), f.id)).unwrap_or((0, 0)));
    let mut members: Vec<Vec<usize>> = Vec::new();
    let mut first_time = 0i64;
    let mut prev_time = 0i64;
    for &i in &dated {
        let Some(t) = frames.get(i).and_then(|f| f.time) else { continue };
        let continues = !members.is_empty() && t.saturating_sub(prev_time) <= GAP_SECONDS && t.saturating_sub(first_time) <= SPAN_SECONDS;
        if continues {
            if let Some(last) = members.last_mut() {
                last.push(i);
            }
        } else {
            members.push(vec![i]);
            first_time = t;
        }
        prev_time = t;
    }
    let mut by_folder: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    let mut undated_frames = 0usize;
    for (i, f) in frames.iter().enumerate() {
        if f.time.is_none() {
            undated_frames += 1;
            by_folder.entry(f.folder).or_default().push(i);
        }
    }
    members.extend(by_folder.into_values());
    let mut group_of = vec![0usize; frames.len()];
    let mut groups = Vec::with_capacity(members.len());
    for (g, ms) in members.iter().enumerate() {
        let mut pos = 0usize;
        let mut earliest = i64::MAX;
        let mut min_id = u64::MAX;
        for &i in ms {
            if let Some(f) = frames.get(i) {
                pos += usize::from(f.positive);
                min_id = min_id.min(f.id);
                if let Some(t) = f.time {
                    earliest = earliest.min(t);
                }
            }
            if let Some(slot) = group_of.get_mut(i) {
                *slot = g;
            }
        }
        groups.push(Group { frames: ms.len(), pos, neg: ms.len() - pos, key: (earliest, min_id) });
    }
    Grouping { group_of, groups, members, undated_frames }
}

// ---------------------------------------------------------------------------------------------------------------
// Folds

/// The fold assignment could not give every fold a positive and a negative. Unreachable under the minimums (the
/// property test asserts it); an internal-invariant fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldsInfeasible;

fn key_hash(seed: u64, key: (i64, u64)) -> u64 {
    let bytes = [key.0.to_be_bytes(), key.1.to_be_bytes()].concat();
    SplitMix64::new(seed ^ fnv1a64(&bytes)).next_u64()
}

/// Spreads `groups` over `k` folds: positive-bearing groups first (most positives, then largest, to the fold with
/// the fewest positives, then frames, then the lowest index), negative-only groups next (largest first, to the fold
/// with the fewest negatives), then a repair pass that moves a group from a donor fold into any fold still lacking a
/// class. Deterministic; `seed` breaks ties through a hash of the group's key.
pub fn assign_folds(groups: &[Group], k: usize, seed: u64) -> Result<Vec<usize>, FoldsInfeasible> {
    if k == 0 {
        return Err(FoldsInfeasible);
    }
    let n = groups.len();
    let hashes: Vec<u64> = groups.iter().map(|g| key_hash(seed, g.key)).collect();
    let mut fold = vec![usize::MAX; n];
    let (mut pos, mut neg, mut frames) = (vec![0usize; k], vec![0usize; k], vec![0usize; k]);

    let mut positive_bearing: Vec<usize> = (0..n).filter(|&g| groups.get(g).is_some_and(|x| x.pos > 0)).collect();
    positive_bearing.sort_by(|&a, &b| {
        let (ga, gb) = (&groups[a], &groups[b]);
        gb.pos.cmp(&ga.pos).then(gb.frames.cmp(&ga.frames)).then(hashes[a].cmp(&hashes[b])).then(ga.key.cmp(&gb.key))
    });
    let place = |g: usize, f: usize, fold: &mut Vec<usize>, pos: &mut Vec<usize>, neg: &mut Vec<usize>, frames: &mut Vec<usize>| {
        let x = &groups[g];
        fold[g] = f;
        pos[f] += x.pos;
        neg[f] += x.neg;
        frames[f] += x.frames;
    };
    for g in positive_bearing {
        let f = (0..k).min_by_key(|&f| (pos[f], frames[f], f)).unwrap_or(0);
        place(g, f, &mut fold, &mut pos, &mut neg, &mut frames);
    }
    let mut negative_only: Vec<usize> = (0..n).filter(|&g| groups.get(g).is_some_and(|x| x.pos == 0)).collect();
    negative_only.sort_by(|&a, &b| {
        let (ga, gb) = (&groups[a], &groups[b]);
        gb.frames.cmp(&ga.frames).then(hashes[a].cmp(&hashes[b])).then(ga.key.cmp(&gb.key))
    });
    for g in negative_only {
        let f = (0..k).min_by_key(|&f| (neg[f], f)).unwrap_or(0);
        place(g, f, &mut fold, &mut pos, &mut neg, &mut frames);
    }

    // repair: each move removes at least one (fold, class) lack and creates none, so 2K moves at most
    for _ in 0..=(2 * k) {
        let lack = (0..k).find_map(|f| {
            if pos[f] == 0 {
                Some((f, true))
            } else if neg[f] == 0 {
                Some((f, false))
            } else {
                None
            }
        });
        let Some((f, want_pos)) = lack else { return Ok(fold) };
        let count = |d: usize| if want_pos { pos[d] } else { neg[d] };
        let mut donors: Vec<usize> = (0..k).filter(|&d| d != f).collect();
        donors.sort_by(|&a, &b| count(b).cmp(&count(a)).then(a.cmp(&b)));
        let mut moved = None;
        'donors: for d in donors {
            let mut candidates: Vec<usize> =
                (0..n).filter(|&g| fold[g] == d && groups.get(g).is_some_and(|x| if want_pos { x.pos > 0 } else { x.neg > 0 })).collect();
            candidates.sort_by(|&a, &b| groups[a].frames.cmp(&groups[b].frames).then(groups[a].key.cmp(&groups[b].key)));
            for g in candidates {
                let x = &groups[g];
                if pos[d] > x.pos && neg[d] > x.neg {
                    moved = Some((g, d));
                    break 'donors;
                }
            }
        }
        let Some((g, d)) = moved else { return Err(FoldsInfeasible) };
        let x = groups[g];
        pos[d] -= x.pos;
        neg[d] -= x.neg;
        frames[d] -= x.frames;
        place(g, f, &mut fold, &mut pos, &mut neg, &mut frames);
    }
    Err(FoldsInfeasible)
}

// ---------------------------------------------------------------------------------------------------------------
// The head

/// A fitted linear head on standardised features: `z = w . ((x - mean) / scale) + b`. Every number is the `f32`
/// that is stored; scoring computes in `f64` from them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Head {
    pub weights: Vec<f32>,
    pub bias: f32,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub lambda: f64,
}

impl Head {
    pub fn dim(&self) -> usize {
        self.weights.len()
    }

    /// Whether the head is well-formed for `dim`: lengths agree, every number finite, scales positive, `dim` in range.
    pub fn validate(&self, dim: usize) -> Result<(), String> {
        if dim == 0 || dim > MAX_DIM {
            return Err(format!("dimension {dim} is out of range 1..={MAX_DIM}"));
        }
        if self.weights.len() != dim || self.mean.len() != dim || self.scale.len() != dim {
            return Err(format!(
                "the head has {} weights, {} means and {} scales for dimension {dim}",
                self.weights.len(),
                self.mean.len(),
                self.scale.len()
            ));
        }
        if !self.bias.is_finite() || !self.lambda.is_finite() || self.lambda < 0.0 {
            return Err("the head has a non-finite bias or lambda".into());
        }
        if self.weights.iter().chain(self.mean.iter()).any(|v| !v.is_finite()) {
            return Err("the head has a non-finite weight or mean".into());
        }
        if self.scale.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err("the head has a scale that is not positive and finite".into());
        }
        Ok(())
    }

    /// The raw score `z` of one feature vector, or `None` when its length is wrong or the result is not finite.
    pub fn score_z(&self, x: &[f32]) -> Option<f64> {
        if x.len() != self.weights.len() || self.mean.len() != x.len() || self.scale.len() != x.len() {
            return None;
        }
        let mut z = f64::from(self.bias);
        for (((xv, w), m), s) in x.iter().zip(&self.weights).zip(&self.mean).zip(&self.scale) {
            z += f64::from(*w) * ((f64::from(*xv) - f64::from(*m)) / f64::from(*s));
        }
        z.is_finite().then_some(z)
    }
}

/// `sigmoid(z)` as the spec's display score: `1 / (1 + exp(-z))` in `f64` (1.0 above `z` of about 36.74).
pub fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn softplus(z: f64) -> f64 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

/// What one L-BFGS fit did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitInfo {
    pub iterations: usize,
    /// Stopped on the gradient or the objective tolerance (not on the iteration cap or a failed line search).
    pub converged: bool,
    pub line_search_failed: bool,
}

/// A cancel request seen between iterations or fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

struct Problem<'a> {
    /// Standardised rows, `n * d`.
    x: &'a [f32],
    d: usize,
    positive: &'a [bool],
    /// Per-sample weights (balanced, mean 1).
    weight: &'a [f64],
}

impl Problem<'_> {
    fn n(&self) -> usize {
        self.positive.len()
    }

    /// Mean weighted logistic loss plus `lambda / 2 |w|^2` (bias unpenalised), and its gradient into `grad`.
    fn objective(&self, th: &[f64], lambda: f64, grad: &mut [f64]) -> f64 {
        let d = self.d;
        let (w, b) = (th.get(..d).unwrap_or(&[]), th.get(d).copied().unwrap_or(0.0));
        grad.iter_mut().for_each(|g| *g = 0.0);
        let mut loss = 0.0f64;
        let mut gbias = 0.0f64;
        // (`max(1)`: a zero-width problem has no rows, and `chunks_exact(0)` would panic)
        for ((row, &pos), &sw) in self.x.chunks_exact(d.max(1)).zip(self.positive).zip(self.weight) {
            let mut z = b;
            for (xv, wv) in row.iter().zip(w) {
                z += f64::from(*xv) * wv;
            }
            let y = if pos { 1.0 } else { 0.0 };
            loss += sw * (softplus(z) - y * z);
            let r = sw * (sigmoid(z) - y);
            for (g, xv) in grad.iter_mut().zip(row) {
                *g += r * f64::from(*xv);
            }
            gbias += r;
        }
        let inv_n = 1.0 / self.n().max(1) as f64;
        let mut reg = 0.0;
        for (j, wv) in w.iter().enumerate() {
            if let Some(g) = grad.get_mut(j) {
                *g = *g * inv_n + lambda * wv;
            }
            reg += wv * wv;
        }
        if let Some(g) = grad.get_mut(d) {
            *g = gbias * inv_n;
        }
        loss * inv_n + 0.5 * lambda * reg
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The stopping tolerances (the spec's, except in tests that compare against a reference solver).
#[derive(Clone, Copy)]
struct Tolerances {
    grad: f64,
    rel_f: f64,
}

const SPEC_TOLERANCES: Tolerances = Tolerances { grad: GRAD_TOLERANCE, rel_f: REL_F_TOLERANCE };

fn lbfgs(p: &Problem, lambda: f64, cancel: &dyn Fn() -> bool) -> Result<(Vec<f64>, FitInfo), Cancelled> {
    lbfgs_with(p, lambda, SPEC_TOLERANCES, cancel)
}

fn lbfgs_with(p: &Problem, lambda: f64, tol: Tolerances, cancel: &dyn Fn() -> bool) -> Result<(Vec<f64>, FitInfo), Cancelled> {
    let m = p.d + 1;
    let mut th = vec![0.0f64; m];
    let mut g = vec![0.0f64; m];
    let mut f = p.objective(&th, lambda, &mut g);
    let mut s_hist: VecDeque<Vec<f64>> = VecDeque::new();
    let mut y_hist: VecDeque<Vec<f64>> = VecDeque::new();
    let mut rho_hist: VecDeque<f64> = VecDeque::new();
    let mut info = FitInfo { iterations: 0, converged: false, line_search_failed: false };
    let mut trial = vec![0.0f64; m];
    let mut g_new = vec![0.0f64; m];
    while info.iterations < MAX_ITERATIONS {
        if cancel() {
            return Err(Cancelled);
        }
        if g.iter().fold(0.0f64, |a, v| a.max(v.abs())) < tol.grad {
            info.converged = true;
            break;
        }
        // two-loop recursion: dir = -H g
        let mut q = g.clone();
        let mut alphas = vec![0.0f64; s_hist.len()];
        for i in (0..s_hist.len()).rev() {
            let (Some(s), Some(y), Some(rho)) = (s_hist.get(i), y_hist.get(i), rho_hist.get(i)) else { continue };
            let a = rho * dot(s, &q);
            if let Some(slot) = alphas.get_mut(i) {
                *slot = a;
            }
            for (qv, yv) in q.iter_mut().zip(y) {
                *qv -= a * yv;
            }
        }
        if let (Some(s), Some(y)) = (s_hist.back(), y_hist.back()) {
            let yy = dot(y, y);
            if yy > 0.0 {
                let gamma = dot(s, y) / yy;
                q.iter_mut().for_each(|v| *v *= gamma);
            }
        }
        for i in 0..s_hist.len() {
            let (Some(s), Some(y), Some(rho)) = (s_hist.get(i), y_hist.get(i), rho_hist.get(i)) else { continue };
            let beta = rho * dot(y, &q);
            let a = alphas.get(i).copied().unwrap_or(0.0);
            for (qv, sv) in q.iter_mut().zip(s) {
                *qv += sv * (a - beta);
            }
        }
        let mut dir: Vec<f64> = q.iter().map(|v| -v).collect();
        let mut dg = dot(&g, &dir);
        if dg >= 0.0 || !dg.is_finite() {
            // not a descent direction: restart from steepest descent
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            dir = g.iter().map(|v| -v).collect();
            dg = -dot(&g, &g);
        }
        let mut t = if s_hist.is_empty() { (1.0 / dot(&g, &g).sqrt()).min(1.0) } else { 1.0 };
        let mut accepted = None;
        for _ in 0..=MAX_HALVINGS {
            for ((tv, thv), dv) in trial.iter_mut().zip(&th).zip(&dir) {
                *tv = thv + t * dv;
            }
            let f_new = p.objective(&trial, lambda, &mut g_new);
            if f_new.is_finite() && f_new <= f + ARMIJO_C1 * t * dg {
                accepted = Some(f_new);
                break;
            }
            t *= 0.5;
        }
        let Some(f_new) = accepted else {
            info.line_search_failed = true;
            break;
        };
        let s: Vec<f64> = trial.iter().zip(&th).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy = dot(&s, &y);
        if sy > CURVATURE_EPS * dot(&s, &s).sqrt() * dot(&y, &y).sqrt() {
            if s_hist.len() == LBFGS_MEMORY {
                s_hist.pop_front();
                y_hist.pop_front();
                rho_hist.pop_front();
            }
            s_hist.push_back(s);
            y_hist.push_back(y);
            rho_hist.push_back(1.0 / sy);
        }
        std::mem::swap(&mut th, &mut trial);
        std::mem::swap(&mut g, &mut g_new);
        let converged_f = (f - f_new).abs() / f_new.abs().max(1.0) < tol.rel_f;
        f = f_new;
        info.iterations += 1;
        if converged_f {
            info.converged = true;
            break;
        }
    }
    Ok((th, info))
}

/// The training data of a fit: `rows` features of `dim` numbers each (row-major) and each row's class.
#[derive(Clone, Copy, Debug)]
pub struct Data<'a> {
    pub features: &'a [f32],
    pub dim: usize,
    pub positive: &'a [bool],
}

impl Data<'_> {
    fn row(&self, i: usize) -> &[f32] {
        let start = i.saturating_mul(self.dim);
        self.features.get(start..start.saturating_add(self.dim)).unwrap_or(&[])
    }
}

/// The divisor a standardised column gets: its population sd, or 1 for a column that is (all but) constant, so it is
/// neither divided by nothing nor blown up. A sd below [`MIN_SCALE`] is "constant"; one at it is kept.
fn scale_of(sd: f64) -> f32 {
    if sd < MIN_SCALE { 1.0 } else { sd as f32 }
}

/// The per-sample weights of the positive and the negative class: inverse class frequency, normalised so the weights
/// average 1 (`n / 2P` and `n / 2N`; each class then carries half of the total weight). A class that is absent
/// leaves both at 1.
fn balanced_weights(positives: usize, negatives: usize) -> (f64, f64) {
    let n = (positives + negatives) as f64;
    if positives > 0 && negatives > 0 { (n / (2.0 * positives as f64), n / (2.0 * negatives as f64)) } else { (1.0, 1.0) }
}

/// Fits one head on the rows `idx` at `lambda`: standardises on those rows only, weights the classes by inverse
/// frequency (normalised to mean 1), runs L-BFGS from zero. Fewer than one row of either class gives a zero head.
pub fn fit_head(data: &Data, idx: &[usize], lambda: f64, cancel: &dyn Fn() -> bool) -> Result<(Head, FitInfo), Cancelled> {
    let d = data.dim;
    let n = idx.len();
    let mut mean = vec![0.0f64; d];
    for &i in idx {
        for (m, v) in mean.iter_mut().zip(data.row(i)) {
            *m += f64::from(*v);
        }
    }
    let inv_n = 1.0 / n.max(1) as f64;
    mean.iter_mut().for_each(|m| *m *= inv_n);
    let mean32: Vec<f32> = mean.iter().map(|m| *m as f32).collect();
    let mut var = vec![0.0f64; d];
    for &i in idx {
        for ((v, x), m) in var.iter_mut().zip(data.row(i)).zip(&mean32) {
            let diff = f64::from(*x) - f64::from(*m);
            *v += diff * diff;
        }
    }
    let scale32: Vec<f32> = var.iter().map(|v| scale_of((v * inv_n).sqrt())).collect();
    let mut x = Vec::with_capacity(n.saturating_mul(d));
    let mut positive = Vec::with_capacity(n);
    for &i in idx {
        for ((v, m), s) in data.row(i).iter().zip(&mean32).zip(&scale32) {
            x.push(((f64::from(*v) - f64::from(*m)) / f64::from(*s)) as f32);
        }
        positive.push(data.positive.get(i).copied().unwrap_or(false));
    }
    let p_count = positive.iter().filter(|p| **p).count();
    let (wp, wn) = balanced_weights(p_count, n - p_count);
    let weight: Vec<f64> = positive.iter().map(|p| if *p { wp } else { wn }).collect();
    let problem = Problem { x: &x, d, positive: &positive, weight: &weight };
    let (th, info) = lbfgs(&problem, lambda, cancel)?;
    let weights: Vec<f32> = th.iter().take(d).map(|v| *v as f32).collect();
    let bias = th.get(d).copied().unwrap_or(0.0) as f32;
    Ok((Head { weights, bias, mean: mean32, scale: scale32, lambda }, info))
}

/// Raw scores `z` of the rows `idx` (a row the head cannot score, which cannot happen for finite input, scores `-inf`).
fn scores(head: &Head, data: &Data, idx: &[usize]) -> Vec<f64> {
    idx.iter().map(|&i| head.score_z(data.row(i)).unwrap_or(f64::NEG_INFINITY)).collect()
}

// ---------------------------------------------------------------------------------------------------------------
// Metrics

/// A point of a fold's metrics: a number, or why there is none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Point {
    Value(f64),
    /// Precision at a k below [`LOW_K`].
    LowK,
    /// Recall at a false-positive rate with too few negatives to resolve it.
    LowN,
    /// No cutoff reaches the precision.
    NotReached,
}

impl Point {
    fn json(self) -> Value {
        match self {
            Point::Value(v) => json!(v),
            Point::LowK => json!("lowK"),
            Point::LowN => json!("lowN"),
            Point::NotReached => json!("notReached"),
        }
    }
}

/// The implied deployment figures of a recall-at-FPR point at a given prevalence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtPrevalence {
    pub flagged_fraction: f64,
    pub precision: Option<f64>,
}

/// One fold's metrics (its own head, its own test side).
#[derive(Clone, Debug, PartialEq)]
pub struct FoldMetrics {
    pub positives: usize,
    pub negatives: usize,
    pub low_r: bool,
    pub low_neg: bool,
    pub ap: f64,
    pub precision_at: Vec<(&'static str, Point)>,
    pub recall_at_precision: Vec<(&'static str, Point)>,
    pub recall_at_fpr: Vec<(&'static str, Point)>,
    pub at_prevalence: Option<Vec<(&'static str, Option<AtPrevalence>)>>,
}

/// Blocks of exactly equal scores in ranking order: `(items, positives)`.
fn blocks(z: &[f64], positive: &[bool]) -> Vec<(usize, usize)> {
    let mut order: Vec<usize> = (0..z.len().min(positive.len())).collect();
    order.sort_by(|&a, &b| {
        let (za, zb) = (z.get(a).copied().unwrap_or(f64::NEG_INFINITY), z.get(b).copied().unwrap_or(f64::NEG_INFINITY));
        zb.total_cmp(&za)
    });
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut last: Option<f64> = None;
    for i in order {
        let (zi, pi) = (z.get(i).copied().unwrap_or(f64::NEG_INFINITY), positive.get(i).copied().unwrap_or(false));
        if last == Some(zi) {
            if let Some(b) = out.last_mut() {
                b.0 += 1;
                b.1 += usize::from(pi);
            }
        } else {
            out.push((1, usize::from(pi)));
            last = Some(zi);
        }
    }
    out
}

/// Average precision: the step-wise sum `(R_n - R_{n-1}) P_n` over the ranking, where a block of exactly equal scores
/// is scored at its mid-rank position, its positives spread evenly through it (so an all-equal ranking scores the
/// class prevalence, and a tied pair of one positive and one negative at the top scores 0.5), never by photo id.
pub fn average_precision(z: &[f64], positive: &[bool]) -> f64 {
    ap_from_blocks(&blocks(z, positive))
}

fn ap_from_blocks(bl: &[(usize, usize)]) -> f64 {
    let total_pos: usize = bl.iter().map(|b| b.1).sum();
    if total_pos == 0 {
        return 0.0;
    }
    let (mut r0, mut tp0, mut sum) = (0usize, 0usize, 0.0f64);
    for &(m, p) in bl {
        if p > 0 {
            let rm = r0 as f64 + (m as f64 + 1.0) / 2.0;
            let tp_at = tp0 as f64 + p as f64 * (rm - r0 as f64) / m as f64;
            sum += p as f64 * tp_at / rm;
        }
        r0 += m;
        tp0 += p;
    }
    sum / total_pos as f64
}

/// Positives found in the top `k` of the ranking (linear inside a block of tied scores).
fn tp_at(bl: &[(usize, usize)], k: usize) -> f64 {
    let (mut r0, mut tp0) = (0usize, 0usize);
    for &(m, p) in bl {
        if k <= r0 + m {
            return tp0 as f64 + p as f64 * (k - r0) as f64 / m as f64;
        }
        r0 += m;
        tp0 += p;
    }
    tp0 as f64
}

/// One fold's metrics from its test scores `z` and classes. `prevalence`, when given and in (0,1), adds each
/// recall-at-FPR point's implied flagged fraction and precision. Folds with no positives or no negatives are not
/// scored (they cannot occur under the fold rules); they give AP 0 and no points.
pub fn evaluate(z: &[f64], positive: &[bool], prevalence: Option<f64>) -> FoldMetrics {
    let bl = blocks(z, positive);
    let r: usize = bl.iter().map(|b| b.1).sum();
    let total: usize = bl.iter().map(|b| b.0).sum();
    let neg = total - r;
    let ap = ap_from_blocks(&bl);

    let precision_at = PRECISION_POINTS
        .iter()
        .map(|&(name, num, den)| {
            let k = (r * num).div_ceil(den);
            let point = if k < LOW_K { Point::LowK } else { Point::Value(tp_at(&bl, k) / k as f64) };
            (name, point)
        })
        .collect();

    // cutoffs between distinct scores: (tp, fp) after each block
    let mut cuts: Vec<(usize, usize)> = Vec::with_capacity(bl.len());
    let (mut tp, mut fp) = (0usize, 0usize);
    for &(m, p) in &bl {
        tp += p;
        fp += m - p;
        cuts.push((tp, fp));
    }
    let recall_at_precision = PRECISION_FLOORS
        .iter()
        .map(|&(name, floor)| {
            let mut best: Option<usize> = None;
            for &(tp, fp) in &cuts {
                if tp > 0 && (tp as u64) * 1000 >= floor * ((tp + fp) as u64) && best.is_none_or(|b| tp > b) {
                    best = Some(tp);
                }
            }
            let point = match best {
                Some(tp) if r > 0 => Point::Value(tp as f64 / r as f64),
                _ => Point::NotReached,
            };
            (name, point)
        })
        .collect();
    let mut at_prev: Vec<(&'static str, Option<AtPrevalence>)> = Vec::new();
    let recall_at_fpr = FPR_POINTS
        .iter()
        .map(|&(name, permille)| {
            if (neg as u64) * permille < 1000 {
                at_prev.push((name, None));
                return (name, Point::LowN);
            }
            let (mut best_tp, mut best_fp) = (0usize, 0usize);
            for &(tp, fp) in &cuts {
                if (fp as u64) * 1000 <= permille * (neg as u64) && tp > best_tp {
                    best_tp = tp;
                    best_fp = fp;
                }
            }
            let tpr = if r > 0 { best_tp as f64 / r as f64 } else { 0.0 };
            let fpr = if neg > 0 { best_fp as f64 / neg as f64 } else { 0.0 };
            at_prev.push((
                name,
                prevalence.filter(|p| *p > 0.0 && *p < 1.0).map(|p| {
                    let flagged = tpr * p + fpr * (1.0 - p);
                    AtPrevalence { flagged_fraction: flagged, precision: (flagged > 0.0).then(|| tpr * p / flagged) }
                }),
            ));
            (name, Point::Value(tpr))
        })
        .collect();
    FoldMetrics {
        positives: r,
        negatives: neg,
        low_r: r < LOW_R,
        low_neg: neg < LOW_NEG,
        ap,
        precision_at,
        recall_at_precision,
        recall_at_fpr,
        at_prevalence: prevalence.filter(|p| *p > 0.0 && *p < 1.0).map(|_| at_prev),
    }
}

/// The analytic expected average precision of a random ranking of `n` photos holding `r` positives (not the
/// prevalence: for `r = 1`, `n = 100` it is about 0.052). The null a permuted-label fit is compared with.
pub fn expected_random_ap(r: usize, n: usize) -> f64 {
    if r == 0 || n < 2 || r > n {
        return if n == 1 && r == 1 { 1.0 } else { 0.0 };
    }
    let h: f64 = (1..=n).map(|k| 1.0 / k as f64).sum();
    let (r, n) = (r as f64, n as f64);
    (r - 1.0) / (n - 1.0) + h * (n - r) / (n * (n - 1.0))
}

/// Mean and sample standard deviation (n - 1) of `values`; `None` for the mean over zero values and for the sd
/// over fewer than two.
pub fn mean_sd(values: &[f64]) -> (Option<f64>, Option<f64>) {
    if values.is_empty() {
        return (None, None);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (Some(mean), None);
    }
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (Some(mean), Some(var.sqrt()))
}

// ---------------------------------------------------------------------------------------------------------------
// The procedure

/// What the caller asked to fit.
#[derive(Clone, Copy, Debug)]
pub struct FitInput<'a> {
    pub frames: &'a [Frame],
    /// `frames.len() * dim` features, row-major, finite.
    pub features: &'a [f32],
    pub dim: usize,
    pub seed: u64,
    /// The class prevalence in the scope the detector will be applied to, when the caller gave one.
    pub prevalence: Option<f64>,
}

/// The caps of a fit (lowerable in tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_frames: usize,
    pub max_values: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { max_frames: MAX_FIT_FRAMES, max_values: MAX_FIT_VALUES }
    }
}

/// Why a fit is refused before any work: the same closed set the engine maps to `DetectorFault`s.
#[derive(Clone, Debug, PartialEq)]
pub enum Refusal {
    /// The inputs do not fit together (dimension, length).
    BadShape(String),
    /// More frames, or frames times dimension, than the caps.
    TooLarge {
        frames: usize,
        values: usize,
    },
    NonFinite {
        frames: usize,
    },
    TooFewExamples {
        positives: usize,
        negatives: usize,
    },
    TooFewGroups {
        positive_groups: usize,
        negative_groups: usize,
    },
    /// One burst holds more than the allowed share of the positives.
    DominantGroup {
        largest: usize,
        positives: usize,
    },
    FoldsInfeasible,
}

/// Everything decided synchronously: the groups and every fold assignment.
#[derive(Clone, Debug)]
pub struct Plan {
    pub grouping: Grouping,
    pub positives: usize,
    pub negatives: usize,
    pub positive_groups: usize,
    pub negative_groups: usize,
    pub small_data: bool,
    /// Fold of each group.
    pub outer: Vec<usize>,
    /// For each outer fold, the inner assignment over its training groups (ascending group index); empty in small-data mode.
    pub inner_outer: Vec<Vec<usize>>,
    /// The inner assignment over all groups (the final head's `lambda` search); empty in small-data mode.
    pub inner_whole: Vec<usize>,
    pub dominant_group_share: f64,
    pub dominant_negative_group_share: f64,
    pub max_training_side_share: f64,
    pub max_inner_side_share: f64,
    pub lambda_dominated: bool,
    /// Distinct stated capture days among the positives and among the negatives, and frames with no stated time.
    pub positive_days: usize,
    pub negative_days: usize,
    pub undated_positives: usize,
    pub undated_negatives: usize,
}

impl Plan {
    /// Fits the run will make (and report progress for): 114, or 6 in small-data mode.
    pub fn total_fits(&self) -> usize {
        if self.small_data { OUTER_FOLDS + 1 } else { OUTER_FOLDS * (INNER_FOLDS * LAMBDAS.len() + 1) + INNER_FOLDS * LAMBDAS.len() + 1 }
    }

    /// The warning for positives on at most two stated days.
    pub fn few_shoot_days(&self) -> bool {
        self.positive_days <= 2
    }

    /// Group indices of the training side of outer fold `f`, ascending.
    fn train_groups(&self, f: usize) -> Vec<usize> {
        (0..self.outer.len()).filter(|&g| self.outer.get(g).is_some_and(|x| *x != f)).collect()
    }
}

fn share(largest: usize, total: usize) -> f64 {
    if total == 0 { 0.0 } else { largest as f64 / total as f64 }
}

fn largest_positives(groups: &[Group], among: &[usize]) -> (usize, usize) {
    let mut largest = 0usize;
    let mut total = 0usize;
    for &g in among {
        if let Some(x) = groups.get(g) {
            largest = largest.max(x.pos);
            total += x.pos;
        }
    }
    (largest, total)
}

fn days(frames: &[Frame], positive: bool) -> (usize, usize) {
    let mut set = std::collections::BTreeSet::new();
    let mut undated = 0usize;
    for f in frames.iter().filter(|f| f.positive == positive) {
        match f.time {
            Some(t) => {
                set.insert(t.div_euclid(86_400));
            }
            None => undated += 1,
        }
    }
    (set.len(), undated)
}

/// Checks the inputs, the caps and the minimums in the spec's order, then computes every fold assignment.
pub fn plan(input: &FitInput, limits: &Limits) -> Result<Plan, Refusal> {
    let n = input.frames.len();
    if input.dim == 0 || input.dim > MAX_DIM {
        return Err(Refusal::BadShape(format!("dimension {} is out of range 1..={MAX_DIM}", input.dim)));
    }
    let values = n.checked_mul(input.dim).ok_or(Refusal::TooLarge { frames: n, values: usize::MAX })?;
    if n > limits.max_frames || values > limits.max_values {
        return Err(Refusal::TooLarge { frames: n, values });
    }
    if input.features.len() != values {
        return Err(Refusal::BadShape(format!("{} features for {n} frames of dimension {}", input.features.len(), input.dim)));
    }
    let bad_rows = input.features.chunks_exact(input.dim).filter(|r| r.iter().any(|v| !v.is_finite())).count();
    if bad_rows > 0 {
        return Err(Refusal::NonFinite { frames: bad_rows });
    }
    let positives = input.frames.iter().filter(|f| f.positive).count();
    let negatives = n - positives;
    if positives < MIN_FRAMES_PER_CLASS || negatives < MIN_FRAMES_PER_CLASS {
        return Err(Refusal::TooFewExamples { positives, negatives });
    }
    let grouping = group_frames(input.frames);
    let positive_groups = grouping.groups.iter().filter(|g| g.pos > 0).count();
    let negative_groups = grouping.groups.iter().filter(|g| g.neg > 0).count();
    if positive_groups < MIN_GROUPS_PER_CLASS || negative_groups < MIN_GROUPS_PER_CLASS {
        return Err(Refusal::TooFewGroups { positive_groups, negative_groups });
    }
    let all: Vec<usize> = (0..grouping.groups.len()).collect();
    let (largest, _) = largest_positives(&grouping.groups, &all);
    if DOMINANT_DEN * largest > DOMINANT_NUM * positives {
        return Err(Refusal::DominantGroup { largest, positives });
    }
    let largest_neg = grouping.groups.iter().map(|g| g.neg).max().unwrap_or(0);
    let small_data =
        positives < SMALL_DATA_FRAMES || negatives < SMALL_DATA_FRAMES || positive_groups < SMALL_DATA_GROUPS || negative_groups < SMALL_DATA_GROUPS;

    let outer = assign_folds(&grouping.groups, OUTER_FOLDS, input.seed).map_err(|_| Refusal::FoldsInfeasible)?;
    let mut plan = Plan {
        positives,
        negatives,
        positive_groups,
        negative_groups,
        small_data,
        inner_outer: Vec::new(),
        inner_whole: Vec::new(),
        dominant_group_share: share(largest, positives),
        dominant_negative_group_share: share(largest_neg, negatives),
        max_training_side_share: 0.0,
        max_inner_side_share: 0.0,
        lambda_dominated: false,
        positive_days: 0,
        negative_days: 0,
        undated_positives: 0,
        undated_negatives: 0,
        outer,
        grouping,
    };
    (plan.positive_days, plan.undated_positives) = days(input.frames, true);
    (plan.negative_days, plan.undated_negatives) = days(input.frames, false);
    // the share of an outer training side's positives held by its largest group
    for f in 0..OUTER_FOLDS {
        let side = plan.train_groups(f);
        let (largest, total) = largest_positives(&plan.grouping.groups, &side);
        plan.max_training_side_share = plan.max_training_side_share.max(share(largest, total));
    }
    if !small_data {
        let mut inner_outer = Vec::with_capacity(OUTER_FOLDS);
        for f in 0..OUTER_FOLDS {
            let side = plan.train_groups(f);
            let sub: Vec<Group> = side.iter().filter_map(|&g| plan.grouping.groups.get(g).copied()).collect();
            let inner = assign_folds(&sub, INNER_FOLDS, input.seed).map_err(|_| Refusal::FoldsInfeasible)?;
            plan.note_inner_shares(&side, &inner);
            inner_outer.push(inner);
        }
        let inner_whole = assign_folds(&plan.grouping.groups, INNER_FOLDS, input.seed).map_err(|_| Refusal::FoldsInfeasible)?;
        plan.note_inner_shares(&all, &inner_whole);
        plan.inner_outer = inner_outer;
        plan.inner_whole = inner_whole;
    }
    Ok(plan)
}

impl Plan {
    /// Records the largest share of positives one group holds of each inner training side (every inner fold left
    /// out in turn), and whether any is over a half.
    fn note_inner_shares(&mut self, side: &[usize], inner: &[usize]) {
        for held_out in 0..INNER_FOLDS {
            let train: Vec<usize> = side.iter().zip(inner).filter(|(_, f)| **f != held_out).map(|(g, _)| *g).collect();
            let (largest, total) = largest_positives(&self.grouping.groups, &train);
            self.max_inner_side_share = self.max_inner_side_share.max(share(largest, total));
            if 2 * largest > total {
                self.lambda_dominated = true;
            }
        }
    }
}

/// Frames (indices into the input) of the groups `side[i]` whose inner fold is, or is not, `fold`.
fn frames_of(plan: &Plan, side: &[usize], inner: &[usize], fold: usize, inside: bool) -> Vec<usize> {
    let mut out = Vec::new();
    for (g, f) in side.iter().zip(inner) {
        if (*f == fold) == inside
            && let Some(ms) = plan.grouping.members.get(*g)
        {
            out.extend_from_slice(ms);
        }
    }
    out
}

/// Chooses `lambda` for the groups `side` (assigned `inner` folds): the largest mean of the inner folds' average
/// precision weighted by each fold's positives; exact ties go to the larger `lambda`.
fn choose_lambda(data: &Data, plan: &Plan, side: &[usize], inner: &[usize], cancel: &dyn Fn() -> bool, tally: &mut Tally) -> Result<f64, Cancelled> {
    let mut best: Option<(f64, f64)> = None; // (mean AP, lambda)
    for &lambda in &LAMBDAS {
        let (mut weighted, mut weight) = (0.0f64, 0.0f64);
        for held_out in 0..INNER_FOLDS {
            let train = frames_of(plan, side, inner, held_out, false);
            let test = frames_of(plan, side, inner, held_out, true);
            let (head, info) = fit_head(data, &train, lambda, cancel)?;
            tally.add(info);
            let z = scores(&head, data, &test);
            let labels: Vec<bool> = test.iter().map(|&i| data.positive.get(i).copied().unwrap_or(false)).collect();
            let r = labels.iter().filter(|p| **p).count() as f64;
            weighted += r * average_precision(&z, &labels);
            weight += r;
            tally.fit_done();
        }
        let mean = if weight > 0.0 { weighted / weight } else { 0.0 };
        if best.is_none_or(|(b, _)| mean >= b) {
            best = Some((mean, lambda));
        }
    }
    Ok(best.map(|b| b.1).unwrap_or(SMALL_DATA_LAMBDA))
}

struct Tally<'a> {
    fits: usize,
    converged: usize,
    line_failed: usize,
    max_iterations: usize,
    done: usize,
    total: usize,
    progress: &'a dyn Fn(usize, usize),
}

impl Tally<'_> {
    fn add(&mut self, info: FitInfo) {
        self.fits += 1;
        self.converged += usize::from(info.converged);
        self.line_failed += usize::from(info.line_search_failed);
        self.max_iterations = self.max_iterations.max(info.iterations);
    }

    fn fit_done(&mut self) {
        self.done += 1;
        (self.progress)(self.done, self.total);
    }
}

/// The fit's outcome: the head to ship and its nested report.
#[derive(Clone, Debug)]
pub struct Output {
    pub head: Head,
    pub report: Report,
}

/// The nested cross-validation report (the spec's Appendix A "fit report", minus the fields only the engine knows).
#[derive(Clone, Debug)]
pub struct Report {
    pub lambda: f64,
    pub small_data: bool,
    pub folds: Vec<FoldMetrics>,
    pub mean_ap: Option<f64>,
    pub mean_ap_weighted: Option<f64>,
    pub fits: usize,
    pub converged_fits: usize,
    pub line_search_failures: usize,
    pub max_iterations: usize,
    pub histogram_positive: [usize; HISTOGRAM_BINS],
    pub histogram_negative: [usize; HISTOGRAM_BINS],
    /// Folds left out of the means (`lowNeg`).
    pub folds_excluded: usize,
    mean: Value,
    sd: Value,
    reached: Value,
    defined_in: Value,
}

/// Why a run stopped without an output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunError {
    Cancelled,
}

impl From<Cancelled> for RunError {
    fn from(_: Cancelled) -> RunError {
        RunError::Cancelled
    }
}

/// Runs the procedure of `plan`: the nested report over the outer folds, then the final head on every frame.
/// `cancel` is polled between L-BFGS iterations and fits; `progress(done, total)` after each fit.
pub fn run(input: &FitInput, plan: &Plan, cancel: &dyn Fn() -> bool, progress: &dyn Fn(usize, usize)) -> Result<Output, RunError> {
    let labels_all: Vec<bool> = input.frames.iter().map(|f| f.positive).collect();
    let data = Data { features: input.features, dim: input.dim, positive: &labels_all };
    let mut tally = Tally { fits: 0, converged: 0, line_failed: 0, max_iterations: 0, done: 0, total: plan.total_fits(), progress };
    let mut folds = Vec::with_capacity(OUTER_FOLDS);
    let mut hist_pos = [0usize; HISTOGRAM_BINS];
    let mut hist_neg = [0usize; HISTOGRAM_BINS];
    for f in 0..OUTER_FOLDS {
        if cancel() {
            return Err(RunError::Cancelled);
        }
        let side = plan.train_groups(f);
        let train: Vec<usize> = side.iter().filter_map(|&g| plan.grouping.members.get(g)).flatten().copied().collect();
        let test: Vec<usize> = (0..plan.outer.len())
            .filter(|&g| plan.outer.get(g) == Some(&f))
            .filter_map(|g| plan.grouping.members.get(g))
            .flatten()
            .copied()
            .collect();
        let lambda = if plan.small_data {
            SMALL_DATA_LAMBDA
        } else {
            let inner = plan.inner_outer.get(f).map(Vec::as_slice).unwrap_or(&[]);
            choose_lambda(&data, plan, &side, inner, cancel, &mut tally)?
        };
        let (head, info) = fit_head(&data, &train, lambda, cancel)?;
        tally.add(info);
        let z = scores(&head, &data, &test);
        let labels: Vec<bool> = test.iter().map(|&i| data.positive.get(i).copied().unwrap_or(false)).collect();
        for (zv, pos) in z.iter().zip(&labels) {
            let bin = ((sigmoid(*zv) * HISTOGRAM_BINS as f64) as usize).min(HISTOGRAM_BINS - 1);
            let target = if *pos { &mut hist_pos } else { &mut hist_neg };
            if let Some(slot) = target.get_mut(bin) {
                *slot += 1;
            }
        }
        folds.push(evaluate(&z, &labels, input.prevalence));
        tally.fit_done();
    }
    let all_groups: Vec<usize> = (0..plan.grouping.groups.len()).collect();
    let lambda = if plan.small_data { SMALL_DATA_LAMBDA } else { choose_lambda(&data, plan, &all_groups, &plan.inner_whole, cancel, &mut tally)? };
    let everything: Vec<usize> = (0..input.frames.len()).collect();
    let (head, info) = fit_head(&data, &everything, lambda, cancel)?;
    tally.add(info);
    tally.fit_done();
    let report = aggregate(folds, lambda, plan.small_data, &tally, hist_pos, hist_neg);
    Ok(Output { head, report })
}

fn aggregate(
    folds: Vec<FoldMetrics>,
    lambda: f64,
    small_data: bool,
    tally: &Tally,
    histogram_positive: [usize; HISTOGRAM_BINS],
    histogram_negative: [usize; HISTOGRAM_BINS],
) -> Report {
    let kept: Vec<&FoldMetrics> = folds.iter().filter(|f| !f.low_neg).collect();
    let aps: Vec<f64> = kept.iter().map(|f| f.ap).collect();
    let (mean_ap, sd_ap) = mean_sd(&aps);
    let weight: f64 = kept.iter().map(|f| f.positives as f64).sum();
    let mean_ap_weighted = (weight > 0.0).then(|| kept.iter().map(|f| f.positives as f64 * f.ap).sum::<f64>() / weight);
    let (mut mean, mut sd, mut reached, mut defined) = (Map::new(), Map::new(), Map::new(), Map::new());
    let opt = |v: Option<f64>| v.map_or(Value::Null, |x| json!(x));
    mean.insert("ap".into(), opt(mean_ap));
    sd.insert("ap".into(), opt(sd_ap));
    defined.insert("ap".into(), json!(kept.len()));
    mean.insert("apWeighted".into(), opt(mean_ap_weighted));

    type Pick = fn(&FoldMetrics) -> &Vec<(&'static str, Point)>;
    let precision_names = PRECISION_POINTS.map(|p| p.0);
    let floor_names = PRECISION_FLOORS.map(|p| p.0);
    let fpr_names = FPR_POINTS.map(|p| p.0);
    let groups: [(&str, Pick, &[&str]); 3] = [
        ("precisionAt", |f| &f.precision_at, &precision_names),
        ("recallAtPrecision", |f| &f.recall_at_precision, &floor_names),
        ("recallAtFpr", |f| &f.recall_at_fpr, &fpr_names),
    ];
    for (group, pick, names) in groups {
        let (mut m, mut s, mut r, mut d) = (Map::new(), Map::new(), Map::new(), Map::new());
        for name in names {
            let mut values = Vec::new();
            let mut reach = 0usize;
            for f in &kept {
                match pick(f).iter().find(|(n, _)| n == name).map(|(_, p)| *p) {
                    Some(Point::Value(v)) => {
                        values.push(v);
                        reach += 1;
                    }
                    Some(Point::NotReached) => values.push(0.0),
                    Some(Point::LowK | Point::LowN) | None => {}
                }
            }
            let (mv, sv) = mean_sd(&values);
            m.insert((*name).into(), opt(mv));
            s.insert((*name).into(), opt(sv));
            r.insert((*name).into(), json!(reach));
            d.insert((*name).into(), json!(values.len()));
        }
        mean.insert(group.into(), Value::Object(m));
        sd.insert(group.into(), Value::Object(s));
        reached.insert(group.into(), Value::Object(r));
        defined.insert(group.into(), Value::Object(d));
    }
    Report {
        lambda,
        small_data,
        mean_ap,
        mean_ap_weighted,
        fits: tally.fits,
        converged_fits: tally.converged,
        line_search_failures: tally.line_failed,
        max_iterations: tally.max_iterations,
        histogram_positive,
        histogram_negative,
        folds_excluded: folds.len() - kept.len(),
        folds,
        mean: Value::Object(mean),
        sd: Value::Object(sd),
        reached: Value::Object(reached),
        defined_in: Value::Object(defined),
    }
}

impl FoldMetrics {
    /// The fold as the spec's Appendix A shows it.
    pub fn to_json(&self) -> Value {
        let points = |v: &[(&'static str, Point)]| Value::Object(v.iter().map(|(n, p)| ((*n).to_string(), p.json())).collect());
        let mut o = Map::new();
        o.insert("R".into(), json!(self.positives));
        o.insert("negatives".into(), json!(self.negatives));
        o.insert("lowR".into(), json!(self.low_r));
        o.insert("lowNeg".into(), json!(self.low_neg));
        o.insert("ap".into(), json!(self.ap));
        o.insert("precisionAt".into(), points(&self.precision_at));
        o.insert("recallAtPrecision".into(), points(&self.recall_at_precision));
        o.insert("recallAtFpr".into(), points(&self.recall_at_fpr));
        if let Some(prev) = &self.at_prevalence {
            let m: Map<String, Value> = prev
                .iter()
                .map(|(n, v)| {
                    let value = v.map_or(Value::Null, |a| json!({"flaggedFraction": a.flagged_fraction, "precision": a.precision}));
                    ((*n).to_string(), value)
                })
                .collect();
            o.insert("atPrevalence".into(), Value::Object(m));
        }
        Value::Object(o)
    }
}

impl Report {
    /// The report's cross-validation part as JSON (the engine adds names, counts and warnings around it).
    pub fn to_json(&self) -> Value {
        json!({
            "lambda": self.lambda,
            "smallData": self.small_data,
            "folds": self.folds.iter().map(FoldMetrics::to_json).collect::<Vec<_>>(),
            "foldsExcluded": self.folds_excluded,
            "mean": self.mean,
            "sd": self.sd,
            "reached": self.reached,
            "definedIn": self.defined_in,
            "converged": {"rate": if self.fits == 0 { 0.0 } else { self.converged_fits as f64 / self.fits as f64 }, "fits": self.fits, "iterations": self.max_iterations, "lineSearchFailures": self.line_search_failures},
            "scoreHistogram": {"positive": self.histogram_positive, "negative": self.histogram_negative, "indicative": true},
        })
    }
}

#[cfg(test)]
#[path = "detector_tests.rs"]
mod tests;
