//! Tests of the pure detector math: grouping, folds, the L-BFGS fit, the metrics and the whole procedure, on
//! synthetic vectors only (spec 5.4 criteria 1, 2, 5, 12 and the `lcc-ml` half of 8).

use std::cell::{Cell, RefCell};

use super::*;

// ----- helpers

fn uniform(rng: &mut SplitMix64) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn gauss(rng: &mut SplitMix64) -> f64 {
    let (u1, u2) = (uniform(rng), uniform(rng));
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn unit(v: &[f64]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter().map(|x| (x / norm) as f32).collect()
}

/// Frames of bursts with the given (positives, negatives) counts; burst `g` starts 1000 s after burst `g - 1`, its
/// frames a second apart. Features: two classes 60 degrees apart in `dim`, noise sd `noise` per axis added before the
/// vector is normalised.
fn build(groups: &[(usize, usize)], dim: usize, noise: f64, seed: u64) -> (Vec<Frame>, Vec<f32>) {
    let mut rng = SplitMix64::new(seed);
    let (mut frames, mut features) = (Vec::new(), Vec::new());
    let mut id = 1u64;
    for (g, &(pos, neg)) in groups.iter().enumerate() {
        for i in 0..pos + neg {
            let positive = i < pos;
            let mut v = vec![0.0f64; dim];
            if positive {
                v[0] = 1.0;
            } else {
                v[0] = 0.5;
                v[1] = 0.75f64.sqrt();
            }
            for x in v.iter_mut() {
                *x += noise * gauss(&mut rng);
            }
            features.extend(unit(&v));
            frames.push(Frame { id, time: Some(100_000 + g as i64 * 1000 + i as i64), folder: 1, positive });
            id += 1;
        }
    }
    (frames, features)
}

fn never() -> bool {
    false
}

fn quiet(_: usize, _: usize) {}

fn input<'a>(frames: &'a [Frame], features: &'a [f32], dim: usize) -> FitInput<'a> {
    FitInput { frames, features, dim, seed: 1, prevalence: None }
}

fn frame(id: u64, time: Option<i64>, folder: u64, positive: bool) -> Frame {
    Frame { id, time, folder, positive }
}

// ----- randomness

#[test]
fn splitmix64_matches_the_published_stream() {
    let mut r = SplitMix64::new(0);
    assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
    assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
}

#[test]
fn fnv1a_reference_values() {
    assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
}

#[test]
fn below_is_in_range_and_zero_bound_is_zero() {
    let mut r = SplitMix64::new(7);
    assert_eq!(r.below(0), 0);
    for bound in [1u64, 2, 3, 10, 1 << 40, u64::MAX] {
        for _ in 0..50 {
            assert!(r.below(bound) < bound);
        }
    }
}

#[test]
fn sampling_is_distinct_deterministic_and_takes_all_on_shortfall() {
    let a = sample_indices(100, 30, 5);
    assert_eq!(a, sample_indices(100, 30, 5));
    assert_ne!(a, sample_indices(100, 30, 6));
    let mut sorted = a.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 30);
    assert!(a.iter().all(|i| *i < 100));
    let all = sample_indices(5, 50, 1);
    let mut s = all.clone();
    s.sort_unstable();
    assert_eq!(s, vec![0, 1, 2, 3, 4]);
    assert!(sample_indices(0, 3, 1).is_empty());
    assert!(sample_indices(10, 0, 1).is_empty());
}

// ----- grouping

fn dated(times: &[i64]) -> Vec<Frame> {
    times.iter().enumerate().map(|(i, t)| frame(i as u64 + 1, Some(*t), 1, i % 2 == 0)).collect()
}

#[test]
fn a_gap_of_ten_seconds_chains_and_eleven_breaks() {
    assert_eq!(group_frames(&dated(&[0, 10])).groups.len(), 1);
    assert_eq!(group_frames(&dated(&[0, 11])).groups.len(), 2);
    assert_eq!(group_frames(&dated(&[0, 9])).groups.len(), 1);
}

#[test]
fn a_chain_may_span_120_seconds_and_a_121st_starts_a_new_one() {
    let at_cap: Vec<i64> = (0..=12).map(|i| i * 10).collect();
    assert_eq!(group_frames(&dated(&at_cap)).groups.len(), 1);
    let mut over = at_cap.clone();
    over.push(121); // 1 s after the last frame, but 121 s after the first
    let g = group_frames(&dated(&over));
    assert_eq!(g.groups.len(), 2);
    assert_eq!(g.groups.iter().map(|x| x.frames).collect::<Vec<_>>(), vec![13, 1]);
}

#[test]
fn equal_timestamps_group_and_the_order_of_the_input_does_not_matter() {
    let frames = vec![frame(9, Some(50), 1, true), frame(3, Some(50), 1, false), frame(5, Some(60), 1, true), frame(1, Some(500), 1, false)];
    let g = group_frames(&frames);
    assert_eq!(g.groups.len(), 2);
    assert_eq!(g.groups[0].key, (50, 3));
    assert_eq!((g.groups[0].frames, g.groups[0].pos, g.groups[0].neg), (3, 2, 1));
    let mut reversed = frames.clone();
    reversed.reverse();
    let r = group_frames(&reversed);
    assert_eq!(r.groups, g.groups);
}

#[test]
fn undated_frames_group_by_folder_with_the_maximum_key_time() {
    let frames = vec![frame(10, None, 7, true), frame(11, None, 7, false), frame(12, None, 8, true), frame(1, Some(0), 7, false)];
    let g = group_frames(&frames);
    assert_eq!(g.undated_frames, 3);
    assert_eq!(g.groups.len(), 3);
    let undated: Vec<_> = g.groups.iter().filter(|x| x.key.0 == i64::MAX).collect();
    assert_eq!(undated.len(), 2);
    assert!(undated.iter().any(|x| x.key == (i64::MAX, 10) && x.frames == 2));
    assert!(undated.iter().any(|x| x.key == (i64::MAX, 12) && x.frames == 1));
    assert_eq!(g.group_of[0], g.group_of[1]);
    assert_ne!(g.group_of[0], g.group_of[2]);
}

#[test]
fn grouping_of_nothing_is_empty() {
    let g = group_frames(&[]);
    assert!(g.groups.is_empty() && g.group_of.is_empty() && g.members.is_empty());
}

// ----- folds

fn check_folds(groups: &[Group], k: usize, seed: u64) {
    let folds = assign_folds(groups, k, seed).expect("feasible");
    assert_eq!(folds.len(), groups.len());
    let (mut pos, mut neg) = (vec![0usize; k], vec![0usize; k]);
    for (g, f) in groups.iter().zip(&folds) {
        assert!(*f < k);
        pos[*f] += g.pos;
        neg[*f] += g.neg;
    }
    assert!(pos.iter().all(|p| *p >= 1) && neg.iter().all(|n| *n >= 1), "a fold lacks a class: pos {pos:?} neg {neg:?}");
    assert_eq!(folds, assign_folds(groups, k, seed).expect("again"), "deterministic");
}

fn mk(structure: &[(usize, usize)]) -> Vec<Group> {
    structure.iter().enumerate().map(|(i, &(pos, neg))| Group { frames: pos + neg, pos, neg, key: (i as i64 * 7, i as u64 + 1) }).collect()
}

#[test]
fn folds_hold_for_the_structures_the_review_rounds_found() {
    let cases: Vec<Vec<(usize, usize)>> = vec![
        vec![(6, 3), (1, 4), (1, 3), (6, 6), (3, 4), (3, 0)],
        vec![(100, 0), (100, 0), (100, 0), (100, 0), (1, 4), (1, 4), (1, 4), (1, 4), (1, 4)],
        vec![(3, 3), (3, 3), (3, 3), (3, 3), (12, 0), (6, 9)],
        vec![(1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)],
        vec![(1, 1), (1, 1), (1, 1), (1, 1), (1, 1)],
    ];
    for c in &cases {
        for seed in 0..5 {
            check_folds(&mk(c), OUTER_FOLDS, seed);
        }
    }
}

#[test]
fn folds_are_always_valid_over_random_legal_structures() {
    let mut rng = SplitMix64::new(99);
    for round in 0..4000 {
        let count = 5 + rng.below(30) as usize;
        let mut s: Vec<(usize, usize)> = Vec::new();
        for _ in 0..count {
            let kind = rng.below(3);
            let (a, b) = (1 + rng.below(8) as usize, 1 + rng.below(8) as usize);
            s.push(match kind {
                0 => (a, 0),
                1 => (0, b),
                _ => (a, b),
            });
        }
        let pos_groups = s.iter().filter(|g| g.0 > 0).count();
        let neg_groups = s.iter().filter(|g| g.1 > 0).count();
        // the guaranteed-feasible region: five groups of each class
        if pos_groups < 5 || neg_groups < 5 {
            continue;
        }
        let groups = mk(&s);
        check_folds(&groups, OUTER_FOLDS, round);
        // the inner 3-fold on an outer training side
        let outer = assign_folds(&groups, OUTER_FOLDS, round).expect("outer");
        for f in 0..OUTER_FOLDS {
            let side: Vec<Group> = groups.iter().zip(&outer).filter(|(_, o)| **o != f).map(|(g, _)| *g).collect();
            check_folds(&side, INNER_FOLDS, round);
        }
    }
}

#[test]
fn folds_with_too_few_groups_are_infeasible_not_a_panic() {
    assert_eq!(assign_folds(&mk(&[(1, 1), (1, 1)]), OUTER_FOLDS, 1), Err(FoldsInfeasible));
    assert_eq!(assign_folds(&[], OUTER_FOLDS, 1), Err(FoldsInfeasible));
    assert_eq!(assign_folds(&mk(&[(1, 1)]), 0, 1), Err(FoldsInfeasible));
}

#[test]
fn the_seed_only_breaks_ties() {
    let groups = mk(&[(2, 0), (2, 0), (2, 0), (2, 0), (2, 0), (0, 2), (0, 2), (0, 2), (0, 2), (0, 2)]);
    let a = assign_folds(&groups, OUTER_FOLDS, 1).expect("a");
    let b = assign_folds(&groups, OUTER_FOLDS, 2).expect("b");
    // identical sizes: every fold gets one positive and one negative group whatever the seed
    for folds in [&a, &b] {
        let mut per = [(0, 0); 5];
        for (g, f) in groups.iter().zip(folds.iter()) {
            per[*f].0 += g.pos;
            per[*f].1 += g.neg;
        }
        assert!(per.iter().all(|p| *p == (2, 2)));
    }
}

// ----- the fit

fn newton(p: &Problem, lambda: f64) -> Vec<f64> {
    let d = p.d;
    let m = d + 1;
    let mut th = vec![0.0f64; m];
    let mut g = vec![0.0f64; m];
    for _ in 0..60 {
        p.objective(&th, lambda, &mut g);
        let mut h = vec![vec![0.0f64; m]; m];
        let n = p.n() as f64;
        for ((row, &sw), _) in p.x.chunks_exact(d).zip(p.weight).zip(p.positive) {
            let mut z = th[d];
            for j in 0..d {
                z += th[j] * f64::from(row[j]);
            }
            let s = sigmoid(z);
            let c = sw * s * (1.0 - s) / n;
            let mut xe: Vec<f64> = row.iter().map(|v| f64::from(*v)).collect();
            xe.push(1.0);
            for a in 0..m {
                for b in 0..m {
                    h[a][b] += c * xe[a] * xe[b];
                }
            }
        }
        for j in 0..d {
            h[j][j] += lambda;
        }
        h[d][d] += 1e-12;
        // solve h * delta = g by Gaussian elimination with partial pivoting
        let mut a = h;
        let mut rhs = g.clone();
        for col in 0..m {
            let piv = (col..m).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs())).expect("pivot");
            a.swap(col, piv);
            rhs.swap(col, piv);
            for r in col + 1..m {
                let f = a[r][col] / a[col][col];
                for c in col..m {
                    let v = a[col][c];
                    a[r][c] -= f * v;
                }
                rhs[r] -= f * rhs[col];
            }
        }
        let mut delta = vec![0.0f64; m];
        for r in (0..m).rev() {
            let mut s = rhs[r];
            for c in r + 1..m {
                s -= a[r][c] * delta[c];
            }
            delta[r] = s / a[r][r];
        }
        for (t, dv) in th.iter_mut().zip(&delta) {
            *t -= dv;
        }
        if delta.iter().all(|v| v.abs() < 1e-13) {
            break;
        }
    }
    th
}

fn problem_data(n: usize, d: usize, seed: u64) -> (Vec<f32>, Vec<bool>, Vec<f64>) {
    let mut rng = SplitMix64::new(seed);
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..n {
        let pos = i % 3 == 0;
        for j in 0..d {
            let shift = if pos && j == 0 { 1.0 } else { 0.0 };
            x.push((gauss(&mut rng) + shift) as f32);
        }
        y.push(pos);
    }
    let p = y.iter().filter(|v| **v).count() as f64;
    let q = n as f64 - p;
    let w = y.iter().map(|v| if *v { n as f64 / (2.0 * p) } else { n as f64 / (2.0 * q) }).collect();
    (x, y, w)
}

#[test]
fn lbfgs_agrees_with_a_newton_reference_solver() {
    for (n, d, lambda, seed) in [(60, 3, 0.01, 1), (90, 4, 0.1, 2), (50, 2, 1.0, 3), (120, 5, 10.0, 4), (80, 3, 0.01, 5)] {
        let (x, y, w) = problem_data(n, d, seed);
        let p = Problem { x: &x, d, positive: &y, weight: &w };
        let reference = newton(&p, lambda);
        let (th, info) = lbfgs_with(&p, lambda, Tolerances { grad: 1e-8, rel_f: 0.0 }, &never).expect("fit");
        assert!(info.converged && !info.line_search_failed, "{info:?}");
        for (a, b) in th.iter().zip(&reference) {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "n {n} d {d} lambda {lambda}: {a} vs {b}");
        }
        // the spec's own tolerance lands close too
        let (th2, _) = lbfgs(&p, lambda, &never).expect("spec fit");
        for (a, b) in th2.iter().zip(&reference) {
            assert!((a - b).abs() <= 1e-2 * b.abs().max(1.0), "spec tolerance: {a} vs {b}");
        }
    }
}

#[test]
fn the_objective_gradient_matches_finite_differences() {
    let (x, y, w) = problem_data(40, 3, 9);
    let p = Problem { x: &x, d: 3, positive: &y, weight: &w };
    let th = vec![0.3, -0.2, 0.5, 0.1];
    let mut g = vec![0.0; 4];
    let f0 = p.objective(&th, 0.05, &mut g);
    for j in 0..4 {
        let mut t = th.clone();
        t[j] += 1e-6;
        let mut scratch = vec![0.0; 4];
        let f1 = p.objective(&t, 0.05, &mut scratch);
        assert!(((f1 - f0) / 1e-6 - g[j]).abs() < 1e-5, "component {j}");
    }
}

#[test]
fn a_constant_feature_gets_scale_one_and_no_weight() {
    let n = 40;
    let mut rng = SplitMix64::new(3);
    let mut features = Vec::new();
    let mut positive = Vec::new();
    for i in 0..n {
        let pos = i % 2 == 0;
        features.push(0.25f32); // constant
        features.push(gauss(&mut rng) as f32 + if pos { 2.0 } else { 0.0 });
        positive.push(pos);
    }
    let data = Data { features: &features, dim: 2, positive: &positive };
    let idx: Vec<usize> = (0..n).collect();
    let (head, info) = fit_head(&data, &idx, 0.1, &never).expect("fit");
    assert_eq!(head.scale[0], 1.0);
    assert!(head.weights[0].abs() < 1e-6);
    assert!(head.scale[1] > 0.5);
    assert!(info.converged);
    head.validate(2).expect("valid");
}

#[test]
fn the_scale_threshold_is_at_1e_minus_8() {
    // a column whose sd is just above and just below the threshold
    let n = 20;
    for (amp, expect_one) in [(1e-9f32, true), (1e-6f32, false)] {
        let mut features = Vec::new();
        let mut positive = Vec::new();
        for i in 0..n {
            features.push(if i % 2 == 0 { amp } else { -amp });
            positive.push(i % 4 < 2);
        }
        let data = Data { features: &features, dim: 1, positive: &positive };
        let idx: Vec<usize> = (0..n).collect();
        let (head, _) = fit_head(&data, &idx, 1.0, &never).expect("fit");
        assert_eq!(head.scale[0] == 1.0, expect_one, "amp {amp}");
    }
}

#[test]
fn a_cancel_request_stops_the_fit() {
    let (x, y, w) = problem_data(60, 3, 1);
    let p = Problem { x: &x, d: 3, positive: &y, weight: &w };
    assert_eq!(lbfgs(&p, 0.01, &|| true).err(), Some(Cancelled));
    let calls = Cell::new(0);
    let r = lbfgs_with(&p, 0.0001, Tolerances { grad: 0.0, rel_f: 0.0 }, &|| {
        calls.set(calls.get() + 1);
        calls.get() > 3
    });
    assert_eq!(r.err(), Some(Cancelled));
}

#[test]
fn separable_data_stops_at_the_iteration_cap_without_panic() {
    // perfectly separable and lambda tiny: the optimum is at infinity; the cap or a tolerance ends the fit
    let features: Vec<f32> = (0..40).map(|i| if i < 20 { -1.0 - i as f32 * 0.01 } else { 1.0 + i as f32 * 0.01 }).collect();
    let positive: Vec<bool> = (0..40).map(|i| i >= 20).collect();
    let data = Data { features: &features, dim: 1, positive: &positive };
    let idx: Vec<usize> = (0..40).collect();
    let (head, info) = fit_head(&data, &idx, 1e-4, &never).expect("fit");
    // it ended for a stated reason (a tolerance, a stuck line search, or the cap itself), and the weight grew large
    assert!(info.converged || info.line_search_failed || info.iterations == MAX_ITERATIONS, "{info:?}");
    assert!(head.weights[0].is_finite() && head.weights[0] > 1.0, "{}", head.weights[0]);
}

#[test]
fn a_head_refuses_odd_input_and_hostile_numbers() {
    let h = Head { weights: vec![1.0, 2.0], bias: 0.5, mean: vec![0.0, 0.0], scale: vec![1.0, 1.0], lambda: 1.0 };
    assert_eq!(h.score_z(&[1.0, 1.0]), Some(3.5));
    assert_eq!(h.score_z(&[1.0]), None);
    assert_eq!(h.score_z(&[f32::NAN, 0.0]), None);
    assert_eq!(h.score_z(&[f32::INFINITY, 0.0]), None);
    h.validate(2).expect("ok");
    assert!(h.validate(3).is_err());
    assert!(h.validate(0).is_err());
    assert!(h.validate(MAX_DIM + 1).is_err());
    let mut bad = h.clone();
    bad.weights[0] = f32::NAN;
    assert!(bad.validate(2).is_err());
    let mut bad = h.clone();
    bad.scale[1] = 0.0;
    assert!(bad.validate(2).is_err());
    let mut bad = h.clone();
    bad.lambda = f64::INFINITY;
    assert!(bad.validate(2).is_err());
    let mut bad = h;
    bad.mean.pop();
    assert!(bad.validate(2).is_err());
}

#[test]
fn sigmoid_saturates_at_z_of_about_36_74_but_ranking_keeps_z() {
    assert!(sigmoid(36.0) < 1.0);
    assert_eq!(sigmoid(37.0), 1.0);
    assert_eq!(sigmoid(40.0), 1.0);
    assert_eq!(sigmoid(45.0), 1.0);
    assert_eq!(sigmoid(0.0), 0.5);
    assert!(sigmoid(-800.0) >= 0.0 && sigmoid(-800.0) < 1e-300);
}

// ----- metrics

/// The metrics the long way, for a ranking without ties: `labels` best first.
struct Naive {
    labels: Vec<bool>,
}

impl Naive {
    fn r(&self) -> usize {
        self.labels.iter().filter(|l| **l).count()
    }
    fn ap(&self) -> f64 {
        let (mut tp, mut sum) = (0.0, 0.0);
        for (i, l) in self.labels.iter().enumerate() {
            if *l {
                tp += 1.0;
                sum += tp / (i as f64 + 1.0);
            }
        }
        sum / self.r() as f64
    }
    fn precision_at(&self, k: usize) -> f64 {
        self.labels.iter().take(k).filter(|l| **l).count() as f64 / k as f64
    }
    fn recall_at_precision(&self, floor: f64) -> Option<f64> {
        let (mut tp, mut best) = (0usize, None::<usize>);
        for (i, l) in self.labels.iter().enumerate() {
            tp += usize::from(*l);
            if tp > 0 && tp as f64 / (i as f64 + 1.0) >= floor - 1e-12 && best.is_none_or(|b| tp > b) {
                best = Some(tp);
            }
        }
        best.map(|t| t as f64 / self.r() as f64)
    }
    fn recall_at_fpr(&self, rate: f64) -> f64 {
        let neg = (self.labels.len() - self.r()) as f64;
        let (mut tp, mut fp, mut best) = (0usize, 0usize, 0usize);
        for l in &self.labels {
            if *l {
                tp += 1;
            } else {
                fp += 1;
            }
            if fp as f64 / neg <= rate + 1e-12 && tp > best {
                best = tp;
            }
        }
        best as f64 / self.r() as f64
    }
}

fn scored(labels: &[bool]) -> (Vec<f64>, Vec<bool>) {
    // best first, strictly decreasing scores
    ((0..labels.len()).map(|i| 1000.0 - i as f64).collect(), labels.to_vec())
}

fn value(p: &[(&'static str, Point)], name: &str) -> Point {
    p.iter().find(|(n, _)| *n == name).map(|(_, v)| *v).expect("named point")
}

#[test]
fn average_precision_by_hand() {
    // ranks of the positives: 1, 3, 5 of 5 -> (1/1 + 2/3 + 3/5) / 3
    let (z, y) = scored(&[true, false, true, false, true]);
    assert!((average_precision(&z, &y) - (1.0 + 2.0 / 3.0 + 0.6) / 3.0).abs() < 1e-12);
    let (z, y) = scored(&[true, true, false, false]);
    assert_eq!(average_precision(&z, &y), 1.0);
    let (z, y) = scored(&[false, false, true]);
    assert!((average_precision(&z, &y) - 1.0 / 3.0).abs() < 1e-12);
    assert_eq!(average_precision(&[], &[]), 0.0);
    assert_eq!(average_precision(&[1.0, 2.0], &[false, false]), 0.0);
}

#[test]
fn tied_scores_are_one_block_at_the_mid_rank_never_by_id() {
    // a two-photo tie of one positive and one negative: 0.5, whichever comes first in the input
    assert_eq!(average_precision(&[1.0, 1.0], &[true, false]), 0.5);
    assert_eq!(average_precision(&[1.0, 1.0], &[false, true]), 0.5);
    // every score equal: the prevalence, however the labels are ordered
    let labels: Vec<bool> = (0..100).map(|i| i % 10 == 0).collect();
    let z = vec![3.0; 100];
    assert!((average_precision(&z, &labels) - 0.1).abs() < 1e-12);
    let mut rev = labels.clone();
    rev.reverse();
    assert!((average_precision(&z, &rev) - 0.1).abs() < 1e-12);
    // a tie below a clean top does not disturb the top: [pos] then a tied pair (pos, neg) -> (1 + 2/3... ) by block
    let ap = average_precision(&[9.0, 5.0, 5.0], &[true, true, false]);
    // the block starts after rank 1: mid-rank 2.5, tp there 1 + 1*1.5/2 = 1.75, precision 0.7
    assert!((ap - (1.0 + 0.7) / 2.0).abs() < 1e-12, "{ap}");
}

#[test]
fn metrics_match_a_naive_reference_on_random_untied_rankings() {
    let mut rng = SplitMix64::new(4);
    for _ in 0..200 {
        let n = 40 + rng.below(160) as usize;
        let p = 0.05 + uniform(&mut rng) * 0.4;
        let mut labels: Vec<bool> = (0..n).map(|_| uniform(&mut rng) < p).collect();
        // a ranking with some signal: positives drift up
        let mut z: Vec<f64> = labels.iter().map(|l| gauss(&mut rng) + if *l { 1.0 } else { 0.0 }).collect();
        if labels.iter().all(|l| !*l) {
            labels[0] = true;
            z[0] += 1.0;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| z[b].total_cmp(&z[a]));
        let naive = Naive { labels: order.iter().map(|&i| labels[i]).collect() };
        let m = evaluate(&z, &labels, None);
        let r = naive.r();
        assert_eq!(m.positives, r);
        assert!((m.ap - naive.ap()).abs() < 1e-12);
        for (name, num, den) in PRECISION_POINTS {
            let k = (r * num).div_ceil(den);
            match value(&m.precision_at, name) {
                Point::Value(v) => assert!((v - naive.precision_at(k)).abs() < 1e-12),
                Point::LowK => assert!(k < LOW_K),
                other => panic!("{other:?}"),
            }
        }
        for (name, floor) in PRECISION_FLOORS {
            match (value(&m.recall_at_precision, name), naive.recall_at_precision(floor as f64 / 1000.0)) {
                (Point::Value(v), Some(e)) => assert!((v - e).abs() < 1e-12, "{name}"),
                (Point::NotReached, None) => {}
                (a, b) => panic!("{name}: {a:?} vs {b:?}"),
            }
        }
        let neg = n - r;
        for (name, permille) in FPR_POINTS {
            match value(&m.recall_at_fpr, name) {
                Point::Value(v) => assert!((v - naive.recall_at_fpr(permille as f64 / 1000.0)).abs() < 1e-12, "{name}"),
                Point::LowN => assert!((neg as u64) * permille < 1000),
                other => panic!("{other:?}"),
            }
        }
    }
}

#[test]
fn operating_points_by_hand() {
    // ranking best first: P P N P N N P N N N  (R = 4, 6 negatives)
    let labels = [true, true, false, true, false, false, true, false, false, false];
    let (z, y) = scored(&labels);
    let m = evaluate(&z, &y, None);
    // precision 0.5 is reached with all four positives at rank 7 (4/7 >= 0.5): recall 1
    assert_eq!(value(&m.recall_at_precision, "0.5"), Point::Value(1.0));
    // precision 0.8: best is rank 2 (2/2) -> recall 0.5; rank 4 is 3/4 < 0.8
    assert_eq!(value(&m.recall_at_precision, "0.8"), Point::Value(0.5));
    assert_eq!(value(&m.recall_at_precision, "0.9"), Point::Value(0.5));
    // 6 negatives: no FPR point resolves (6 x 100 per mille = 600 < 1000)
    assert_eq!(value(&m.recall_at_fpr, "0.1"), Point::LowN);
    // R = 4 so k = 1, 2, 4: R/4 -> k = 1 (lowK), R/2 -> 2 (lowK), R -> 4 (lowK)
    assert!(m.precision_at.iter().all(|(_, p)| *p == Point::LowK));
}

#[test]
fn a_precision_that_no_cutoff_reaches_is_not_reached_and_the_shortest_cutoff_wins_ties() {
    let (z, y) = scored(&[false, true, false, true]);
    let m = evaluate(&z, &y, None);
    assert_eq!(value(&m.recall_at_precision, "0.8"), Point::NotReached);
    assert_eq!(value(&m.recall_at_precision, "0.5"), Point::Value(1.0));
    // perfect then junk: recall 1 is reached at rank R, and the shortest such cutoff is what counts (same value)
    let (z, y) = scored(&[true, true, false, false, false]);
    assert_eq!(value(&evaluate(&z, &y, None).recall_at_precision, "0.9"), Point::Value(1.0));
}

#[test]
fn low_k_boundaries() {
    let for_r = |r: usize| {
        let mut labels = vec![true; r];
        labels.extend(std::iter::repeat_n(false, 200));
        let (z, y) = scored(&labels);
        evaluate(&z, &y, None)
    };
    for r in 13..=16 {
        assert_eq!(value(&for_r(r).precision_at, "R/4"), Point::LowK, "R {r}");
    }
    for r in 17..=20 {
        assert_eq!(value(&for_r(r).precision_at, "R/4"), Point::Value(1.0), "R {r}");
    }
    // R = 1: the three points name the same k = 1, and each is still keyed by its own name
    let m = for_r(1);
    let names: Vec<_> = m.precision_at.iter().map(|(n, _)| *n).collect();
    assert_eq!(names, vec!["R/4", "R/2", "R"]);
    assert!(m.precision_at.iter().all(|(_, p)| *p == Point::LowK));
}

#[test]
fn low_n_boundaries_use_the_integer_test() {
    let for_neg = |neg: usize| {
        let mut labels = vec![true; 30];
        labels.extend(std::iter::repeat_n(false, neg));
        let (z, y) = scored(&labels);
        evaluate(&z, &y, None)
    };
    // rate 0.01 is 10 per mille: 99 negatives x 10 = 990 < 1000, 100 x 10 = 1000
    assert_eq!(value(&for_neg(99).recall_at_fpr, "0.01"), Point::LowN);
    assert_eq!(value(&for_neg(100).recall_at_fpr, "0.01"), Point::Value(1.0));
    // rate 0.001 needs 1000 negatives
    assert_eq!(value(&for_neg(999).recall_at_fpr, "0.001"), Point::LowN);
    assert_eq!(value(&for_neg(1000).recall_at_fpr, "0.001"), Point::Value(1.0));
}

#[test]
fn recall_at_fpr_takes_the_largest_recall_within_the_rate() {
    // 100 negatives; positives at ranks 1,2 then one negative, positive, then more negatives and a late positive
    let mut labels = vec![true, true, false, true];
    labels.extend(std::iter::repeat_n(false, 95));
    labels.push(true);
    labels.extend(std::iter::repeat_n(false, 4));
    let (z, y) = scored(&labels);
    let m = evaluate(&z, &y, None);
    // 1% of 100 negatives is one false positive: 3 of 4 positives sit above the second negative
    assert_eq!(value(&m.recall_at_fpr, "0.01"), Point::Value(0.75));
    assert_eq!(value(&m.recall_at_fpr, "0.1"), Point::Value(0.75));
}

#[test]
fn at_prevalence_is_derived_from_the_achieved_tpr_and_fpr() {
    let mut labels = vec![true; 40];
    labels.extend(std::iter::repeat_n(false, 200));
    let (z, y) = scored(&labels);
    let m = evaluate(&z, &y, Some(0.05));
    let prev = m.at_prevalence.as_ref().expect("asked");
    let (_, v) = prev.iter().find(|(n, _)| *n == "0.1").expect("point");
    let v = v.expect("defined");
    // TPR 1, FPR 0: flagged = 0.05, precision 1
    assert!((v.flagged_fraction - 0.05).abs() < 1e-12);
    assert_eq!(v.precision, Some(1.0));
    // not asked, or asked out of range: nothing
    assert!(evaluate(&z, &y, None).at_prevalence.is_none());
    assert!(evaluate(&z, &y, Some(0.0)).at_prevalence.is_none());
    assert!(evaluate(&z, &y, Some(1.0)).at_prevalence.is_none());
    // flagged fraction 0 gives a null precision: TPR 0, FPR 0
    let mut bad = vec![false; 20];
    bad.extend(std::iter::repeat_n(true, 30));
    let (z, y) = scored(&bad);
    let m = evaluate(&z, &y, Some(0.5));
    let (_, v) = m.at_prevalence.as_ref().expect("asked").iter().find(|(n, _)| *n == "0.1").expect("p");
    assert_eq!(v.expect("defined").precision, None);
}

#[test]
fn low_r_and_low_neg_flags() {
    let make = |pos: usize, neg: usize| {
        let mut labels = vec![true; pos];
        labels.extend(std::iter::repeat_n(false, neg));
        let (z, y) = scored(&labels);
        evaluate(&z, &y, None)
    };
    assert!(make(4, 20).low_r && !make(5, 20).low_r);
    assert!(make(20, 9).low_neg && !make(20, 10).low_neg && !make(20, 11).low_neg);
}

#[test]
fn the_analytic_random_ap_matches_a_simulation_and_the_spec_example() {
    assert!((expected_random_ap(1, 100) - 0.0519).abs() < 1e-3);
    assert_eq!(expected_random_ap(0, 10), 0.0);
    assert_eq!(expected_random_ap(11, 10), 0.0);
    // all positive: AP 1
    assert!((expected_random_ap(10, 10) - 1.0).abs() < 1e-12);
    let mut rng = SplitMix64::new(11);
    let (r, n) = (7usize, 30usize);
    let mut total = 0.0;
    let reps = 6000;
    for _ in 0..reps {
        let order = sample_indices(n, n, rng.next_u64());
        let labels: Vec<bool> = order.iter().map(|&i| i < r).collect();
        let (z, y) = scored(&labels);
        total += average_precision(&z, &y);
    }
    assert!((total / reps as f64 - expected_random_ap(r, n)).abs() < 0.01);
}

#[test]
fn mean_and_sd_over_zero_and_one_value_are_null() {
    assert_eq!(mean_sd(&[]), (None, None));
    assert_eq!(mean_sd(&[2.0]), (Some(2.0), None));
    let (m, s) = mean_sd(&[1.0, 3.0]);
    assert_eq!(m, Some(2.0));
    assert!((s.expect("sd") - 2f64.sqrt()).abs() < 1e-12);
}

fn fold(pos: usize, neg: usize, ap: f64, precision: [Point; 3], recall: [Point; 3], fpr: [Point; 4]) -> FoldMetrics {
    FoldMetrics {
        positives: pos,
        negatives: neg,
        low_r: pos < LOW_R,
        low_neg: neg < LOW_NEG,
        ap,
        precision_at: PRECISION_POINTS.iter().zip(precision).map(|(p, v)| (p.0, v)).collect(),
        recall_at_precision: PRECISION_FLOORS.iter().zip(recall).map(|(p, v)| (p.0, v)).collect(),
        recall_at_fpr: FPR_POINTS.iter().zip(fpr).map(|(p, v)| (p.0, v)).collect(),
        at_prevalence: None,
    }
}

#[test]
fn aggregation_counts_not_reached_as_zero_and_excludes_low_points_and_low_neg_folds() {
    use Point::{LowK, LowN, NotReached, Value};
    let tally = Tally { fits: 3, converged: 3, line_failed: 0, max_iterations: 9, done: 0, total: 0, progress: &quiet };
    let folds = vec![
        fold(10, 50, 0.8, [Value(1.0), Value(0.5), Value(0.5)], [Value(1.0), Value(0.5), NotReached], [LowN, Value(1.0), Value(1.0), Value(1.0)]),
        fold(10, 50, 0.6, [LowK, Value(0.5), Value(0.5)], [NotReached, Value(0.5), NotReached], [LowN, Value(0.5), Value(1.0), Value(1.0)]),
        // too few negatives: reported but left out of every mean
        fold(10, 5, 0.1, [Value(0.0); 3], [Value(0.0); 3], [Value(0.0); 4]),
    ];
    let r = aggregate(folds, 1.0, false, &tally, [0; HISTOGRAM_BINS], [0; HISTOGRAM_BINS]);
    assert_eq!(r.folds_excluded, 1);
    assert!((r.mean_ap.expect("mean") - 0.7).abs() < 1e-12);
    let j = r.to_json();
    assert_eq!(j["mean"]["precisionAt"]["R/4"], json!(1.0)); // the LowK fold is left out, not zero
    assert_eq!(j["definedIn"]["precisionAt"]["R/4"], json!(1));
    assert_eq!(j["mean"]["recallAtPrecision"]["0.5"], json!(0.5)); // (1.0 + 0 for notReached) / 2
    assert_eq!(j["reached"]["recallAtPrecision"]["0.5"], json!(1));
    assert_eq!(j["definedIn"]["recallAtPrecision"]["0.5"], json!(2));
    assert_eq!(j["definedIn"]["recallAtFpr"]["0.001"], json!(0));
    assert_eq!(j["mean"]["recallAtFpr"]["0.001"], serde_json::Value::Null);
    assert_eq!(j["sd"]["precisionAt"]["R/4"], serde_json::Value::Null); // one defined fold
    assert!(j["sd"]["ap"].is_number());
    assert_eq!(j["foldsExcluded"], json!(1));
}

// ----- the procedure

fn plan_of(structure: &[(usize, usize)], dim: usize) -> Result<Plan, Refusal> {
    let (frames, features) = build(structure, dim, 0.1, 1);
    plan(&input(&frames, &features, dim), &Limits::default())
}

fn counts(pos_groups: usize, neg_groups: usize, frames_per: usize) -> Vec<(usize, usize)> {
    let mut v = vec![(frames_per, 0); pos_groups];
    v.extend(vec![(0, frames_per); neg_groups]);
    v
}

#[test]
fn minimums_frames_at_19_20_21_per_class() {
    // 5 groups per class: 19 frames can't be split into 5 equal groups, so vary the last group
    let make = |pos: usize, neg: usize| {
        let mut s = vec![(1, 0); 4];
        s.push((pos - 4, 0));
        s.extend(vec![(0, 1); 4]);
        s.push((0, neg - 4));
        s
    };
    assert!(matches!(plan_of(&make(19, 40), 4), Err(Refusal::TooFewExamples { positives: 19, negatives: 40 })));
    assert!(matches!(plan_of(&make(40, 19), 4), Err(Refusal::TooFewExamples { positives: 40, negatives: 19 })));
    // 20 and 21 per class pass the frame minimum; the big group then holds most positives (dominance), so use more spread
    let spread = |pos: usize, neg: usize| {
        let mut s = vec![(pos / 5, 0); 4];
        s.push((pos - 4 * (pos / 5), 0));
        s.extend(vec![(0, neg / 5); 4]);
        s.push((0, neg - 4 * (neg / 5)));
        s
    };
    assert!(plan_of(&spread(20, 20), 4).is_ok());
    assert!(plan_of(&spread(21, 21), 4).is_ok());
}

#[test]
fn minimums_groups_at_4_5_6_per_class_and_one_burst_of_twenty() {
    let s = |p: usize, n: usize| counts(p, n, 5);
    assert!(matches!(plan_of(&s(4, 8), 4), Err(Refusal::TooFewGroups { positive_groups: 4, .. })));
    assert!(matches!(plan_of(&s(8, 4), 4), Err(Refusal::TooFewGroups { negative_groups: 4, .. })));
    assert!(plan_of(&s(5, 5), 4).is_ok());
    assert!(plan_of(&s(6, 6), 4).is_ok());
    // twenty positive frames from one burst: enough frames, one group
    let mut one = vec![(20, 0)];
    one.extend(vec![(0, 5); 5]);
    assert!(matches!(plan_of(&one, 4), Err(Refusal::TooFewGroups { positive_groups: 1, negative_groups: 5 })));
}

#[test]
fn the_dominant_group_share_of_exactly_0_4_passes_and_just_above_is_refused() {
    let negatives = vec![(0, 4); 5];
    // 8 of 20 positives in one group: 5 * 8 = 40 <= 2 * 20
    let mut ok = vec![(8, 0), (3, 0), (3, 0), (3, 0), (3, 0)];
    ok.extend(negatives.clone());
    assert!(plan_of(&ok, 4).is_ok());
    // 9 of 22: 45 > 44
    let mut over = vec![(9, 0), (3, 0), (3, 0), (3, 0), (4, 0)];
    over.extend(negatives);
    match plan_of(&over, 4) {
        Err(Refusal::DominantGroup { largest: 9, positives: 22 }) => {}
        other => panic!("{other:?}"),
    }
}

#[test]
fn small_data_mode_turns_on_below_100_frames_or_15_groups() {
    let small = |p: usize, n: usize, per: usize| plan_of(&counts(p, n, per), 4).expect("plan").small_data;
    // frames: 99 / 100 / 101 per class (in 20-ish groups)
    let with_frames = |frames: usize| {
        let groups = 20usize;
        let mut s: Vec<(usize, usize)> = (0..groups).map(|g| (frames / groups + usize::from(g < frames % groups), 0)).collect();
        s.extend((0..groups).map(|g| (0, frames / groups + usize::from(g < frames % groups))));
        plan_of(&s, 4).expect("plan").small_data
    };
    assert!(with_frames(99));
    assert!(!with_frames(100));
    assert!(!with_frames(101));
    // groups: 14 / 15 / 16 per class, plenty of frames
    assert!(small(14, 14, 10));
    assert!(!small(15, 15, 10));
    assert!(!small(16, 16, 10));
    // one class small is enough
    assert!(small(20, 14, 10));
    assert_eq!(plan_of(&counts(5, 5, 5), 4).expect("p").total_fits(), 6);
    assert_eq!(plan_of(&counts(15, 15, 8), 4).expect("p").total_fits(), 114);
}

#[test]
fn caps_at_below_and_above() {
    let (frames, features) = build(&counts(6, 6, 5), 4, 0.1, 1);
    let n = frames.len();
    let at = Limits { max_frames: n, max_values: n * 4 };
    assert!(plan(&input(&frames, &features, 4), &at).is_ok());
    let below = Limits { max_frames: n - 1, max_values: n * 4 };
    assert!(matches!(plan(&input(&frames, &features, 4), &below), Err(Refusal::TooLarge { .. })));
    let below_values = Limits { max_frames: n, max_values: n * 4 - 1 };
    assert!(matches!(plan(&input(&frames, &features, 4), &below_values), Err(Refusal::TooLarge { .. })));
    let above = Limits { max_frames: n + 1, max_values: n * 4 + 1 };
    assert!(plan(&input(&frames, &features, 4), &above).is_ok());
}

#[test]
fn hostile_shapes_and_numbers_are_refusals() {
    let (frames, mut features) = build(&counts(6, 6, 5), 4, 0.1, 1);
    assert!(matches!(plan(&input(&frames, &features, 0), &Limits::default()), Err(Refusal::BadShape(_))));
    assert!(matches!(plan(&input(&frames, &features, MAX_DIM + 1), &Limits::default()), Err(Refusal::BadShape(_))));
    assert!(matches!(plan(&input(&frames, &features[..features.len() - 1], 4), &Limits::default()), Err(Refusal::BadShape(_))));
    features[3] = f32::NAN;
    assert!(matches!(plan(&input(&frames, &features, 4), &Limits::default()), Err(Refusal::NonFinite { frames: 1 })));
    features[3] = f32::INFINITY;
    assert!(matches!(plan(&input(&frames, &features, 4), &Limits::default()), Err(Refusal::NonFinite { .. })));
    assert!(matches!(plan(&input(&[], &[], 4), &Limits::default()), Err(Refusal::TooFewExamples { positives: 0, negatives: 0 })));
}

#[test]
fn shoot_days_are_counted_and_two_days_warn() {
    let day = 86_400i64;
    let build_days = |pos_days: i64| {
        let mut frames = Vec::new();
        let mut features = Vec::new();
        let mut id = 1;
        for g in 0..8 {
            for i in 0..5 {
                // positive burst g sits on day g % pos_days
                frames.push(Frame { id, time: Some((g as i64 % pos_days) * day + 1000 * g as i64 + i), folder: 1, positive: true });
                features.extend([1.0f32, 0.0, 0.0, 0.0]);
                id += 1;
            }
        }
        for g in 0..8 {
            for i in 0..5 {
                frames.push(Frame { id, time: Some(50 * day + 1000 * g as i64 + i), folder: 1, positive: false });
                features.extend([0.0f32, 1.0, 0.0, 0.0]);
                id += 1;
            }
        }
        plan(&input(&frames, &features, 4), &Limits::default()).expect("plan")
    };
    let two = build_days(2);
    assert_eq!((two.positive_days, two.negative_days), (2, 1));
    assert!(two.few_shoot_days());
    let three = build_days(3);
    assert_eq!(three.positive_days, 3);
    assert!(!three.few_shoot_days());
}

#[test]
fn undated_frames_are_counted_apart_and_group_by_folder() {
    let mut frames = Vec::new();
    let mut features = Vec::new();
    for g in 0..6u64 {
        for i in 0..4u64 {
            frames.push(Frame { id: g * 10 + i + 1, time: None, folder: g, positive: true });
            features.extend([1.0f32, 0.1 * i as f32, 0.0, 0.0]);
            frames.push(Frame { id: 1000 + g * 10 + i, time: None, folder: 100 + g, positive: false });
            features.extend([0.0f32, 1.0, 0.1 * i as f32, 0.0]);
        }
    }
    let p = plan(&input(&frames, &features, 4), &Limits::default()).expect("plan");
    assert_eq!(p.grouping.undated_frames, 48);
    assert_eq!((p.undated_positives, p.undated_negatives), (24, 24));
    assert_eq!(p.grouping.groups.len(), 12);
}

#[test]
fn round_trip_every_fold_and_every_positive_outranks_every_negative() {
    // 12 groups per class of 10 frames: small-data mode, 6 fits
    let (frames, features) = build(&counts(12, 12, 10), 4, 0.1, 21);
    let inp = input(&frames, &features, 4);
    let plan = plan(&inp, &Limits::default()).expect("plan");
    assert!(plan.small_data);
    let out = run(&inp, &plan, &never, &quiet).expect("run");
    assert_eq!(out.report.fits, 6);
    assert_eq!(out.report.folds.len(), 5);
    for (i, f) in out.report.folds.iter().enumerate() {
        assert!(f.ap >= 0.99, "fold {i}: AP {}", f.ap);
    }
    let z: Vec<f64> = frames.iter().enumerate().map(|(i, _)| out.head.score_z(&features[i * 4..i * 4 + 4]).expect("z")).collect();
    let min_pos = frames.iter().zip(&z).filter(|(f, _)| f.positive).map(|(_, z)| *z).fold(f64::INFINITY, f64::min);
    let max_neg = frames.iter().zip(&z).filter(|(f, _)| !f.positive).map(|(_, z)| *z).fold(f64::NEG_INFINITY, f64::max);
    assert!(min_pos > max_neg, "{min_pos} vs {max_neg}");
    assert_eq!(out.head.lambda, SMALL_DATA_LAMBDA);
}

#[test]
fn round_trip_with_the_inner_lambda_search() {
    // 16 groups per class of 8 frames: 128 per class, not small-data: 114 fits
    let (frames, features) = build(&counts(16, 16, 8), 4, 0.1, 22);
    let inp = input(&frames, &features, 4);
    let plan = plan(&inp, &Limits::default()).expect("plan");
    assert!(!plan.small_data);
    let out = run(&inp, &plan, &never, &quiet).expect("run");
    assert_eq!(out.report.fits, 114);
    assert!(LAMBDAS.contains(&out.head.lambda));
    for f in &out.report.folds {
        assert!(f.ap >= 0.99, "AP {}", f.ap);
    }
}

#[test]
fn the_same_inputs_and_seed_give_the_same_folds_weights_and_ranking() {
    let (frames, features) = build(&counts(16, 16, 8), 6, 0.2, 5);
    let inp = FitInput { seed: 42, ..input(&frames, &features, 6) };
    let (p1, p2) = (plan(&inp, &Limits::default()).expect("p1"), plan(&inp, &Limits::default()).expect("p2"));
    assert_eq!(p1.outer, p2.outer);
    assert_eq!(p1.inner_outer, p2.inner_outer);
    let (a, b) = (run(&inp, &p1, &never, &quiet).expect("a"), run(&inp, &p2, &never, &quiet).expect("b"));
    for (x, y) in a.head.weights.iter().zip(&b.head.weights) {
        assert!((f64::from(*x) - f64::from(*y)).abs() < 1e-9);
    }
    assert_eq!(a.head, b.head);
    assert_eq!(a.report.to_json(), b.report.to_json());
    let rank = |h: &Head| {
        let mut idx: Vec<usize> = (0..frames.len()).collect();
        let z: Vec<f64> = (0..frames.len()).map(|i| h.score_z(&features[i * 6..(i + 1) * 6]).expect("z")).collect();
        idx.sort_by(|&x, &y| z[y].total_cmp(&z[x]).then(frames[x].id.cmp(&frames[y].id)));
        idx
    };
    assert_eq!(rank(&a.head), rank(&b.head));
}

#[test]
fn progress_counts_every_fit_and_ends_at_the_total() {
    for (structure, total) in [(counts(6, 6, 5), 6usize), (counts(16, 16, 8), 114)] {
        let (frames, features) = build(&structure, 4, 0.1, 3);
        let inp = input(&frames, &features, 4);
        let pl = plan(&inp, &Limits::default()).expect("plan");
        assert_eq!(pl.total_fits(), total);
        let seen = RefCell::new(Vec::new());
        run(&inp, &pl, &never, &|done, t| seen.borrow_mut().push((done, t))).expect("run");
        let seen = seen.into_inner();
        assert_eq!(seen.len(), total);
        assert_eq!(seen.last(), Some(&(total, total)));
        assert!(seen.windows(2).all(|w| w[1].0 == w[0].0 + 1));
    }
}

#[test]
fn a_cancel_between_fits_and_inside_a_fit_stops_the_run() {
    let (frames, features) = build(&counts(16, 16, 8), 4, 0.1, 3);
    let inp = input(&frames, &features, 4);
    let pl = plan(&inp, &Limits::default()).expect("plan");
    assert_eq!(run(&inp, &pl, &|| true, &quiet).err(), Some(RunError::Cancelled));
    let polls = Cell::new(0);
    let r = run(
        &inp,
        &pl,
        &|| {
            polls.set(polls.get() + 1);
            polls.get() > 40
        },
        &quiet,
    );
    assert_eq!(r.err(), Some(RunError::Cancelled));
    assert!(polls.get() > 40);
}

#[test]
fn shares_and_the_lambda_dominated_warning() {
    // evenly spread positives: no warning
    let even = plan_of(&counts(16, 16, 8), 4).expect("plan");
    assert!(!even.lambda_dominated);
    assert!(even.max_inner_side_share <= 0.5);
    assert!((even.dominant_group_share - 8.0 / 128.0).abs() < 1e-12);
    assert!((even.dominant_negative_group_share - 8.0 / 128.0).abs() < 1e-12);
    // one group at the 0.4 cap (100 of 250 positives): it holds more than half of some inner training side
    let p = plan_of(&skew_structure(), 4).expect("plan");
    assert!((p.dominant_group_share - 0.4).abs() < 1e-12);
    assert!(p.max_training_side_share > p.dominant_group_share, "a side without the other groups holds a larger share");
    assert!(p.max_inner_side_share > 0.5);
    assert!(p.lambda_dominated);
}

fn skew_structure() -> Vec<(usize, usize)> {
    let mut s = vec![(100, 0)];
    s.extend(vec![(10, 0); 15]);
    s.extend(vec![(0, 8); 16]);
    s
}

#[test]
fn lambda_dominated_is_over_a_half_not_at_a_half() {
    let mut p = plan_of(&counts(16, 16, 8), 4).expect("plan");
    // two groups, one holding exactly half of the side's positives: not dominated
    p.grouping.groups = mk(&[(5, 0), (5, 0), (0, 5)]);
    p.lambda_dominated = false;
    p.note_inner_shares(&[0, 1], &[0, 1]);
    // held-out fold 2 trains on both groups: 5 of 10 = exactly a half
    // held-out fold 0 trains on group 1 only: 5 of 5 = the whole side
    assert!(p.lambda_dominated, "a side with one group is dominated");
    p.lambda_dominated = false;
    p.max_inner_side_share = 0.0;
    p.grouping.groups = mk(&[(5, 0), (5, 0), (5, 0)]);
    p.note_inner_shares(&[0, 1, 2], &[0, 1, 2]);
    // every inner training side holds two groups of five: exactly 0.5, not over it
    assert!(!p.lambda_dominated);
    assert!((p.max_inner_side_share - 0.5).abs() < 1e-12);
}

#[test]
fn group_level_permuted_labels_score_like_a_random_ranking() {
    // pure-noise features at dimension 512 with the class assigned per burst at random: nothing to learn
    let dim = 512;
    let seeds = 20u64;
    let mut diffs = Vec::new();
    for seed in 0..seeds {
        let mut rng = SplitMix64::new(1000 + seed);
        let mut structure = Vec::new();
        for g in 0..16 {
            // group-level permutation: 8 of 16 bursts positive
            structure.push(if g < 8 { (3, 0) } else { (0, 3) });
        }
        let mut order = sample_indices(16, 16, rng.next_u64());
        let shuffled: Vec<(usize, usize)> = order.drain(..).map(|i| structure[i]).collect();
        let (frames, _) = build(&shuffled, 2, 0.1, seed);
        let mut features = Vec::new();
        for _ in 0..frames.len() {
            let v: Vec<f64> = (0..dim).map(|_| gauss(&mut rng)).collect();
            features.extend(unit(&v));
        }
        let inp = FitInput { seed, ..input(&frames, &features, dim) };
        let Ok(pl) = plan(&inp, &Limits::default()) else { continue };
        let out = run(&inp, &pl, &never, &quiet).expect("run");
        let n = out.report.folds.len() as f64;
        let observed = out.report.folds.iter().map(|f| f.ap).sum::<f64>() / n;
        let expected = out.report.folds.iter().map(|f| expected_random_ap(f.positives, f.positives + f.negatives)).sum::<f64>() / n;
        diffs.push(observed - expected);
    }
    assert!(diffs.len() >= 15, "enough seeds fit the minimums: {}", diffs.len());
    let (mean, sd) = mean_sd(&diffs);
    let se = sd.expect("sd") / (diffs.len() as f64).sqrt();
    assert!(mean.expect("mean").abs() <= 3.0 * se, "mean difference {mean:?} (3 se = {})", 3.0 * se);
}

#[test]
fn group_level_permuted_labels_score_like_a_random_ranking_with_the_full_lambda_search() {
    // the same null as above, but with 16 bursts of 7 per class: 112 frames and 16 groups per class, so the plan is not
    // "small data" and every outer fold picks its lambda by the inner search
    let dim = 32;
    let mut diffs = Vec::new();
    for seed in 0..16u64 {
        let mut rng = SplitMix64::new(5000 + seed);
        let structure: Vec<(usize, usize)> = (0..32).map(|g| if g < 16 { (7, 0) } else { (0, 7) }).collect();
        let shuffled: Vec<(usize, usize)> = sample_indices(32, 32, rng.next_u64()).into_iter().map(|i| structure[i]).collect();
        let (frames, _) = build(&shuffled, 2, 0.1, seed);
        let mut features = Vec::new();
        for _ in 0..frames.len() {
            let v: Vec<f64> = (0..dim).map(|_| gauss(&mut rng)).collect();
            features.extend(unit(&v));
        }
        let inp = FitInput { seed, ..input(&frames, &features, dim) };
        let pl = plan(&inp, &Limits::default()).expect("the minimums hold");
        assert!(!pl.small_data, "the inner search must run");
        assert_eq!(pl.total_fits(), 114);
        let out = run(&inp, &pl, &never, &quiet).expect("run");
        let n = out.report.folds.len() as f64;
        let observed = out.report.folds.iter().map(|f| f.ap).sum::<f64>() / n;
        let expected = out.report.folds.iter().map(|f| expected_random_ap(f.positives, f.positives + f.negatives)).sum::<f64>() / n;
        diffs.push(observed - expected);
    }
    let (mean, sd) = mean_sd(&diffs);
    let se = sd.expect("sd") / (diffs.len() as f64).sqrt();
    assert!(mean.expect("mean").abs() <= 3.0 * se, "mean difference {mean:?} (3 se = {})", 3.0 * se);
}

/// Not a pass/fail test: prints how long the Rust fit takes (spec 7, S1: "record the fit time"). Run with
/// `cargo test -p lcc-ml --release measure_fit_time -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_fit_time() {
    for (groups, per, dim) in [(60usize, 25usize, 512usize), (120, 45, 512)] {
        let (frames, features) = build(&counts(groups, groups, per), dim, 0.5, 8);
        let inp = input(&frames, &features, dim);
        let pl = plan(&inp, &Limits::default()).expect("plan");
        let started = std::time::Instant::now();
        let out = run(&inp, &pl, &never, &quiet).expect("run");
        let total = started.elapsed();
        println!(
            "{} frames x {dim}: {} fits in {:.2} s = {:.1} ms per fit (max iterations {}, converged {}/{}, mean AP {:?})",
            frames.len(),
            out.report.fits,
            total.as_secs_f64(),
            total.as_secs_f64() * 1000.0 / out.report.fits as f64,
            out.report.max_iterations,
            out.report.converged_fits,
            out.report.fits,
            out.report.mean_ap
        );
    }
}

#[test]
fn a_tie_in_the_lambda_search_goes_to_the_larger_lambda() {
    // exactly separable and noiseless: every lambda ranks every inner test fold perfectly (AP exactly 1), so the six
    // candidates tie and the rule picks the largest
    let (frames, features) = build(&counts(16, 16, 8), 4, 0.0, 9);
    let inp = input(&frames, &features, 4);
    let pl = plan(&inp, &Limits::default()).expect("plan");
    let out = run(&inp, &pl, &never, &quiet).expect("run");
    assert_eq!(out.head.lambda, 10.0);
    assert_eq!(out.report.lambda, 10.0);
}

// ----- the weights and the standardiser (spec 4.8)

#[test]
fn class_weights_are_inverse_frequency_with_half_the_weight_each() {
    assert_eq!(balanced_weights(30, 10), (40.0 / 60.0, 40.0 / 20.0));
    assert_eq!(balanced_weights(10, 30), (2.0, 2.0 / 3.0));
    // equal classes: all ones; a class that is absent leaves both at 1
    assert_eq!(balanced_weights(20, 20), (1.0, 1.0));
    assert_eq!(balanced_weights(0, 20), (1.0, 1.0));
    assert_eq!(balanced_weights(20, 0), (1.0, 1.0));
    // each class carries half of the total weight, and the weights average 1
    let (wp, wn) = balanced_weights(7, 93);
    assert!((wp * 7.0 - 50.0).abs() < 1e-12 && (wn * 93.0 - 50.0).abs() < 1e-12);
}

#[test]
fn unequal_classes_fit_a_balanced_head_not_an_unweighted_one() {
    // every row is the same constant, so after standardising there is nothing to separate by: only the bias moves,
    // to where the weighted classes balance. Balanced weights put it at 0 (the score of a coin) however the counts
    // fall; unweighted logistic regression would sit at ln(30/10) for 30 positives and 10 negatives.
    for (pos, neg) in [(30usize, 10usize), (10, 30), (25, 25)] {
        let n = pos + neg;
        let features = vec![0.5f32; n];
        let positive: Vec<bool> = (0..n).map(|i| i < pos).collect();
        let data = Data { features: &features, dim: 1, positive: &positive };
        let idx: Vec<usize> = (0..n).collect();
        let (head, info) = fit_head(&data, &idx, 1.0, &never).expect("fit");
        assert!(info.converged, "{info:?}");
        assert!(
            head.bias.abs() < 1e-3,
            "{pos}/{neg}: bias {} is not the balanced 0 (unweighted would be {})",
            head.bias,
            (pos as f64 / neg as f64).ln()
        );
    }
    // and on separable-ish data the unequal fit differs from a unit-weight fit of the same rows
    let (x, y, _) = problem_data(40, 3, 21);
    let skewed: Vec<bool> = y.iter().enumerate().map(|(i, p)| *p && i % 4 == 0).collect();
    let balanced = balanced_weights(skewed.iter().filter(|p| **p).count(), skewed.iter().filter(|p| !**p).count());
    assert!(balanced.0 > 1.5 && balanced.1 < 1.0, "{balanced:?}");
    let w_bal: Vec<f64> = skewed.iter().map(|p| if *p { balanced.0 } else { balanced.1 }).collect();
    let w_one = vec![1.0; skewed.len()];
    let (a, _) = lbfgs(&Problem { x: &x, d: 3, positive: &skewed, weight: &w_bal }, 0.1, &never).expect("fit");
    let (b, _) = lbfgs(&Problem { x: &x, d: 3, positive: &skewed, weight: &w_one }, 0.1, &never).expect("fit");
    assert!(a.iter().zip(&b).any(|(p, q)| (p - q).abs() > 0.05), "{a:?} vs {b:?}");
}

#[test]
fn the_standardiser_uses_the_training_rows_only() {
    // rows 0..20 are the training side (values around 1); rows 20..40 are wild and must not touch mean or scale
    let mut features = Vec::new();
    let mut positive = Vec::new();
    for i in 0..40usize {
        let v = if i < 20 { 1.0 + (i % 5) as f32 * 0.5 } else { 1000.0 + i as f32 };
        features.push(v);
        positive.push(i % 2 == 0);
    }
    let data = Data { features: &features, dim: 1, positive: &positive };
    let idx: Vec<usize> = (0..20).collect();
    let (head, _) = fit_head(&data, &idx, 1.0, &never).expect("fit");
    let train: Vec<f64> = features[..20].iter().map(|v| f64::from(*v)).collect();
    let mean = train.iter().sum::<f64>() / 20.0;
    let sd = (train.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 20.0).sqrt();
    assert!((f64::from(head.mean[0]) - mean).abs() < 1e-6, "mean {} vs {mean}", head.mean[0]);
    assert!((f64::from(head.scale[0]) - sd).abs() < 1e-6, "scale {} vs population sd {sd}", head.scale[0]);
    // the order of `idx` does not matter either
    let reversed: Vec<usize> = (0..20).rev().collect();
    let (again, _) = fit_head(&data, &reversed, 1.0, &never).expect("fit");
    assert!((again.mean[0] - head.mean[0]).abs() < 1e-6 && (again.scale[0] - head.scale[0]).abs() < 1e-6);
}

#[test]
fn the_scale_floor_just_below_at_and_above_1e_minus_8() {
    assert_eq!(scale_of(0.0), 1.0);
    assert_eq!(scale_of(MIN_SCALE * (1.0 - 1e-9)), 1.0, "just below: a constant column");
    assert_eq!(scale_of(MIN_SCALE), MIN_SCALE as f32, "at the floor the sd is kept (`<` is the contract)");
    assert_eq!(scale_of(MIN_SCALE * (1.0 + 1e-9)), (MIN_SCALE * (1.0 + 1e-9)) as f32, "just above");
    assert_eq!(scale_of(0.25), 0.25);
}

// ----- ties in the operating points (cutoffs fall between blocks, never inside one)

#[test]
fn the_precision_at_k_is_linear_inside_a_block_of_ties() {
    // blocks (items, positives): one positive, then four tied holding two positives, then five negatives
    let bl = [(1usize, 1usize), (4, 2), (5, 0)];
    assert_eq!(tp_at(&bl, 1), 1.0);
    assert_eq!(tp_at(&bl, 2), 1.5);
    assert_eq!(tp_at(&bl, 3), 2.0);
    assert_eq!(tp_at(&bl, 5), 3.0, "the end of the block is exact");
    assert_eq!(tp_at(&bl, 6), 3.0);
    assert_eq!(tp_at(&bl, 99), 3.0, "past the end: every positive");
    // through evaluate: R = 3, so precision at R is at k = 3 over a tie: 2 of 3
    let z = [9.0, 5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let y = [true, true, false, true, false, false, false, false, false, false];
    let m = evaluate(&z, &y, None);
    assert_eq!(value(&m.precision_at, "R"), Point::LowK, "k = 3 is below LOW_K");
    // R = 12 so k = 12: a clean top of 6, a tied block of 12 holding 6 positives, then negatives
    let mut z = vec![50.0; 6];
    z.extend(vec![10.0; 12]);
    z.extend((0..20).map(|i| 1.0 - i as f64 * 0.01));
    let mut y = vec![true; 6];
    y.extend((0..12).map(|i| i < 6));
    y.extend(vec![false; 20]);
    let m = evaluate(&z, &y, None);
    // k = 12: the 6 sure positives plus half of the 6 in the 12-block-prefix of 6 items: 3 -> 9 of 12
    assert_eq!(value(&m.precision_at, "R"), Point::Value(0.75));
}

#[test]
fn a_tie_is_never_cut_inside_for_recall_at_precision() {
    // a positive and a negative tied at the top, then a positive: cutoffs are after 2 and after 3 items
    let z = [3.0, 3.0, 2.0];
    for y in [[true, false, true], [false, true, true]] {
        let m = evaluate(&z, &y, None);
        // precision 0.5 is met after the block (1 of 2): recall counts that, and 2 of 3 after the next
        assert_eq!(value(&m.recall_at_precision, "0.5"), Point::Value(1.0));
        // 0.8 is met nowhere: cutting the tie by position would have said recall 0.5 for the first order
        assert_eq!(value(&m.recall_at_precision, "0.8"), Point::NotReached, "{y:?}");
    }
    // untied, the first order does reach 0.8 at rank 1 (that is what the tie rule prevents)
    let (z, y) = scored(&[true, false, true]);
    assert_eq!(value(&evaluate(&z, &y, None).recall_at_precision, "0.8"), Point::Value(0.5));
}

#[test]
fn a_tie_is_never_cut_inside_for_recall_at_fpr() {
    // 100 negatives, so 0.01 allows one false positive. Twenty positives, then a block of one positive and two
    // negatives tied, then 98 negatives. Cutting the tie by position (negative, positive, negative) would let the
    // positive in at one false positive; the block as a whole costs two, so it is out.
    let mut z: Vec<f64> = (0..20).map(|i| 1000.0 - i as f64).collect();
    let mut y = vec![true; 20];
    z.extend([500.0; 3]);
    y.extend([false, true, false]);
    z.extend((0..98).map(|i| 100.0 - i as f64));
    y.extend(vec![false; 98]);
    let m = evaluate(&z, &y, None);
    assert_eq!(m.negatives, 100);
    assert_eq!(value(&m.recall_at_fpr, "0.01"), Point::Value(20.0 / 21.0));
    // at 0.1 (ten false positives) the block fits
    assert_eq!(value(&m.recall_at_fpr, "0.1"), Point::Value(1.0));
}

#[test]
fn low_k_at_r_over_2_and_at_r() {
    let for_r = |r: usize| {
        let mut labels = vec![true; r];
        labels.extend(std::iter::repeat_n(false, 200));
        let (z, y) = scored(&labels);
        evaluate(&z, &y, None)
    };
    // R/2 is k = ceil(R/2): below 5 up to R = 8, a number from R = 9
    for r in 5..=8 {
        assert_eq!(value(&for_r(r).precision_at, "R/2"), Point::LowK, "R {r}");
    }
    for r in 9..=12 {
        assert_eq!(value(&for_r(r).precision_at, "R/2"), Point::Value(1.0), "R {r}");
    }
    // R is k = R: LowK up to R = 4, a number from R = 5
    for r in 1..=4 {
        assert_eq!(value(&for_r(r).precision_at, "R"), Point::LowK, "R {r}");
    }
    for r in 5..=8 {
        assert_eq!(value(&for_r(r).precision_at, "R"), Point::Value(1.0), "R {r}");
    }
}

#[test]
fn the_at_prevalence_figures_use_a_nonzero_false_positive_rate() {
    // R = 20 and 100 negatives: five negatives, ten positives, ninety-five negatives, then the other ten positives.
    // At a false-positive rate of 0.1 the best cutoff holds 10 of the 20 positives and is first reached after five
    // false positives: tpr 0.5, fpr 0.05 (the rate it achieves, not the 0.1 it was allowed).
    let mut labels = vec![false; 5];
    labels.extend(vec![true; 10]);
    labels.extend(vec![false; 95]);
    labels.extend(vec![true; 10]);
    let (z, y) = scored(&labels);
    let m = evaluate(&z, &y, Some(0.05));
    let (_, v) = m.at_prevalence.as_ref().expect("asked").iter().find(|(n, _)| *n == "0.1").expect("point");
    let v = v.expect("defined");
    let flagged = 0.5 * 0.05 + 0.05 * 0.95;
    assert!((v.flagged_fraction - flagged).abs() < 1e-12, "{}", v.flagged_fraction);
    assert!((v.precision.expect("flagged some") - 0.5 * 0.05 / flagged).abs() < 1e-12);
    assert_eq!(value(&m.recall_at_fpr, "0.1"), Point::Value(0.5));
}

#[test]
fn nothing_in_the_public_math_panics_on_zero_width_or_nan_input() {
    // a zero-width problem has no rows; the objective is the bare penalty and does not panic
    let p = Problem { x: &[], d: 0, positive: &[], weight: &[] };
    let mut g = vec![0.0; 1];
    assert!(p.objective(&[0.0], 1.0, &mut g).is_finite());
    // ties and NaN scores sort without a panic (a NaN is its own block)
    let z = [1.0, f64::NAN, 1.0, f64::NAN, 0.5];
    let y = [true, false, false, true, true];
    let m = evaluate(&z, &y, None);
    assert!(m.ap.is_finite());
    assert_eq!(average_precision(&z, &y), m.ap);
    // a head of no columns scores its bias, a NaN row scores nothing
    let empty = Head { weights: vec![], bias: 0.5, mean: vec![], scale: vec![], lambda: 1.0 };
    assert_eq!(empty.score_z(&[]), Some(0.5));
    assert!(fit_head(&Data { features: &[], dim: 0, positive: &[] }, &[], 1.0, &never).is_ok());
}
