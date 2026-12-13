//! Simulated benchmark for the D-optimal fast path.
//!
//! Each case draws a synthetic M0 truth, gives both arms the same five-point
//! starting design, and lets each add three measurements: the D-optimal arm
//! picks greedily from a 13 × 3 `(T, I)` grid, the even arm takes three
//! temperatures spaced evenly across the same range at the base current. The
//! comparison metric is the Cramér–Rao standard deviation of `eg_ev`, so no
//! sampler runs and both arms are scored by the same Fisher machinery that the
//! committed `fisher_validation` test checks against the M0 posterior.
//!
//! The committed artifact records every case and every loss. Regenerate it with
//! `BGO_WRITE_D_OPTIMAL=1 cargo test -p bgo-info --test d_optimal_benchmark`
//! and review the diff before committing.

use bgo_infer::{Case, Model};
use bgo_info::{analyze_fisher, d_optimal_next, fisher_from_jacobian, DesignCandidate, Matrix};
use serde_json::{json, Value};
use std::f64::consts::TAU;
use std::fs;

/// Likelihood sigma of the committed synthetic M0 case.
const SIGMA_V: f64 = 1.253e-4;
/// Current of the starting design and of the even sweep.
const BASE_CURRENT_A: f64 = 3.0e-4;
/// Measurements each arm may add.
const ADDED: usize = 3;
/// Simulated cases in the benchmark.
const CASES: usize = 120;
/// Temperatures of the shared grid, in kelvin.
const GRID_K: [f64; 13] = [
    280.0, 290.0, 300.0, 310.0, 320.0, 330.0, 340.0, 350.0, 360.0, 370.0, 380.0, 390.0, 400.0,
];
/// Currents of the shared candidate grid, in amperes.
const GRID_A: [f64; 3] = [1.0e-4, 3.0e-4, 1.0e-3];
/// The starting sweep both arms share.
const START_K: [f64; 5] = [300.0, 320.0, 340.0, 360.0, 380.0];
/// The even sweep's three added temperatures.
const EVEN_K: [f64; 3] = [280.0, 340.0, 400.0];

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let first = self.uniform().max(f64::MIN_POSITIVE);
        let second = self.uniform();
        (-2.0 * first.ln()).sqrt() * (TAU * second).cos()
    }
}

/// One case's D-optimal picks, the even arm's fixed three points, and both
/// arms' Cramér–Rao `eg_ev` standard deviations.
struct CaseResult {
    seed: u64,
    truth: [f64; 2],
    picks: Vec<(f64, f64)>,
    d_optimal_sd_eg: f64,
    even_sweep_sd_eg: f64,
}

/// Fisher information contributed by one `(T, I)` measurement, built from the
/// same reported-parameter Jacobian the Fisher validation uses.
fn fisher_at(rows: &[(f64, f64, Vec<f64>)], temperature_k: f64, current_a: f64) -> Matrix {
    let row = rows
        .iter()
        .find(|(temperature, current, _)| {
            (*temperature - temperature_k).abs() < 1e-9 && (*current - current_a).abs() < 1e-12
        })
        .map(|(_, _, row)| row.clone())
        .expect("every design point is on the grid");
    fisher_from_jacobian(&[row], SIGMA_V).expect("single-point Fisher")
}

fn run_case(seed: u64) -> CaseResult {
    let mut rng = Lcg::new(seed);
    let truth = [
        (1.05 + 0.12 * rng.normal()).clamp(0.75, 1.35),
        (5.5 + 0.8 * rng.normal()).clamp(3.0, 8.0),
    ];

    // One Case per current, each over the whole temperature grid, so every
    // design point's sensitivity row comes from one forward model.
    let mut rows: Vec<(f64, f64, Vec<f64>)> = Vec::new();
    for current in GRID_A {
        let case = Case::new(
            Model::M0,
            GRID_K.to_vec(),
            GRID_K.iter().map(|_| 0.7).collect(),
            current,
            SIGMA_V,
        )
        .expect("valid grid case");
        let jacobian = case
            .observation_jacobian_reported(&truth)
            .expect("M0 Jacobian");
        for (temperature, row) in GRID_K.iter().zip(jacobian) {
            rows.push((*temperature, current, row));
        }
    }

    let mut base = Matrix::zeros(2, 2).expect("zero information");
    for temperature in START_K {
        base = base
            .add(&fisher_at(&rows, temperature, BASE_CURRENT_A))
            .expect("same shape");
    }

    let mut candidates = Vec::new();
    for current in GRID_A {
        for temperature in GRID_K {
            let row = rows
                .iter()
                .find(|(row_temperature, row_current, _)| {
                    (*row_temperature - temperature).abs() < 1e-9
                        && (*row_current - current).abs() < 1e-12
                })
                .map(|(_, _, row)| row.clone())
                .expect("candidate on the grid");
            candidates.push(DesignCandidate {
                temperature_k: temperature,
                current_a: current,
                jacobian_row: row,
            });
        }
    }

    let start = base.clone();
    let mut picks = Vec::with_capacity(ADDED);
    let mut remaining = candidates;
    for _ in 0..ADDED {
        let choice = d_optimal_next(&base, &remaining, SIGMA_V)
            .expect("score")
            .expect("at least one finite candidate");
        let picked = remaining.remove(choice.index);
        picks.push((picked.temperature_k, picked.current_a));
        base = base
            .add(&fisher_at(&rows, picked.temperature_k, picked.current_a))
            .expect("same shape");
    }
    let d_optimal_sd_eg = analyze_fisher(&base)
        .expect("informative design")
        .covariance
        .get(0, 0)
        .expect("eg_ev diagonal")
        .sqrt();

    // The even arm starts from the same design and takes three fixed points.
    let mut even = start;
    for temperature in EVEN_K {
        even = even
            .add(&fisher_at(&rows, temperature, BASE_CURRENT_A))
            .expect("same shape");
    }
    let even_sweep_sd_eg = analyze_fisher(&even)
        .expect("informative design")
        .covariance
        .get(0, 0)
        .expect("eg_ev diagonal")
        .sqrt();

    CaseResult {
        seed,
        truth,
        picks,
        d_optimal_sd_eg,
        even_sweep_sd_eg,
    }
}

#[test]
fn d_optimal_beats_the_even_sweep_on_simulated_m0_cases() {
    let results = (0..CASES)
        .map(|index| run_case(0x0d_0b_0e ^ index as u64))
        .collect::<Vec<_>>();
    let wins = results
        .iter()
        .filter(|result| result.d_optimal_sd_eg < result.even_sweep_sd_eg)
        .count();
    let win_rate = wins as f64 / results.len() as f64;
    let mean_ratio = results
        .iter()
        .map(|result| result.d_optimal_sd_eg / result.even_sweep_sd_eg)
        .sum::<f64>()
        / results.len() as f64;

    let cases = results
        .iter()
        .map(|result| {
            json!({
                "seed": result.seed,
                "truth": {"eg_ev": result.truth[0], "ln_b": result.truth[1]},
                "picks": result.picks.iter().map(|(temperature, current)| json!({
                    "temperature_k": temperature,
                    "current_a": current,
                })).collect::<Vec<_>>(),
                "d_optimal_sd_eg": result.d_optimal_sd_eg,
                "even_sweep_sd_eg": result.even_sweep_sd_eg,
                "win": result.d_optimal_sd_eg < result.even_sweep_sd_eg,
            })
        })
        .collect::<Vec<_>>();
    let failures = cases
        .iter()
        .filter(|case| case["win"].as_bool() == Some(false))
        .cloned()
        .collect::<Vec<_>>();
    let artifact = json!({
        "synthetic": true,
        "claim": "D-optimal design beats an even sweep",
        "baseline": "the even arm adds three evenly spaced temperatures (280, 340, 400 K) at the fixed base current, the way a lab sweep is usually run; the D-optimal arm may also change current",
        "win_definition": "Cramer-Rao standard deviation of eg_ev after adding three measurements, starting from the same five-point design and sigma",
        "sigma_v": SIGMA_V,
        "base_current_a": BASE_CURRENT_A,
        "start_temperatures_k": START_K,
        "even_sweep_temperatures_k": EVEN_K,
        "candidate_grid": {"temperatures_k": GRID_K, "currents_a": GRID_A},
        "cases": cases.len(),
        "wins": wins,
        "win_rate": win_rate,
        "mean_sd_ratio": mean_ratio,
        "failure_count": failures.len(),
        "failures": failures,
        "case_results": cases,
    });

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/references/d_optimal_benchmark.json"
    );
    let serialized = serde_json::to_string_pretty(&artifact).expect("serialize artifact");
    if std::env::var_os("BGO_WRITE_D_OPTIMAL").is_some() {
        fs::write(path, format!("{serialized}\n")).expect("write artifact");
    }

    let committed: Value = serde_json::from_str(
        &fs::read_to_string(path).expect("the committed benchmark artifact should exist"),
    )
    .expect("valid benchmark JSON");
    assert_eq!(committed["synthetic"].as_bool(), Some(true));
    assert_eq!(committed["cases"].as_u64(), Some(CASES as u64));
    assert_eq!(committed["wins"].as_u64(), Some(wins as u64));
    assert!(
        (committed["win_rate"].as_f64().expect("win rate") - win_rate).abs() < 1e-12,
        "committed win rate {:?} vs regenerated {win_rate}",
        committed["win_rate"]
    );
    assert_eq!(
        committed["failures"]
            .as_array()
            .expect("failures list")
            .len(),
        failures.len(),
        "the committed artifact must list every failure"
    );

    let committed_cases = committed["case_results"].as_array().expect("case results");
    for (case, committed_case) in cases.iter().zip(committed_cases) {
        assert_eq!(case["seed"], committed_case["seed"]);
        for field in ["d_optimal_sd_eg", "even_sweep_sd_eg"] {
            let expected = case[field].as_f64().expect("sd");
            let actual = committed_case[field].as_f64().expect("committed sd");
            assert!(
                (expected - actual).abs() <= 1e-12 * actual.abs().max(1.0),
                "seed {} {field}: committed {actual} vs regenerated {expected}",
                case["seed"]
            );
        }
        assert_eq!(case["picks"], committed_case["picks"]);
    }

    println!(
        "D-optimal wins {wins}/{CASES} ({:.1}%), mean sd ratio {mean_ratio:.4}",
        win_rate * 100.0
    );
    for failure in &failures {
        println!("failure: {failure}");
    }
    assert!(
        win_rate >= 0.8,
        "D-optimal won only {wins} of {CASES} simulated cases"
    );
    assert!(failures.is_empty() || failures.len() == CASES - wins);
}
