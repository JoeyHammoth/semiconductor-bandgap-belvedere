//! Reference artifact for the nested-Monte-Carlo expected information gain.
//!
//! The model is the linearised M0 forward model at the reported parameters, the
//! same Jacobian rows the D-optimal benchmark uses. The belief is the posterior
//! covariance after the shared five-point start design, so every candidate is
//! scored by what it adds to what the five-point sweep already knows rather than
//! by what a first measurement would tell a wide prior.
//!
//! The estimator is checked against the analytic mutual information of the same
//! linear-Gaussian model, candidate by candidate, within two Monte Carlo standard
//! errors. The artifact also records the gap the estimator would have had if the
//! inner draws came from the wide prior instead of the narrowed belief, which is
//! the reason the recommender passes the belief rather than the prior.
//!
//! Regenerate with
//! `BGO_WRITE_EIG=1 cargo test -p bgo-info --test eig_benchmark`
//! and review the diff before committing.

use bgo_infer::{Case, Model};
use bgo_info::{
    analytic_eig_bits, analyze_fisher, nested_eig, DesignCandidate, EigSettings, GaussianBelief,
    Matrix,
};
use serde_json::{json, Value};
use std::fs;
use std::time::Instant;

/// Likelihood sigma of the committed synthetic M0 case.
const SIGMA_V: f64 = 1.253e-4;
/// Current of the shared start design.
const BASE_CURRENT_A: f64 = 3.0e-4;
/// Temperatures of the candidate grid, in kelvin. Four points times three
/// currents is the "small candidate grid" design 3.14 asks for, and it keeps the
/// nested estimator's 12 grid evaluations affordable in a test.
const GRID_K: [f64; 4] = [280.0, 300.0, 340.0, 400.0];
/// Temperatures the forward model is evaluated at: the candidates plus the start
/// design's 320, 360 and 380 K points, which condition the belief.
const ROW_K: [f64; 7] = [280.0, 300.0, 320.0, 340.0, 360.0, 380.0, 400.0];
/// Currents of the shared candidate grid, in amperes.
const GRID_A: [f64; 3] = [1.0e-4, 3.0e-4, 1.0e-3];
/// The five-point design the belief is conditioned on.
const START_K: [f64; 5] = [300.0, 320.0, 340.0, 360.0, 380.0];
/// Nominal reported parameters the Jacobian is evaluated at.
const NOMINAL: [f64; 2] = [1.05, 5.5];
/// Settings of the committed run.
const SETTINGS: EigSettings = EigSettings {
    outer: 256,
    inner: 4,
    inner_prior: 1024,
    seed: 0x0e16_0e16,
};
/// One representative candidate for the wide-prior diagnostic: the centre of the
/// grid at the base current.
const WIDE_PRIOR_PROBE: (f64, f64) = (340.0, 3.0e-4);

/// Sensitivity rows for every `(T, I)` on the grid, from one forward model per
/// current.
fn grid_rows() -> Vec<(f64, f64, Vec<f64>)> {
    let mut rows = Vec::new();
    for current in GRID_A {
        let case = Case::new(
            Model::M0,
            ROW_K.to_vec(),
            ROW_K.iter().map(|_| 0.7).collect(),
            current,
            SIGMA_V,
        )
        .expect("valid grid case");
        let jacobian = case
            .observation_jacobian_reported(&NOMINAL)
            .expect("M0 Jacobian");
        for (temperature, row) in ROW_K.iter().zip(jacobian) {
            rows.push((*temperature, current, row));
        }
    }
    rows
}

fn row_at(rows: &[(f64, f64, Vec<f64>)], temperature_k: f64, current_a: f64) -> Vec<f64> {
    rows.iter()
        .find(|(temperature, current, _)| {
            (*temperature - temperature_k).abs() < 1e-9 && (*current - current_a).abs() < 1e-12
        })
        .map(|(_, _, row)| row.clone())
        .expect("every design point is on the grid")
}

fn fisher_at(rows: &[(f64, f64, Vec<f64>)], temperature_k: f64, current_a: f64) -> Matrix {
    let row = row_at(rows, temperature_k, current_a);
    bgo_info::fisher_from_jacobian(&[row], SIGMA_V).expect("single-point Fisher")
}

#[test]
fn the_nested_estimator_reproduces_the_analytic_information_gain() {
    let rows = grid_rows();
    let mut base = Matrix::zeros(2, 2).expect("zero information");
    for temperature in START_K {
        base = base
            .add(&fisher_at(&rows, temperature, BASE_CURRENT_A))
            .expect("same shape");
    }
    let covariance = analyze_fisher(&base)
        .expect("the start design is informative")
        .covariance;
    let belief =
        GaussianBelief::new(NOMINAL.to_vec(), covariance.clone()).expect("posterior belief");

    let mut candidates = Vec::with_capacity(GRID_K.len() * GRID_A.len());
    for current in GRID_A {
        for temperature in GRID_K {
            candidates.push(DesignCandidate {
                temperature_k: temperature,
                current_a: current,
                jacobian_row: row_at(&rows, temperature, current),
            });
        }
    }
    let measured = START_K
        .iter()
        .map(|temperature| (*temperature, BASE_CURRENT_A))
        .collect::<Vec<_>>();

    let started = Instant::now();
    let grid =
        nested_eig(&belief, &measured, &candidates, SIGMA_V, &SETTINGS).expect("nested EIG grid");
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;

    let entries = grid
        .estimates
        .iter()
        .map(|estimate| {
            let analytic = analytic_eig_bits(&belief, &candidates[estimate.index], SIGMA_V)
                .expect("analytic EIG");
            let difference = estimate.bits - analytic;
            json!({
                "temperature_k": estimate.temperature_k,
                "current_a": estimate.current_a,
                "bits": estimate.bits,
                "standard_error_bits": estimate.standard_error_bits,
                "analytic_bits": analytic,
                "difference_bits": difference,
                "duplicate": estimate.duplicate,
                "within_two_standard_errors": estimate.duplicate
                    || difference.abs() <= 2.0 * estimate.standard_error_bits,
            })
        })
        .collect::<Vec<_>>();

    let outside = entries
        .iter()
        .filter(|entry| entry["within_two_standard_errors"].as_bool() == Some(false))
        .cloned()
        .collect::<Vec<_>>();
    let duplicates = entries
        .iter()
        .filter(|entry| entry["duplicate"].as_bool() == Some(true))
        .count();
    let max_gap = entries
        .iter()
        .filter(|entry| entry["duplicate"].as_bool() == Some(false))
        .map(|entry| entry["difference_bits"].as_f64().expect("difference").abs())
        .fold(0.0_f64, f64::max);
    let widest_se = entries
        .iter()
        .map(|entry| {
            entry["standard_error_bits"]
                .as_f64()
                .expect("standard error")
        })
        .fold(0.0_f64, f64::max);

    // The same candidate scored against the wide prior, which is what the
    // recommender would have used if it ignored the five-point design. The gap is
    // recorded, not asserted: it is the measured reason the belief is passed in.
    let wide_prior = GaussianBelief::diagonal(NOMINAL.to_vec(), vec![0.12 * 0.12, 0.8 * 0.8])
        .expect("wide prior");
    let probe = candidates
        .iter()
        .find(|candidate| {
            (candidate.temperature_k - WIDE_PRIOR_PROBE.0).abs() < 1e-9
                && (candidate.current_a - WIDE_PRIOR_PROBE.1).abs() < 1e-12
        })
        .expect("the probe is on the grid");
    let wide = nested_eig(
        &wide_prior,
        &[],
        std::slice::from_ref(probe),
        SIGMA_V,
        &SETTINGS,
    )
    .expect("wide-prior EIG");
    let wide_gap = wide.estimates[0].bits
        - analytic_eig_bits(&wide_prior, probe, SIGMA_V).expect("analytic EIG");

    let artifact = json!({
        "synthetic": true,
        "claim": "nested-Monte-Carlo expected information gain matches the analytic mutual information of the same linear-Gaussian model",
        "units": "bits",
        "model": "linearised M0 at the reported parameters; the belief is the posterior covariance after the shared five-point start design",
        "estimator": "nested Monte Carlo: outer parameter draws from the belief, inner observations per state, marginal from an independent set of belief draws, common random numbers across candidates",
        "sigma_v": SIGMA_V,
        "base_current_a": BASE_CURRENT_A,
        "nominal_parameters": {"eg_ev": NOMINAL[0], "ln_b": NOMINAL[1]},
        "start_temperatures_k": START_K,
        "candidate_grid": {"temperatures_k": GRID_K, "currents_a": GRID_A},
        "settings": {
            "outer": SETTINGS.outer,
            "inner": SETTINGS.inner,
            "inner_prior": SETTINGS.inner_prior,
            "seed": SETTINGS.seed,
        },
        "belief_sd": {
            "eg_ev": covariance.get(0, 0).expect("diagonal").sqrt(),
            "ln_b": covariance.get(1, 1).expect("diagonal").sqrt(),
        },
        "candidates": entries.len(),
        "duplicates": duplicates,
        "outside_two_standard_errors": outside.len(),
        "max_abs_difference_bits": max_gap,
        "widest_standard_error_bits": widest_se,
        "wide_prior_max_abs_gap_bits": wide_gap,
        "wide_prior_probe": {
            "temperature_k": probe.temperature_k,
            "current_a": probe.current_a,
            "prior_sd": {"eg_ev": 0.12, "ln_b": 0.8},
            "bits": wide.estimates[0].bits,
            "standard_error_bits": wide.estimates[0].standard_error_bits,
            "analytic_bits": analytic_eig_bits(&wide_prior, probe, SIGMA_V).expect("analytic EIG"),
            "gap_bits": wide_gap,
            "note": "the wide prior makes the likelihood ratio enormous, so the O(1/K) bias of the log of a sample mean dominates; this is the measured reason the recommender passes the narrowed belief",
        },
        "cost": {
            "build": "cargo test (debug)",
            "grid_size": entries.len(),
            "elapsed_ms": elapsed_ms,
            "ms_per_candidate": elapsed_ms / entries.len() as f64,
            "inner_evaluations_per_candidate": SETTINGS.outer * SETTINGS.inner * SETTINGS.inner_prior,
            "note": "the shipped WASM is a release build, so S8 budgets from a release measurement of the same grid",
        },
        "entries": entries,
    });

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/references/eig_benchmark.json"
    );
    let serialized = serde_json::to_string_pretty(&artifact).expect("serialize artifact");
    if std::env::var_os("BGO_WRITE_EIG").is_some() {
        fs::write(path, format!("{serialized}\n")).expect("write artifact");
    }

    let committed: Value = serde_json::from_str(
        &fs::read_to_string(path).expect("the committed EIG artifact should exist"),
    )
    .expect("valid EIG JSON");
    assert_eq!(committed["synthetic"].as_bool(), Some(true));
    assert_eq!(committed["units"].as_str(), Some("bits"));
    assert_eq!(committed["candidates"].as_u64(), Some(entries.len() as u64));
    assert_eq!(committed["duplicates"].as_u64(), Some(duplicates as u64));
    assert_eq!(
        committed["settings"]["seed"].as_u64(),
        Some(SETTINGS.seed),
        "the committed artifact must use the documented seed"
    );
    let committed_entries = committed["entries"].as_array().expect("entries");
    assert_eq!(committed_entries.len(), entries.len());
    for (entry, committed_entry) in entries.iter().zip(committed_entries) {
        assert_eq!(entry["temperature_k"], committed_entry["temperature_k"]);
        assert_eq!(entry["current_a"], committed_entry["current_a"]);
        for field in ["bits", "standard_error_bits", "analytic_bits"] {
            let expected = entry[field].as_f64().expect("value");
            let actual = committed_entry[field].as_f64().expect("committed value");
            assert!(
                (expected - actual).abs() <= 1e-12 * actual.abs().max(1.0),
                "{} K {} A {field}: committed {actual} vs regenerated {expected}",
                entry["temperature_k"],
                entry["current_a"]
            );
        }
    }

    println!(
        "EIG grid: {} candidates, {duplicates} duplicates, max |MC - analytic| {max_gap:.4} bits, widest SE {widest_se:.4} bits, {elapsed_ms:.1} ms",
        entries.len()
    );
    println!("wide-prior probe gap {wide_gap:.2} bits on a wide prior");
    for entry in &outside {
        println!("outside two standard errors: {entry}");
    }

    assert!(
        outside.is_empty(),
        "{} of {} candidates are outside two Monte Carlo standard errors",
        outside.len(),
        entries.len()
    );
    let expected_duplicates = GRID_K.iter().filter(|t| START_K.contains(t)).count();
    assert_eq!(
        duplicates, expected_duplicates,
        "every candidate already in the start design must be reported as a duplicate"
    );
    assert!(
        elapsed_ms > 0.0,
        "the grid evaluation cost must be measured"
    );
}
