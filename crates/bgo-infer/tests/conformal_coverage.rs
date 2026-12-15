//! Validation of the committed conformal-coverage artifact.
//!
//! `web/static/data/conformal-coverage.json` stores per-run calibration and
//! evaluation data from held-out simulated runs of the local M0 flow. This
//! test recomputes every wrapper and every empirical coverage number with the
//! Rust implementation in `bgo_infer::conformal`, and checks the accepted
//! tolerance: each coverage is within two percentage points of nominal.
//!
//! The artifact is generated offline by
//! `uv run python -m bgo_train.conformal --write`; calibration and evaluation
//! runs come from one seeded permutation and are never reused.

use bgo_infer::conformal::{conformal_quantile, ConformalisedQuantile, SplitConformal};
use serde_json::Value;
use std::fs;

fn numbers(value: &Value, key: &str) -> Vec<f64> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("artifact field {key} should be an array"))
        .iter()
        .map(|entry| entry.as_f64().expect("finite number"))
        .collect()
}

fn coverage(scores: &[f64], radius: f64) -> f64 {
    let covered = scores.iter().filter(|score| **score <= radius).count() as f64;
    covered / scores.len() as f64
}

#[test]
fn committed_conformal_coverage_matches_the_rust_wrappers() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../web/static/data/conformal-coverage.json"
    );
    let document: Value = serde_json::from_str(
        &fs::read_to_string(path).expect("the committed conformal coverage artifact should exist"),
    )
    .expect("valid conformal coverage JSON");

    assert_eq!(document["schema_version"].as_u64(), Some(1));
    assert_eq!(document["synthetic"].as_bool(), Some(true));
    assert_eq!(document["model"].as_str(), Some("M0"));
    assert_eq!(document["pass"].as_bool(), Some(true));
    assert!(
        document["exchangeability"]
            .as_str()
            .is_some_and(|text| text.contains("exchangeable")),
        "the artifact must state the exchangeability assumption"
    );
    let tolerance = document["tolerance"].as_f64().expect("tolerance");
    assert!(tolerance <= 0.02);

    let calibration = &document["calibration"];
    let evaluation = &document["evaluation"];
    let calibration_v = numbers(calibration, "v_abs_residual");
    let evaluation_v = numbers(evaluation, "v_abs_residual");
    let calibration_truth = numbers(calibration, "eg_truth");
    let calibration_low = numbers(calibration, "eg_q05");
    let calibration_high = numbers(calibration, "eg_q95");
    let evaluation_truth = numbers(evaluation, "eg_truth");
    let evaluation_low = numbers(evaluation, "eg_q05");
    let evaluation_high = numbers(evaluation, "eg_q95");

    let calibration_runs = document["calibration_runs"].as_u64().expect("count") as usize;
    let evaluation_runs = document["evaluation_runs"].as_u64().expect("count") as usize;
    assert_eq!(calibration_v.len(), calibration_runs);
    assert_eq!(calibration_truth.len(), calibration_runs);
    assert_eq!(evaluation_v.len(), evaluation_runs);
    assert_eq!(evaluation_truth.len(), evaluation_runs);
    assert!(
        document["split_seed"].as_u64().is_some(),
        "the split must be explicit and seeded"
    );
    let fraction = document["calibration_fraction"]
        .as_f64()
        .expect("calibration fraction");
    assert!(fraction > 0.0 && fraction < 1.0);

    let evaluation_scores: Vec<f64> = evaluation_low
        .iter()
        .zip(&evaluation_high)
        .zip(&evaluation_truth)
        .map(|((low, high), truth)| (low - truth).max(truth - high))
        .collect();

    let rows = document["rows"].as_array().expect("rows array");
    assert_eq!(rows.len(), 8, "the dial carries eight nominal levels");
    let mut max_deviation: f64 = 0.0;
    for row in rows {
        let nominal = row["nominal"].as_f64().expect("nominal");
        let alpha = 1.0 - nominal;

        let split = SplitConformal::fit(&calibration_v, alpha).expect("split conformal fit");
        let half_width = split.half_width();
        assert_eq!(split.calibration_size(), calibration_runs);
        let stored_v = &row["split_conformal_v"];
        assert!(
            (stored_v["half_width_v"].as_f64().expect("half width") - half_width).abs() <= 1e-12
        );
        let coverage_v = coverage(&evaluation_v, half_width);
        assert!(
            (coverage_v - stored_v["coverage"].as_f64().expect("coverage")).abs() <= 1e-12,
            "nominal {nominal}: stored V coverage does not match the stored runs"
        );

        let cqr = ConformalisedQuantile::fit(
            &calibration_low,
            &calibration_high,
            &calibration_truth,
            alpha,
        )
        .expect("conformalised quantile fit");
        let radius = cqr.radius();
        assert_eq!(cqr.calibration_size(), calibration_runs);
        let stored_eg = &row["cqr_eg"];
        assert!((stored_eg["radius_ev"].as_f64().expect("radius") - radius).abs() <= 1e-12);
        let coverage_eg = coverage(&evaluation_scores, radius);
        assert!(
            (coverage_eg - stored_eg["coverage"].as_f64().expect("coverage")).abs() <= 1e-12,
            "nominal {nominal}: stored CQR coverage does not match the stored runs"
        );

        let deviation_v = (coverage_v - nominal).abs();
        let deviation_eg = (coverage_eg - nominal).abs();
        max_deviation = max_deviation.max(deviation_v).max(deviation_eg);
        assert!(
            deviation_v <= tolerance,
            "nominal {nominal}: split-conformal V coverage {coverage_v} is outside {tolerance}"
        );
        assert!(
            deviation_eg <= tolerance,
            "nominal {nominal}: CQR E_g coverage {coverage_eg} is outside {tolerance}"
        );
    }
    let stored_max = document["max_deviation"].as_f64().expect("max deviation");
    assert!((stored_max - max_deviation).abs() <= 1e-12);
    assert!(max_deviation <= tolerance);

    // The wrapper quantile is the finite-sample rank used by the generator,
    // so the committed rows cannot be produced by another convention.
    let mut sample = calibration_v.clone();
    let ranked = conformal_quantile(&mut sample, 0.5).expect("quantile");
    let fitted = SplitConformal::fit(&calibration_v, 0.5)
        .expect("fit")
        .half_width();
    assert_eq!(ranked, fitted);
}
