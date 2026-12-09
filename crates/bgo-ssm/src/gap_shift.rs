//! Lag-aware `E_g` readout from the synthetic thermal trace.
//!
//! The lab reports a band gap against the temperature it *reads*, and the
//! reading comes from a sensor that trails the junction. While the stage ramps,
//! the junction is hotter than the sensor, so a gap extracted from a diode that
//! is actually at the junction temperature is attributed to a lower temperature
//! and lands below the gap curve at the label it was given.
//!
//! This module turns that into a number. It synthesises one `E_g` reading per
//! heater-on sample from the true junction temperature with a stated Gaussian
//! readout noise, then fits a local linear gap curve at a reference temperature
//! twice against the same readings:
//!
//! - **raw**: labelled with the sensor temperature, the way an uncorrected
//!   measurement would be;
//! - **corrected**: labelled with the RTS-smoothed junction temperature.
//!
//! The reported `shift` is `raw − corrected` at the reference temperature, and
//! its interval is the Gaussian posterior of that difference, not a hand-built
//! error bar. Both fits are linear in the readings, so the difference is too:
//! `shift = Σ w_k y_k`, with `w` the difference of the two fits' intercept
//! weights and `var(shift) = σ² Σ w_k²`. That accounts for the shared readings
//! instead of adding two independent variances.
//!
//! The fit is a *local* linear expansion of the gap curve about the reference
//! temperature, not a Varshni `(E_g(0), α)` fit. The synthetic campaign spans
//! about 20 K, over which those two parameters are nearly degenerate; the
//! identifiable quantity at this span is the gap and its local slope.
//!
//! Every input is synthetic. Nothing here is a measured band gap.

use crate::rng::Rng;
use crate::thermal::{heater_target_k, ThermalConfig};
use bgo_physics::varshni_gap;

/// One-sigma noise of a synthetic `E_g` extraction, in eV.
pub const READOUT_NOISE_EV: f64 = 2.5e-4;
/// Temperature the shift is quoted at, in kelvin.
pub const REFERENCE_TEMPERATURE_K: f64 = 300.0;
/// Literature Si Varshni curve used to generate the synthetic readings.
const SYNTHETIC_EG0_EV: f64 = 1.1557;
const SYNTHETIC_ALPHA_EV_PER_K: f64 = 7.021e-4;
const SYNTHETIC_BETA_K: f64 = 1108.0;
/// Two-sided 95% normal quantile.
const Z95: f64 = 1.959_963_984_540_054;

/// One local linear gap fit.
#[derive(Debug, Clone, PartialEq)]
pub struct GapFit {
    /// `E_g` at the reference temperature, in eV.
    pub intercept_ev: f64,
    /// Local slope at the reference temperature, in eV/K.
    pub slope_ev_per_k: f64,
    /// Posterior standard deviation of `intercept_ev`, in eV.
    pub intercept_sd_ev: f64,
    /// Posterior standard deviation of `slope_ev_per_k`, in eV/K.
    pub slope_sd_ev: f64,
    /// RMS of the readout residual around the fit, in eV.
    pub residual_rms_ev: f64,
    /// Readings used.
    pub points: usize,
}

/// Raw and lag-corrected gap fits and the posterior of their difference.
#[derive(Debug, Clone, PartialEq)]
pub struct GapShift {
    pub reference_temperature_k: f64,
    /// Fit labelled with the sensor temperature.
    pub raw: GapFit,
    /// Fit labelled with the RTS-smoothed junction temperature.
    pub corrected: GapFit,
    /// `raw − corrected` at the reference temperature, in eV.
    pub shift_ev: f64,
    /// Posterior standard deviation of `shift_ev`, in eV.
    pub shift_sd_ev: f64,
    /// Two-sided 95% posterior interval of `shift_ev`, in eV.
    pub shift_low_ev: f64,
    pub shift_high_ev: f64,
    /// Mean junction-minus-sensor offset over the campaign, in kelvin.
    pub mean_lag_k: f64,
    /// Readings used, one per heater-on sample.
    pub points: usize,
    /// The stated synthetic readout noise, in eV.
    pub readout_noise_ev: f64,
}

/// Fit `E_g = a + b (T - T_ref)` and return the posterior of the intercept.
///
/// The design matrix is `[1, T - T_ref]`; with a flat prior and known Gaussian
/// noise the posterior is normal with covariance `σ² (XᵀX)⁻¹`.
struct LocalFit {
    intercept: f64,
    slope: f64,
    intercept_sd: f64,
    slope_sd: f64,
    residual_rms: f64,
    /// `e_aᵀ (XᵀX)⁻¹ x_k` per reading: the weights that make the intercept a
    /// linear functional of the readings.
    intercept_weights: Vec<f64>,
}

fn local_fit(
    labels: &[f64],
    readings: &[f64],
    reference_k: f64,
    sigma: f64,
) -> Result<LocalFit, String> {
    if labels.len() != readings.len() || labels.len() < 8 {
        return Err("a gap fit needs at least eight labelled readings".into());
    }
    let (mut s00, mut s01, mut s11) = (0.0, 0.0, 0.0);
    let (mut b0, mut b1) = (0.0, 0.0);
    for (label, reading) in labels.iter().zip(readings) {
        let offset = label - reference_k;
        s00 += 1.0;
        s01 += offset;
        s11 += offset * offset;
        b0 += reading;
        b1 += offset * reading;
    }
    let determinant = s00 * s11 - s01 * s01;
    if !determinant.is_finite() || determinant <= 1.0e-12 * s00 * s11 {
        return Err("label temperatures are degenerate for a gap fit".into());
    }
    let inverse = [
        [s11 / determinant, -s01 / determinant],
        [-s01 / determinant, s00 / determinant],
    ];
    let intercept = inverse[0][0] * b0 + inverse[0][1] * b1;
    let slope = inverse[1][0] * b0 + inverse[1][1] * b1;
    let intercept_weights = labels
        .iter()
        .map(|label| inverse[0][0] + inverse[0][1] * (label - reference_k))
        .collect::<Vec<_>>();
    let mut residual_squared = 0.0;
    for (label, reading) in labels.iter().zip(readings) {
        let residual = reading - (intercept + slope * (label - reference_k));
        residual_squared += residual * residual;
    }
    Ok(LocalFit {
        intercept,
        slope,
        intercept_sd: sigma * inverse[0][0].sqrt(),
        slope_sd: sigma * inverse[1][1].sqrt(),
        residual_rms: (residual_squared / labels.len() as f64).sqrt(),
        intercept_weights,
    })
}

/// Refit the synthetic `E_g` readout with and without the sensor lag.
///
/// `junction_k` is the true junction series, used only to generate the synthetic
/// readings. `sensor_k` is the noisy sensor and `corrected_junction_k` is the
/// RTS-smoothed junction. At a zero configured sensor lag there is nothing to
/// correct, so the corrected fit is the raw fit by construction.
pub fn estimate_gap_shift(
    config: &ThermalConfig,
    time_s: &[f64],
    junction_k: &[f64],
    sensor_k: &[f64],
    corrected_junction_k: &[f64],
    reference_temperature_k: f64,
) -> Result<GapShift, String> {
    let count = time_s.len();
    if count < 8
        || junction_k.len() != count
        || sensor_k.len() != count
        || corrected_junction_k.len() != count
    {
        return Err("thermal run is inconsistent or too short for a gap shift".into());
    }
    if !reference_temperature_k.is_finite() || reference_temperature_k <= 0.0 {
        return Err("reference temperature must be positive".into());
    }
    if ![junction_k, sensor_k, corrected_junction_k]
        .iter()
        .all(|series| series.iter().all(|value| value.is_finite()))
    {
        return Err("temperature series must be finite".into());
    }

    // A ramp campaign: one reading per heater-on sample. Restricting to the
    // heating phase is what makes the lag one-signed; across the whole trace the
    // sensor runs hot while cooling and the offset largely cancels.
    let campaign = (0..count)
        .filter(|index| heater_target_k(config, time_s[*index]) > 0.0)
        .collect::<Vec<_>>();
    if campaign.len() < 8 {
        return Err("the heater schedule gives too few readings for a gap shift".into());
    }

    let mut rng = Rng::new(config.seed ^ 0x9a90_5a3f);
    let readings = campaign
        .iter()
        .map(|index| {
            varshni_gap(
                SYNTHETIC_EG0_EV,
                SYNTHETIC_ALPHA_EV_PER_K,
                SYNTHETIC_BETA_K,
                junction_k[*index],
            ) + READOUT_NOISE_EV * rng.normal()
        })
        .collect::<Vec<_>>();
    let raw_labels = campaign
        .iter()
        .map(|index| sensor_k[*index])
        .collect::<Vec<_>>();
    let corrected_series: &[f64] = if config.tau_sensor_s <= 0.0 {
        sensor_k
    } else {
        corrected_junction_k
    };
    let corrected_labels = campaign
        .iter()
        .map(|index| corrected_series[*index])
        .collect::<Vec<_>>();

    let raw = local_fit(
        &raw_labels,
        &readings,
        reference_temperature_k,
        READOUT_NOISE_EV,
    )?;
    let corrected = local_fit(
        &corrected_labels,
        &readings,
        reference_temperature_k,
        READOUT_NOISE_EV,
    )?;

    // Both intercepts are linear in the same readings, so their difference is
    // too; differencing the weights keeps the shared noise instead of treating
    // the two fits as independent.
    let difference_variance = raw
        .intercept_weights
        .iter()
        .zip(&corrected.intercept_weights)
        .map(|(raw_weight, corrected_weight)| {
            let weight = raw_weight - corrected_weight;
            weight * weight
        })
        .sum::<f64>()
        * READOUT_NOISE_EV
        * READOUT_NOISE_EV;
    let shift = raw.intercept - corrected.intercept;
    let shift_sd = difference_variance.sqrt();
    let mean_lag = campaign
        .iter()
        .map(|index| junction_k[*index] - sensor_k[*index])
        .sum::<f64>()
        / campaign.len() as f64;

    Ok(GapShift {
        reference_temperature_k,
        raw: GapFit {
            intercept_ev: raw.intercept,
            slope_ev_per_k: raw.slope,
            intercept_sd_ev: raw.intercept_sd,
            slope_sd_ev: raw.slope_sd,
            residual_rms_ev: raw.residual_rms,
            points: campaign.len(),
        },
        corrected: GapFit {
            intercept_ev: corrected.intercept,
            slope_ev_per_k: corrected.slope,
            intercept_sd_ev: corrected.intercept_sd,
            slope_sd_ev: corrected.slope_sd,
            residual_rms_ev: corrected.residual_rms,
            points: campaign.len(),
        },
        shift_ev: shift,
        shift_sd_ev: shift_sd,
        shift_low_ev: shift - Z95 * shift_sd,
        shift_high_ev: shift + Z95 * shift_sd,
        mean_lag_k: mean_lag,
        points: campaign.len(),
        readout_noise_ev: READOUT_NOISE_EV,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thermal::simulate_thermal;
    use crate::ukf::smooth_thermal;

    fn shift_for(config: &ThermalConfig) -> GapShift {
        let run = simulate_thermal(config).expect("thermal trace");
        let estimate = smooth_thermal(config, &run).expect("RTS estimate");
        estimate_gap_shift(
            config,
            &run.time_s,
            &run.junction_k,
            &run.sensor_k,
            &estimate.smoothed_junction_k,
            REFERENCE_TEMPERATURE_K,
        )
        .expect("gap shift")
    }

    #[test]
    fn shift_is_exactly_zero_when_the_sensor_lag_is_zero() {
        // With no lag the sensor already measures the junction, so the corrected
        // fit is the raw fit and the difference is exactly zero, not merely small.
        let run_config = ThermalConfig::default();
        let run = simulate_thermal(&run_config).expect("thermal trace");
        let config = ThermalConfig {
            tau_sensor_s: 0.0,
            ..ThermalConfig::default()
        };
        let shift = estimate_gap_shift(
            &config,
            &run.time_s,
            &run.junction_k,
            &run.junction_k,
            &run.sensor_k,
            REFERENCE_TEMPERATURE_K,
        )
        .expect("gap shift");
        assert_eq!(shift.shift_ev, 0.0);
        assert_eq!(shift.shift_low_ev, 0.0);
        assert_eq!(shift.shift_high_ev, 0.0);
        assert_eq!(shift.shift_sd_ev, 0.0);
    }

    #[test]
    fn shift_is_negative_and_grows_with_the_sensor_lag() {
        // The campaign sits on the heating ramp, where the junction leads the
        // sensor. The reading is therefore the gap of a hotter sample than its
        // label says, which puts it below the local gap curve: the raw fit is
        // biased low, so `raw - corrected` is negative. A longer sensor constant
        // means a larger offset and a larger shift.
        for seed in [1_u64, 7, 42] {
            let short = shift_for(&ThermalConfig {
                seed,
                tau_sensor_s: 25.0,
                ..ThermalConfig::default()
            });
            let long = shift_for(&ThermalConfig {
                seed,
                tau_sensor_s: 50.0,
                ..ThermalConfig::default()
            });
            println!(
                "seed {seed}: lag {:.3} K shift {:.3e} ± {:.3e} eV; lag {:.3} K shift {:.3e} ± {:.3e} eV",
                short.mean_lag_k,
                short.shift_ev,
                short.shift_sd_ev,
                long.mean_lag_k,
                long.shift_ev,
                long.shift_sd_ev
            );
            assert!(short.mean_lag_k > 0.0 && long.mean_lag_k > 0.0);
            assert!(
                short.shift_ev < 0.0 && long.shift_ev < 0.0,
                "raw fit should sit below the corrected one"
            );
            assert!(
                long.shift_ev.abs() > short.shift_ev.abs(),
                "a longer sensor constant should widen the shift"
            );
            // The shift is a real effect, not a noise draw: the 95% interval
            // must exclude zero on the configured lag.
            assert!(
                short.shift_high_ev < 0.0,
                "shift interval {:?}..{:?} includes zero",
                short.shift_low_ev,
                short.shift_high_ev
            );
            assert!(short.shift_sd_ev > 0.0);
        }
    }

    #[test]
    fn the_corrected_fit_recovers_the_gap_curve_it_was_generated_from() {
        let config = ThermalConfig::default();
        let shift = shift_for(&config);
        assert_eq!(shift.points, shift.raw.points);
        assert_eq!(shift.points, shift.corrected.points);
        // The readings are generated at the junction temperature, so the
        // corrected intercept must be the synthetic gap at 300 K within a few
        // posterior standard deviations.
        let expected = varshni_gap(
            SYNTHETIC_EG0_EV,
            SYNTHETIC_ALPHA_EV_PER_K,
            SYNTHETIC_BETA_K,
            300.0,
        );
        let error = (shift.corrected.intercept_ev - expected).abs();
        assert!(
            error <= 4.0 * shift.corrected.intercept_sd_ev,
            "corrected gap {} vs synthetic {} (sd {})",
            shift.corrected.intercept_ev,
            expected,
            shift.corrected.intercept_sd_ev
        );
        assert!(shift.raw.intercept_ev < shift.corrected.intercept_ev);
        assert!(shift.corrected.residual_rms_ev < 4.0 * READOUT_NOISE_EV);
    }

    #[test]
    fn rejects_an_inconsistent_run() {
        let config = ThermalConfig::default();
        let run = simulate_thermal(&config).expect("thermal trace");
        assert!(estimate_gap_shift(
            &config,
            &run.time_s,
            &run.junction_k,
            &run.sensor_k,
            &run.sensor_k[..2],
            REFERENCE_TEMPERATURE_K,
        )
        .is_err());
    }
}
