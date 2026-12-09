//! State-space thermal model, Kalman filtering and Koopman operators.
//!
//! Implemented modules:
//! - `thermal`: plate/junction/sensor first-order twin and lag recovery
//! - `ukf`: unscented Kalman filter, RTS smoother, GP residual discrepancy and
//!   the Kalman marginal likelihood
//! - `matern`: Matern-3/2 Gaussian process as a linear SDE state
//! - `dmd`: Hankel-DMDc time constants from the delay-embedded trace
//! - `greybox`: output-error identification of the chain time constants
//! - `rc`: analytic RC eigenmodes of the same chain, and the estimator comparison
//! - `gap_shift`: the `E_g` readout shift caused by the sensor lag
//! - `control`: simulated PID versus MPC race on the same chain
//!
//! Boundaries: this crate must stay free of I/O and of browser APIs so that it
//! can be unit-tested on the host and linked into `bgo-wasm`.

#![forbid(unsafe_code)]

mod rng;

pub mod control;
pub mod dmd;
pub mod gap_shift;
pub mod greybox;
pub mod matern;
pub mod rc;
pub mod thermal;
pub mod ukf;

pub use control::{
    simulate_control, ControlMetrics, ControlRun, PlantModel, CONTROL_STEP_S, HORIZON_S,
    HORIZON_STEPS, MPC_ERROR_WEIGHT, MPC_MOVE_WEIGHT, PID_GAINS, SETTLING_BAND_K, STEP_K,
};
pub use dmd::{estimate_thermal_modes, ThermalModes};
pub use gap_shift::{
    estimate_gap_shift, GapFit, GapShift, READOUT_NOISE_EV, REFERENCE_TEMPERATURE_K,
};
pub use greybox::{fit_output_error, GreyBoxFit};
pub use matern::{matern_discrepancy, matern_posterior, MaternDiscrepancy, MaternPosterior};
pub use rc::{compare_estimators, rc_model, RcComparison, RcModel, DISAGREEMENT_TOLERANCE};
pub use thermal::{heater_target_k, simulate_thermal, HeatPulse, ThermalConfig, ThermalRun};
pub use ukf::{estimate_thermal, smooth_thermal, ThermalEstimate};

/// Crate version, surfaced in the status bar and the "Receipts" footer.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
