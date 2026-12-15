//! Samplers, evidence estimation and convergence diagnostics.
//!
//! Boundaries: this crate must stay free of I/O and of browser APIs so that it
//! can be unit-tested on the host and linked into `bgo-wasm`.

#![forbid(unsafe_code)]

pub mod conformal;
pub mod diagnostics;
pub mod mclmc;
pub mod model;
pub mod nested;
pub mod svgd;

pub use conformal::{
    conformal_quantile, split_indices, ConformalError, ConformalisedQuantile, SplitConformal,
};
pub use diagnostics::{bulk_ess, split_rhat, Diagnostics};
pub use mclmc::{run_mclmc, MclmcConfig, MclmcError, MclmcOutput};
pub use model::{Case, Model, ModelError};
pub use nested::{
    run_nested, LogLikePrior, NestedConfig, NestedError, NestedEvent, NestedOutput, NestedPoint,
};
pub use svgd::{
    run_svgd, CaseTarget, GaussianTarget, SvgdConfig, SvgdError, SvgdOutput, SvgdTarget,
};

/// Crate version, surfaced in the status bar and the "Receipts" footer.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
