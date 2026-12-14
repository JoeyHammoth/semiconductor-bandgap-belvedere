//! Optimal transport distances and transport maps for posterior comparison.
//!
//! Modules:
//! - `sliced`: sliced Wasserstein-2 with a bootstrap projection-noise floor
//! - `sinkhorn`: log-domain stabilised entropic transport
//! - `interpolate`: displacement paths taken from a coupling, for the S5 Morph
//!   scene
//!
//! Boundaries: this crate must stay free of I/O and of browser APIs so that it
//! can be unit-tested on the host and linked into `bgo-wasm`.

#![forbid(unsafe_code)]

pub mod interpolate;
pub mod sinkhorn;
pub mod sliced;

pub use interpolate::{Displacement, InterpolateError};
pub use sinkhorn::{sinkhorn_coupling, Sinkhorn, SinkhornError};
pub use sliced::{sliced_wasserstein_2, SlicedError, SlicedW2};

/// Crate version, surfaced in the status bar and the "Receipts" footer.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
