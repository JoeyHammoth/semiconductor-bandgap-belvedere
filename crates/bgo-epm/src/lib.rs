//! Empirical pseudopotential band structure, DOS and Kernel Polynomial Method.
//!
//! Modules:
//! - [`lattice`]: diamond-structure geometry and reciprocal vectors
//! - [`hamiltonian`]: real-symmetric EPM Hamiltonian
//! - [`eigen`]: Householder tridiagonalisation, implicit QL, block Lanczos
//! - [`dos`]: k-point sampling, band edges, histogram DOS
//!
//! Boundaries: this crate stays free of I/O and of browser APIs so that it can
//! be unit-tested on the host and linked into `bgo-wasm`.
//!
//! Parameters follow Cohen and Bergstresser, Phys. Rev. 141, 789 (1966),
//! Table II. The 113-plane-wave basis (`|G|^2 <= 20`) is converged for the
//! lowest bands; the fixed-lattice EPM gap is a model quantity, not a
//! temperature-dependent measurement.

#![forbid(unsafe_code)]

pub mod dos;
pub mod eigen;
pub mod hamiltonian;
pub mod lattice;

pub use dos::{
    band_edges, bands_along_path, compute_dos, sample_k_path, BandEdges, DosHistogram, KPathPoint,
    K_PATH_LABELS,
};
pub use eigen::{lanczos_lowest_eigenvalues, symmetric_eigenvalues};
pub use hamiltonian::{
    bands_relative_to_vbm_ev, eigenvalues_ry, hamiltonian_ry, hermiticity_residual,
    kinetic_coefficient_ry, lowest_eigenvalues_ry, vbm_at_gamma_ev, PlaneWaveBasis,
    HBAR2_OVER_2M_EV_A2, RYDBERG_EV,
};
pub use lattice::{
    interpolate, reciprocal_vectors, KSegment, Material, MaterialParameters,
    CONVERGED_CUTOFF_SQUARED, DOS_CUTOFF_SQUARED, GAMMA, K, K_PATH, L, VALENCE_BANDS, W, X,
};

/// Crate version, surfaced in the status bar and the "Receipts" footer.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
