//! Real-symmetric empirical pseudopotential Hamiltonian.
//!
//! With the origin at the bond centre the potential matrix element between
//! plane waves `G` and `G'` is `V(|G-G'|) cos(pi/4 (h+k+l))`, which is real and
//! symmetric for the diamond structure. Kinetic energy is
//! `(hbar^2 / 2m) |k + G|^2`; in rydberg units the prefactor is
//! `2 (2 pi / a)^2` with `a` in bohr, or `3.80998212 * (2 pi / a_A)^2 / Ry_eV`.

use crate::lattice::{reciprocal_vectors, Material};

/// Rydberg energy in electronvolts (CODATA).
pub const RYDBERG_EV: f64 = 13.605_693_122_994;

/// `hbar^2 / 2m_e` in eV angstrom^2.
pub const HBAR2_OVER_2M_EV_A2: f64 = 3.809_982_12;

/// Plane-wave basis for one material and cutoff.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneWaveBasis {
    pub cutoff_squared: i32,
    pub vectors: Vec<[f64; 3]>,
    /// Non-zero potential pairs `(i, j, value_ry)` with `i < j`.
    pub pairs: Vec<(usize, usize, f64)>,
}

impl PlaneWaveBasis {
    pub fn new(material: Material, cutoff_squared: i32) -> Self {
        let vectors = reciprocal_vectors(cutoff_squared);
        let parameters = material.parameters();
        let form_factors = [
            (3i32, parameters.v3_ry),
            (8i32, parameters.v8_ry),
            (11i32, parameters.v11_ry),
        ];
        let mut pairs = Vec::new();
        for i in 0..vectors.len() {
            for j in (i + 1)..vectors.len() {
                let dh = (vectors[i][0] - vectors[j][0]).round() as i32;
                let dk = (vectors[i][1] - vectors[j][1]).round() as i32;
                let dl = (vectors[i][2] - vectors[j][2]).round() as i32;
                let shell = dh * dh + dk * dk + dl * dl;
                if let Some((_, form_factor)) = form_factors
                    .iter()
                    .find(|(candidate, _)| *candidate == shell)
                {
                    let angle = std::f64::consts::FRAC_PI_4 * (dh + dk + dl) as f64;
                    let value = form_factor * angle.cos();
                    if value != 0.0 {
                        pairs.push((i, j, value));
                    }
                }
            }
        }
        Self {
            cutoff_squared,
            vectors,
            pairs,
        }
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }
}

/// Kinetic-energy coefficient in rydberg for a lattice constant in angstrom.
pub fn kinetic_coefficient_ry(lattice_constant_angstrom: f64) -> f64 {
    let two_pi_over_a = 2.0 * std::f64::consts::PI / lattice_constant_angstrom;
    HBAR2_OVER_2M_EV_A2 * two_pi_over_a * two_pi_over_a / RYDBERG_EV
}

/// Build the row-major real-symmetric Hamiltonian in rydberg for a fractional
/// k-point (units of `2 pi / a`) and a plane-wave basis.
pub fn hamiltonian_ry(
    material: Material,
    k_fractional: [f64; 3],
    basis: &PlaneWaveBasis,
) -> Vec<f64> {
    let n = basis.len();
    let coefficient = kinetic_coefficient_ry(material.parameters().lattice_constant_angstrom);
    let mut matrix = vec![0.0_f64; n * n];
    for i in 0..n {
        let gx = basis.vectors[i][0] + k_fractional[0];
        let gy = basis.vectors[i][1] + k_fractional[1];
        let gz = basis.vectors[i][2] + k_fractional[2];
        matrix[i * n + i] = coefficient * (gx * gx + gy * gy + gz * gz);
    }
    for &(i, j, value) in &basis.pairs {
        matrix[i * n + j] = value;
        matrix[j * n + i] = value;
    }
    matrix
}

/// Largest `|H_ij - H_ji|` over the matrix, in rydberg.
pub fn hermiticity_residual(matrix: &[f64], n: usize) -> f64 {
    let mut residual = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            residual = residual.max((matrix[i * n + j] - matrix[j * n + i]).abs());
        }
    }
    residual
}

/// Build and diagonalize the Hamiltonian in rydberg; returns all eigenvalues
/// in ascending order.
pub fn eigenvalues_ry(
    material: Material,
    k_fractional: [f64; 3],
    basis: &PlaneWaveBasis,
) -> Vec<f64> {
    let matrix = hamiltonian_ry(material, k_fractional, basis);
    crate::eigen::symmetric_eigenvalues(&matrix, basis.len())
}

/// Solve the Hamiltonian with the block-Lanczos solver; returns the lowest
/// `count` eigenvalues in descending... ascending order, in rydberg.
pub fn lowest_eigenvalues_ry(
    material: Material,
    k_fractional: [f64; 3],
    basis: &PlaneWaveBasis,
    count: usize,
) -> Vec<f64> {
    let matrix = hamiltonian_ry(material, k_fractional, basis);
    crate::eigen::lanczos_lowest_eigenvalues(&matrix, basis.len(), count)
}

/// Band energies in eV, shifted so that the valence-band maximum at Gamma is
/// zero. The lowest `count` bands are returned in ascending order.
pub fn bands_relative_to_vbm_ev(
    material: Material,
    k_fractional: [f64; 3],
    basis: &PlaneWaveBasis,
    vbm_ev: f64,
    count: usize,
) -> Vec<f64> {
    let mut energies = eigenvalues_ry(material, k_fractional, basis);
    energies.truncate(count);
    energies
        .into_iter()
        .map(|value| value * RYDBERG_EV - vbm_ev)
        .collect()
}

/// Valence-band maximum at Gamma: the top of band 4 (spin-free calculation),
/// in eV in the raw EPM energy zero.
pub fn vbm_at_gamma_ev(material: Material, basis: &PlaneWaveBasis) -> f64 {
    let energies = eigenvalues_ry(material, crate::lattice::GAMMA, basis);
    energies[crate::lattice::VALENCE_BANDS - 1] * RYDBERG_EV
}
