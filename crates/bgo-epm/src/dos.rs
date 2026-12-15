//! Band edges, k-path sampling and density of states for EPM bands.

use crate::hamiltonian::{eigenvalues_ry, vbm_at_gamma_ev, PlaneWaveBasis, RYDBERG_EV};
use crate::lattice::{interpolate, KSegment, Material, GAMMA, K_PATH, L, VALENCE_BANDS, X};

/// Band-edge results in eV, relative to the valence-band maximum at Gamma.
#[derive(Debug, Clone, PartialEq)]
pub struct BandEdges {
    pub material: Material,
    pub indirect_gap_ev: f64,
    pub direct_gap_gamma_ev: f64,
    pub gamma_l_gap_ev: f64,
    pub gamma_x_gap_ev: f64,
    /// Conduction-band minimum label: `Γ`, `X`, `L` or `Δ` (along Γ-X).
    pub cbm_label: &'static str,
    pub cbm_k_fractional: [f64; 3],
    /// Position along the Γ-X or Γ-L segment, in `[0, 1]`.
    pub cbm_t: f64,
    /// Energy of the L valley relative to Gamma-CBM, in eV (positive when the
    /// Δ valley is lower, as for Si).
    pub l_minus_delta_ev: f64,
}

fn conduction_minimum_along(
    material: Material,
    basis: &PlaneWaveBasis,
    segment: &KSegment,
    vbm_ev: f64,
    samples: usize,
) -> (f64, f64) {
    let samples = samples.max(2);
    let mut best_energy = f64::INFINITY;
    let mut best_t = 0.0_f64;
    for index in 0..=samples {
        let t = index as f64 / samples as f64;
        let k = interpolate(segment, t);
        let energies = eigenvalues_ry(material, k, basis);
        let conduction = energies[VALENCE_BANDS] * RYDBERG_EV - vbm_ev;
        if conduction < best_energy {
            best_energy = conduction;
            best_t = t;
        }
    }
    (best_energy, best_t)
}

/// Compute the band-edge quantities for one material on the converged
/// 113-plane-wave basis.
///
/// The conduction-band minimum is searched along Γ-X and Γ-L, where the Δ and
/// L valleys live for diamond-structure Si and Ge, and at Γ for the direct gap.
pub fn band_edges(material: Material, basis: &PlaneWaveBasis, refine: usize) -> BandEdges {
    let vbm_ev = vbm_at_gamma_ev(material, basis);
    let gamma = eigenvalues_ry(material, GAMMA, basis);
    let direct_gap_gamma_ev = (gamma[VALENCE_BANDS] - gamma[VALENCE_BANDS - 1]) * RYDBERG_EV;
    let x_energies = eigenvalues_ry(material, X, basis);
    let l_energies = eigenvalues_ry(material, L, basis);
    let gamma_x_gap_ev = x_energies[VALENCE_BANDS] * RYDBERG_EV - vbm_ev;
    let gamma_l_gap_ev = l_energies[VALENCE_BANDS] * RYDBERG_EV - vbm_ev;

    let gamma_x = KSegment {
        start_label: "Γ",
        end_label: "X",
        start: GAMMA,
        end: X,
    };
    let gamma_l = KSegment {
        start_label: "Γ",
        end_label: "L",
        start: GAMMA,
        end: L,
    };
    let (delta_energy, delta_t) =
        conduction_minimum_along(material, basis, &gamma_x, vbm_ev, refine);
    let (l_energy, l_t) = conduction_minimum_along(material, basis, &gamma_l, vbm_ev, refine);

    let (indirect_gap_ev, cbm_label, cbm_k_fractional, cbm_t) = if delta_energy <= l_energy {
        let label = if delta_t <= 0.0 {
            "Γ"
        } else if (delta_t - 1.0).abs() < 1e-9 {
            "X"
        } else {
            "Δ"
        };
        (delta_energy, label, interpolate(&gamma_x, delta_t), delta_t)
    } else {
        let label = if (l_t - 1.0).abs() < 1e-9 {
            "L"
        } else {
            "L–Γ"
        };
        (l_energy, label, interpolate(&gamma_l, l_t), l_t)
    };

    BandEdges {
        material,
        indirect_gap_ev,
        direct_gap_gamma_ev,
        gamma_l_gap_ev,
        gamma_x_gap_ev,
        cbm_label,
        cbm_k_fractional,
        cbm_t,
        l_minus_delta_ev: l_energy - delta_energy,
    }
}

/// One point on a sampled band path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KPathPoint {
    pub k_fractional: [f64; 3],
    pub distance: f64,
    /// Index of the high-symmetry label at this point, if any.
    pub label_index: Option<usize>,
}

/// Labels on the standard path in order.
pub const K_PATH_LABELS: [&str; 6] = ["Γ", "X", "W", "L", "Γ", "K"];

/// Sample the `Γ-X-W-L-Γ-K` path with `points_per_segment` intervals per
/// segment. Endpoints are not duplicated; the first point carries label 0 and
/// each segment end carries the next label.
pub fn sample_k_path(points_per_segment: usize) -> Vec<KPathPoint> {
    let points_per_segment = points_per_segment.max(1);
    let mut points = Vec::new();
    let mut distance = 0.0_f64;
    let mut previous: Option<[f64; 3]> = None;
    for (segment_index, segment) in K_PATH.iter().enumerate() {
        for step in 0..points_per_segment {
            let t = step as f64 / points_per_segment as f64;
            let k = interpolate(segment, t);
            if let Some(previous_k) = previous {
                let d = [
                    k[0] - previous_k[0],
                    k[1] - previous_k[1],
                    k[2] - previous_k[2],
                ];
                distance += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            }
            let label_index = if step == 0 { Some(segment_index) } else { None };
            points.push(KPathPoint {
                k_fractional: k,
                distance,
                label_index,
            });
            previous = Some(k);
        }
    }
    // Final endpoint.
    let last = K_PATH[K_PATH.len() - 1].end;
    if let Some(previous_k) = previous {
        let d = [
            last[0] - previous_k[0],
            last[1] - previous_k[1],
            last[2] - previous_k[2],
        ];
        distance += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    }
    points.push(KPathPoint {
        k_fractional: last,
        distance,
        label_index: Some(K_PATH_LABELS.len() - 1),
    });
    points
}

/// Band energies along a sampled k-path, relative to the valence-band maximum
/// at Gamma, in eV. Layout is point-major: `point_count * band_count`.
pub fn bands_along_path(
    material: Material,
    basis: &PlaneWaveBasis,
    points: &[KPathPoint],
    band_count: usize,
    vbm_ev: f64,
) -> Vec<f64> {
    let mut bands = Vec::with_capacity(points.len() * band_count);
    for point in points {
        let energies = eigenvalues_ry(material, point.k_fractional, basis);
        for energy in energies.iter().take(band_count) {
            bands.push(energy * RYDBERG_EV - vbm_ev);
        }
    }
    bands
}

/// Density-of-states histogram on an energy grid.
#[derive(Debug, Clone, PartialEq)]
pub struct DosHistogram {
    pub energies_ev: Vec<f64>,
    /// Normalised density of states per eV; the integral over the grid is 1.
    pub density_per_ev: Vec<f64>,
    pub integral: f64,
    pub mean_energy_ev: f64,
    pub k_points: u32,
    pub band_count: u32,
    pub grid: u32,
    pub broadening_ev: f64,
}

/// Sample a uniform `grid^3` k-mesh over the Brillouin zone and build a
/// Gaussian-broadened density of states from the lowest `band_count` bands.
pub fn compute_dos(
    material: Material,
    basis: &PlaneWaveBasis,
    grid: u32,
    band_count: usize,
    broadening_ev: f64,
    bins: usize,
) -> DosHistogram {
    let grid = grid.max(1);
    let band_count = band_count.max(1).min(basis.len());
    let broadening_ev = broadening_ev.max(1e-3);
    let bins = bins.max(8);
    let mut samples: Vec<f64> = Vec::with_capacity((grid * grid * grid) as usize * band_count);
    let mut sum_energy = 0.0_f64;
    for i in 0..grid {
        for j in 0..grid {
            for l in 0..grid {
                let k = [
                    i as f64 / grid as f64,
                    j as f64 / grid as f64,
                    l as f64 / grid as f64,
                ];
                let energies = eigenvalues_ry(material, k, basis);
                for energy in energies.iter().take(band_count) {
                    let value = energy * RYDBERG_EV;
                    samples.push(value);
                    sum_energy += value;
                }
            }
        }
    }
    let k_points = grid * grid * grid;
    let state_count = samples.len() as f64;
    let mean_energy_ev = if state_count > 0.0 {
        sum_energy / state_count
    } else {
        0.0
    };
    let minimum = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let padding = 4.0 * broadening_ev;
    let low = minimum - padding;
    let high = maximum + padding;
    let step = (high - low) / (bins - 1) as f64;
    let normalisation = 1.0 / (state_count * broadening_ev * (2.0 * std::f64::consts::PI).sqrt());
    let mut energies = Vec::with_capacity(bins);
    let mut density = Vec::with_capacity(bins);
    for bin in 0..bins {
        let energy = low + bin as f64 * step;
        let mut value = 0.0_f64;
        for sample in &samples {
            let z = (energy - sample) / broadening_ev;
            value += (-0.5 * z * z).exp();
        }
        energies.push(energy);
        density.push(value * normalisation);
    }
    // Renormalise over the finite grid so the reported integral is exactly 1
    // to round-off and the convergence drift measures the gain shape.
    let trapezoid = |values: &[f64]| -> f64 {
        values
            .iter()
            .enumerate()
            .map(|(bin, value)| {
                let weight = if bin == 0 || bin == bins - 1 {
                    0.5
                } else {
                    1.0
                };
                value * weight * step
            })
            .sum()
    };
    let integral_before: f64 = trapezoid(&density);
    if integral_before > 0.0 {
        for value in density.iter_mut() {
            *value /= integral_before;
        }
    }
    let integral: f64 = trapezoid(&density);
    DosHistogram {
        energies_ev: energies,
        density_per_ev: density,
        integral,
        mean_energy_ev,
        k_points,
        band_count: band_count as u32,
        grid,
        broadening_ev,
    }
}
