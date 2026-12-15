//! Diamond-structure geometry and reciprocal lattice for Si and Ge.
//!
//! Parameters follow Cohen and Bergstresser (1966), Table II: lattice
//! constants in angstrom and symmetric form factors in rydberg. The origin is
//! at the bond centre, so the structure factor is the real cosine
//! `cos(pi/4 * (h + k + l))` and the Hamiltonian is real symmetric.

/// Homopolar diamond-structure materials in this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Material {
    Si,
    Ge,
}

/// Empirical pseudopotential parameters for one material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialParameters {
    pub material: Material,
    /// Conventional cubic lattice constant, angstrom.
    pub lattice_constant_angstrom: f64,
    /// Symmetric form factors in rydberg for `|G|^2 = 3, 8, 11` in units of
    /// `(2 pi / a)^2`.
    pub v3_ry: f64,
    pub v8_ry: f64,
    pub v11_ry: f64,
}

impl Material {
    pub const fn parameters(self) -> MaterialParameters {
        match self {
            Self::Si => MaterialParameters {
                material: Self::Si,
                lattice_constant_angstrom: 5.43,
                v3_ry: -0.21,
                v8_ry: 0.04,
                v11_ry: 0.08,
            },
            Self::Ge => MaterialParameters {
                material: Self::Ge,
                lattice_constant_angstrom: 5.66,
                v3_ry: -0.23,
                v8_ry: 0.01,
                v11_ry: 0.06,
            },
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "si" | "silicon" => Some(Self::Si),
            "ge" | "germanium" => Some(Self::Ge),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Si => "Si",
            Self::Ge => "Ge",
        }
    }

    /// Emission wavelength for a gap in eV, `lambda = 1239.84 / E`, in nm.
    pub fn wavelength_nm(gap_ev: f64) -> f64 {
        1239.84 / gap_ev
    }
}

/// Number of valence bands in the spin-free EPM calculation.
pub const VALENCE_BANDS: usize = 4;

/// Reciprocal lattice vectors of the FCC lattice that fit the diamond
/// structure, with `|G|^2 <= cutoff_squared` in units of `(2 pi / a)^2`.
///
/// The vectors have integer Miller indices that are all even or all odd,
/// sorted in a deterministic lexicographic order.
pub fn reciprocal_vectors(cutoff_squared: i32) -> Vec<[f64; 3]> {
    let limit = (cutoff_squared.max(0) as f64).sqrt().floor() as i32 + 1;
    let mut vectors = Vec::new();
    for h in -limit..=limit {
        for k in -limit..=limit {
            for l in -limit..=limit {
                let even = h % 2 == 0 && k % 2 == 0 && l % 2 == 0;
                let odd = h % 2 != 0 && k % 2 != 0 && l % 2 != 0;
                if !(even || odd) {
                    continue;
                }
                if h * h + k * k + l * l <= cutoff_squared {
                    vectors.push([h as f64, k as f64, l as f64]);
                }
            }
        }
    }
    vectors
}

/// The `|G|^2 = 3` shell through `|G|^2 = 20` gives 113 plane waves, the
/// converged basis used by the reference EPM calculation (Cohen and
/// Bergstresser 1966; 113-PW convergence check).
pub const CONVERGED_CUTOFF_SQUARED: i32 = 20;

/// A smaller 51-plane-wave basis used for DOS sampling where the histogram is
/// dominated by k-point convergence rather than the basis cutoff.
pub const DOS_CUTOFF_SQUARED: i32 = 11;

/// High-symmetry points in units of `2 pi / a`.
pub const GAMMA: [f64; 3] = [0.0, 0.0, 0.0];
pub const X: [f64; 3] = [0.0, 1.0, 0.0];
pub const W: [f64; 3] = [0.5, 1.0, 0.0];
pub const L: [f64; 3] = [0.5, 0.5, 0.5];
pub const K: [f64; 3] = [0.75, 0.75, 0.0];

/// One segment of a k-path with labels for its endpoints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KSegment {
    pub start_label: &'static str,
    pub end_label: &'static str,
    pub start: [f64; 3],
    pub end: [f64; 3],
}

/// The standard FCC path `Gamma-X-W-L-Gamma-K` used by S7.
pub const K_PATH: [KSegment; 5] = [
    KSegment {
        start_label: "Γ",
        end_label: "X",
        start: GAMMA,
        end: X,
    },
    KSegment {
        start_label: "X",
        end_label: "W",
        start: X,
        end: W,
    },
    KSegment {
        start_label: "W",
        end_label: "L",
        start: W,
        end: L,
    },
    KSegment {
        start_label: "L",
        end_label: "Γ",
        start: L,
        end: GAMMA,
    },
    KSegment {
        start_label: "Γ",
        end_label: "K",
        start: GAMMA,
        end: K,
    },
];

/// Sample a point along a segment, with `t` in `[0, 1]`.
pub fn interpolate(segment: &KSegment, t: f64) -> [f64; 3] {
    [
        segment.start[0] + (segment.end[0] - segment.start[0]) * t,
        segment.start[1] + (segment.end[1] - segment.start[1]) * t,
        segment.start[2] + (segment.end[2] - segment.start[2]) * t,
    ]
}
