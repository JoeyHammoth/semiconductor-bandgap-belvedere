//! Acceptance tests for the EPM crate: Hermiticity, eigensolver agreement,
//! Gamma-point degeneracies, band-edge ordering and DOS convergence.

use bgo_epm::{
    band_edges, compute_dos, hamiltonian_ry, hermiticity_residual, lanczos_lowest_eigenvalues,
    symmetric_eigenvalues, Material, PlaneWaveBasis, CONVERGED_CUTOFF_SQUARED, DOS_CUTOFF_SQUARED,
    GAMMA, RYDBERG_EV, VALENCE_BANDS,
};

fn reference_number(source: &str, material: &str, key: &str) -> f64 {
    let marker = format!("\"{material}\"");
    let start = source
        .find(&marker)
        .unwrap_or_else(|| panic!("missing material {material}"));
    let tail = &source[start..];
    let key_marker = format!("\"{key}\"");
    let key_start = tail
        .find(&key_marker)
        .unwrap_or_else(|| panic!("missing key {key}"));
    let after_key = &tail[key_start + key_marker.len()..];
    let colon = after_key.find(':').expect("missing colon");
    let value = after_key[colon + 1..].trim_start();
    let end = value
        .find(|character: char| character.is_whitespace() || character == ',' || character == '}')
        .unwrap_or(value.len());
    value[..end]
        .trim()
        .parse()
        .expect("numeric reference value")
}

#[test]
fn basis_sizes_are_the_documented_plane_wave_counts() {
    assert_eq!(
        PlaneWaveBasis::new(Material::Si, CONVERGED_CUTOFF_SQUARED).len(),
        113
    );
    assert_eq!(
        PlaneWaveBasis::new(Material::Ge, CONVERGED_CUTOFF_SQUARED).len(),
        113
    );
    assert_eq!(
        PlaneWaveBasis::new(Material::Si, DOS_CUTOFF_SQUARED).len(),
        51
    );
}

#[test]
fn hamiltonian_is_real_symmetric() {
    let basis = PlaneWaveBasis::new(Material::Si, CONVERGED_CUTOFF_SQUARED);
    for k in [GAMMA, [0.25, 0.0, 0.0], [0.5, 0.5, 0.5]] {
        let matrix = hamiltonian_ry(Material::Si, k, &basis);
        let residual = hermiticity_residual(&matrix, basis.len());
        assert!(
            residual <= 1e-12,
            "hermiticity residual {residual:e} for k={k:?}"
        );
        for i in 0..basis.len() {
            for j in 0..basis.len() {
                assert_eq!(matrix[i * basis.len() + j], matrix[j * basis.len() + i]);
            }
        }
    }
}

#[test]
fn ql_solver_matches_known_symmetric_eigenvalues() {
    // Tridiagonal Toeplitz matrix with diagonal 2 and off-diagonal 1:
    // eigenvalues 2 - 2 cos(k pi / (n + 1)).
    let n = 5;
    let mut matrix = vec![0.0_f64; n * n];
    for i in 0..n {
        matrix[i * n + i] = 2.0;
        if i + 1 < n {
            matrix[i * n + i + 1] = 1.0;
            matrix[(i + 1) * n + i] = 1.0;
        }
    }
    let eigenvalues = symmetric_eigenvalues(&matrix, n);
    for (index, value) in eigenvalues.iter().enumerate() {
        let expected = 2.0 - 2.0 * (((index + 1) as f64) * std::f64::consts::PI / 6.0).cos();
        assert!(
            (value - expected).abs() <= 1e-12,
            "eigenvalue {index}: expected {expected}, got {value}"
        );
    }
    // Sum of eigenvalues equals the trace.
    let trace: f64 = eigenvalues.iter().sum();
    assert!((trace - 10.0).abs() <= 1e-10);
}

#[test]
fn gamma_point_degeneracies_are_reproduced_by_both_eigensolvers() {
    let basis = PlaneWaveBasis::new(Material::Si, CONVERGED_CUTOFF_SQUARED);
    let matrix = hamiltonian_ry(Material::Si, GAMMA, &basis);
    let ql = symmetric_eigenvalues(&matrix, basis.len());
    let lanczos = lanczos_lowest_eigenvalues(&matrix, basis.len(), 8);

    for (name, values) in [("ql", &ql), ("lanczos", &lanczos)] {
        // The top three valence bands (Γ25') are triply degenerate.
        let valence = [values[1], values[2], values[3]];
        let spread = valence.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - valence.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            spread <= 1e-7,
            "{name}: valence Γ25' splitting {spread:e} Ry is too large"
        );
        // The lowest conduction triplet (Γ15) is triply degenerate.
        let conduction = [values[4], values[5], values[6]];
        let spread = conduction.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - conduction.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            spread <= 1e-7,
            "{name}: conduction Γ15 splitting {spread:e} Ry is too large"
        );
    }
    for (index, (from_ql, from_lanczos)) in ql.iter().take(8).zip(&lanczos).enumerate() {
        let gap_ev = (from_ql - from_lanczos).abs() * RYDBERG_EV;
        assert!(
            gap_ev <= 1e-4,
            "band {index}: QL {from_ql} vs Lanczos {from_lanczos} ({gap_ev:e} eV)"
        );
    }
}

#[test]
fn lanczos_matches_ql_at_a_general_k_point() {
    let basis = PlaneWaveBasis::new(Material::Ge, CONVERGED_CUTOFF_SQUARED);
    let k = [0.3, 0.15, 0.0];
    let matrix = hamiltonian_ry(Material::Ge, k, &basis);
    let ql = symmetric_eigenvalues(&matrix, basis.len());
    let lanczos = lanczos_lowest_eigenvalues(&matrix, basis.len(), 8);
    for (index, (from_ql, from_lanczos)) in ql.iter().take(8).zip(&lanczos).enumerate() {
        let gap_ev = (from_ql - from_lanczos).abs() * RYDBERG_EV;
        assert!(
            gap_ev <= 5e-4,
            "band {index}: QL {from_ql} vs Lanczos {from_lanczos} ({gap_ev:e} eV)"
        );
    }
}

#[test]
fn band_edges_match_the_committed_epm_reference_within_tolerance() {
    let reference = include_str!("references/band_edges.json");
    let tolerance_ev = 0.1;
    let basis = PlaneWaveBasis::new(Material::Si, CONVERGED_CUTOFF_SQUARED);
    for material in [Material::Si, Material::Ge] {
        let basis = PlaneWaveBasis::new(material, CONVERGED_CUTOFF_SQUARED);
        let edges = band_edges(material, &basis, 40);
        let name = material.name();
        for (key, actual) in [
            ("indirect_gap_ev", edges.indirect_gap_ev),
            ("direct_gap_gamma_ev", edges.direct_gap_gamma_ev),
            ("gamma_l_gap_ev", edges.gamma_l_gap_ev),
            ("gamma_x_gap_ev", edges.gamma_x_gap_ev),
        ] {
            let expected = reference_number(reference, name, key);
            assert!(
                (actual - expected).abs() <= tolerance_ev,
                "{name} {key}: expected {expected} eV, got {actual:.4} eV"
            );
        }
        let expected_t = reference_number(reference, name, "cbm_t");
        assert!(
            (edges.cbm_t - expected_t).abs() <= 0.05,
            "{name} cbm_t: expected {expected_t}, got {}",
            edges.cbm_t
        );
    }
    // The converged basis is the one the reference was computed with; keep the
    // binding explicit so a basis change cannot pass silently.
    assert_eq!(basis.len(), 113);
    assert_eq!(VALENCE_BANDS, 4);
}

#[test]
fn band_edge_ordering_is_exact_for_si_and_ge() {
    let si_basis = PlaneWaveBasis::new(Material::Si, CONVERGED_CUTOFF_SQUARED);
    let si = band_edges(Material::Si, &si_basis, 40);
    assert_eq!(si.material, Material::Si);
    assert_eq!(si.cbm_label, "Δ");
    assert!(si.indirect_gap_ev < si.gamma_l_gap_ev);
    assert!(si.indirect_gap_ev < si.gamma_x_gap_ev);
    assert!(si.gamma_l_gap_ev < si.direct_gap_gamma_ev);
    assert!(si.l_minus_delta_ev > 0.0);

    let ge_basis = PlaneWaveBasis::new(Material::Ge, CONVERGED_CUTOFF_SQUARED);
    let ge = band_edges(Material::Ge, &ge_basis, 40);
    assert_eq!(ge.cbm_label, "L");
    assert!((ge.cbm_t - 1.0).abs() <= 1e-9);
    assert!(ge.indirect_gap_ev <= ge.gamma_x_gap_ev);
    assert!(ge.gamma_x_gap_ev < ge.direct_gap_gamma_ev);
    assert!(ge.l_minus_delta_ev < 0.0);
}

#[test]
fn dos_is_normalised_and_converged_with_k_point_count() {
    let basis = PlaneWaveBasis::new(Material::Si, DOS_CUTOFF_SQUARED);
    let coarse = compute_dos(Material::Si, &basis, 6, 8, 0.4, 200);
    let fine = compute_dos(Material::Si, &basis, 8, 8, 0.4, 200);
    assert_eq!(coarse.k_points, 216);
    assert_eq!(fine.k_points, 512);
    assert_eq!(coarse.energies_ev.len(), 200);
    for (name, dos) in [("coarse", &coarse), ("fine", &fine)] {
        assert!(
            (dos.integral - 1.0).abs() <= 0.01,
            "{name} DOS integral {} is not 1 within 1%",
            dos.integral
        );
    }
    let drift =
        (fine.mean_energy_ev - coarse.mean_energy_ev).abs() / coarse.mean_energy_ev.abs().max(1e-9);
    assert!(
        drift <= 0.01,
        "DOS mean-energy drift {drift:.4} exceeds 1% (coarse {}, fine {})",
        coarse.mean_energy_ev,
        fine.mean_energy_ev
    );
}
