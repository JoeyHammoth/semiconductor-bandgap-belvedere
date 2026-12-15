//! Generate `web/static/data/epm-bands.json`, the recorded lowest-path
//! fallback for S7 when WASM is unavailable.
//!
//! Run from the repository root:
//!     cargo run --release -p bgo-epm --example epm_precomputed

use bgo_epm::{
    band_edges, bands_along_path, compute_dos, sample_k_path, vbm_at_gamma_ev, Material,
    PlaneWaveBasis, CONVERGED_CUTOFF_SQUARED, DOS_CUTOFF_SQUARED, K_PATH_LABELS,
};
use bgo_physics::units::{BOLTZMANN, ELEMENTARY_CHARGE};
use bgo_physics::{chromaticity, cie_xyz, encode_srgb, linear_srgb_from_xyz, Xyz};

fn list(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn emission_colour(gap_ev: f64, temperature_k: f64) -> (bool, f64, f64, f64, f64, f64) {
    let fwhm_ev = 1.8 * BOLTZMANN * temperature_k / ELEMENTARY_CHARGE;
    let sigma_ev = fwhm_ev / 2.354_820_043_16;
    let mut xyz = Xyz {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    for wavelength in 380..=780 {
        let energy_ev = 1239.84 / wavelength as f64;
        let z = (energy_ev - gap_ev) / sigma_ev;
        let weight = (-0.5 * z * z).exp();
        let matching = cie_xyz(wavelength as f64);
        xyz.x += weight * matching.x;
        xyz.y += weight * matching.y;
        xyz.z += weight * matching.z;
    }
    match chromaticity(xyz) {
        Some(point) if xyz.y > 1e-12 => {
            let srgb = encode_srgb(linear_srgb_from_xyz(xyz));
            (true, point.x, point.y, srgb.r, srgb.g, srgb.b)
        }
        _ => (false, 0.0, 0.0, 0.93, 0.24, 0.46),
    }
}

fn varshni(eg0: f64, alpha: f64, beta: f64, temperature_k: f64) -> f64 {
    eg0 - alpha * temperature_k * temperature_k / (temperature_k + beta)
}

fn material_json(name: &str, gap_params: (f64, f64, f64)) -> String {
    let material = Material::from_name(name).expect("known material");
    let basis = PlaneWaveBasis::new(material, CONVERGED_CUTOFF_SQUARED);
    let points = sample_k_path(8);
    let vbm_ev = vbm_at_gamma_ev(material, &basis);
    let band_count = 8usize;
    let bands = bands_along_path(material, &basis, &points, band_count, vbm_ev);
    let path_distance: Vec<f64> = points.iter().map(|point| point.distance).collect();
    let mut path_label_indices = Vec::new();
    for (index, point) in points.iter().enumerate() {
        if point.label_index.is_some() {
            path_label_indices.push(index);
        }
    }
    let edges = band_edges(material, &basis, 64);
    let wavelength_nm = Material::wavelength_nm(edges.indirect_gap_ev);
    let dos_basis = PlaneWaveBasis::new(material, DOS_CUTOFF_SQUARED);
    let dos = compute_dos(material, &dos_basis, 5, band_count, 0.35, 180);
    let dos_energies: Vec<f64> = dos
        .energies_ev
        .iter()
        .map(|energy| energy - vbm_ev)
        .collect();
    let label_indices: Vec<String> = path_label_indices
        .iter()
        .map(|index| index.to_string())
        .collect();
    let labels: Vec<String> = K_PATH_LABELS
        .iter()
        .map(|label| format!("\"{label}\""))
        .collect();
    let (eg0, alpha, beta) = gap_params;
    let mut colour_rows = Vec::new();
    for temperature in (220..=400).step_by(10) {
        let gap = varshni(eg0, alpha, beta, temperature as f64);
        let wavelength = Material::wavelength_nm(gap);
        let (visible, x, y, r, g, b) = emission_colour(gap, temperature as f64);
        colour_rows.push(format!(
            "        {{\"temperature_k\": {temperature}, \"gap_ev\": {gap:.6}, \"wavelength_nm\": {wavelength:.3}, \"visible\": {visible}, \"x\": {x:.6}, \"y\": {y:.6}, \"r\": {r:.6}, \"g\": {g:.6}, \"b\": {b:.6}}}"
        ));
    }
    format!(
        r#"    "{name}": {{
      "material": "{name}",
      "lattice_constant_angstrom": {lattice:.3},
      "path_distance": [{path_distance}],
      "path_label_indices": [{label_indices}],
      "path_label_names": [{labels}],
      "bands_ev": [{bands}],
      "point_count": {point_count},
      "band_count": {band_count},
      "plane_wave_count": {plane_waves},
      "indirect_gap_ev": {indirect:.6},
      "direct_gap_gamma_ev": {direct:.6},
      "gamma_l_gap_ev": {gamma_l:.6},
      "gamma_x_gap_ev": {gamma_x:.6},
      "cbm_label": "{cbm_label}",
      "cbm_k_fractional": [{cbm_k}],
      "cbm_t": {cbm_t:.6},
      "l_minus_delta_ev": {l_minus_delta:.6},
      "wavelength_nm": {wavelength_nm:.3},
      "infrared": {infrared},
      "dos_energies_ev": [{dos_energies}],
      "dos_density_per_ev": [{dos_density}],
      "dos_integral": {dos_integral:.9},
      "dos_mean_energy_ev": {dos_mean:.6},
      "dos_grid": {dos_grid},
      "dos_k_points": {dos_k_points},
      "dos_plane_wave_count": {dos_pw},
      "dos_broadening_ev": {dos_broadening:.6},
      "colour_table": [
{colour_table}
      ]
    }}"#,
        lattice = material.parameters().lattice_constant_angstrom,
        path_distance = list(&path_distance),
        label_indices = label_indices.join(", "),
        labels = labels.join(", "),
        bands = list(&bands),
        point_count = points.len(),
        band_count = band_count,
        plane_waves = basis.len(),
        indirect = edges.indirect_gap_ev,
        direct = edges.direct_gap_gamma_ev,
        gamma_l = edges.gamma_l_gap_ev,
        gamma_x = edges.gamma_x_gap_ev,
        cbm_label = edges.cbm_label,
        cbm_k = list(&edges.cbm_k_fractional),
        cbm_t = edges.cbm_t,
        l_minus_delta = edges.l_minus_delta_ev,
        wavelength_nm = wavelength_nm,
        infrared = wavelength_nm > 780.0,
        dos_energies = list(&dos_energies),
        dos_density = list(&dos.density_per_ev),
        dos_integral = dos.integral,
        dos_mean = dos.mean_energy_ev - vbm_ev,
        dos_grid = dos.grid,
        dos_k_points = dos.k_points,
        dos_pw = dos_basis.len(),
        dos_broadening = dos.broadening_ev,
        colour_table = colour_rows.join(",\n"),
    )
}

fn main() {
    let mut locus = Vec::new();
    for wavelength in (380..=700).step_by(2) {
        if let Some(point) = chromaticity(cie_xyz(wavelength as f64)) {
            locus.push(point.x);
            locus.push(point.y);
        }
    }
    let mut reference_rows = Vec::new();
    let (eg0, alpha, beta) = (2.04, 7.021e-4, 1108.0);
    for temperature in (220..=400).step_by(10) {
        let gap = varshni(eg0, alpha, beta, temperature as f64);
        let wavelength = 1239.84 / gap;
        let (visible, x, y, r, g, b) = emission_colour(gap, temperature as f64);
        reference_rows.push(format!(
            "      {{\"temperature_k\": {temperature}, \"gap_ev\": {gap:.6}, \"wavelength_nm\": {wavelength:.3}, \"visible\": {visible}, \"x\": {x:.6}, \"y\": {y:.6}, \"r\": {r:.6}, \"g\": {g:.6}, \"b\": {b:.6}}}"
        ));
    }
    println!(
        r#"{{
  "schema_version": 1,
  "synthetic": false,
  "note": "Recorded EPM output from bgo-epm for S7. Used only when the WASM core cannot load; the page labels it as the precomputed path. The model gaps are literature Varshni parameters, not measurements.",
  "generated_by": "cargo run --release -p bgo-epm --example epm_precomputed",
  "plane_wave_basis": {cutoff},
  "dos_plugin_basis": {dos_cutoff},
  "kpath": "Gamma-X-W-L-Gamma-K",
  "materials": {{
{si},
{ge}
  }},
  "visible_reference": {{
    "note": "Illustrative direct-gap visible LED (E_g(300 K) about 2.0 eV) with the Si Varshni temperature coefficients; not Si or Ge.",
    "eg0_ev": {ref_eg0},
    "alpha_ev_per_k": {ref_alpha},
    "beta_k": {ref_beta},
    "temperature_table": [
{ref_rows}
    ]
  }},
  "locus_xy": [{locus}]
}}"#,
        cutoff = CONVERGED_CUTOFF_SQUARED,
        dos_cutoff = DOS_CUTOFF_SQUARED,
        si = material_json("Si", (1.1557, 7.021e-4, 1108.0)),
        ge = material_json("Ge", (0.7412, 4.56e-4, 210.0)),
        ref_eg0 = eg0,
        ref_alpha = alpha,
        ref_beta = beta,
        ref_rows = reference_rows.join(",\n"),
        locus = list(&locus),
    );
}
