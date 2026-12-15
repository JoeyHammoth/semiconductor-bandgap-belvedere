# Physics and models

## Forward model

```text
V = I·R_s + n·V_T·ln(I / I_s(T) + 1),        V_T = kT/q
I_s(T) = B·T^η·exp( −E_g(T) / (n_a·k·T) )
```

Ideal limit (`n = n_a = 1`, `R_s = 0`, `I ≫ I_s`):

```text
V(T) = (kT/q)·[ln(I/B) − η·ln T] + E_g(T)/q
```

With `η = 0` and constant `E_g`, this is the lab's straight line. **That condition is the whole argument**: the intercept equals `E_g/q` only under those assumptions, and the project measures how far the real data sits from them.

## Gap models

Varshni: `E_g(T) = E_g(0) − αT²/(T+β)`

Bose–Einstein (single effective phonon, Viña et al. 1984): `E_g(T) = E_B − a_B[1 + 2/(exp(Θ_B/T) − 1)]`

The two are alternatives, not nested, and are compared by evidence and out-of-sample prediction.

## Model variants

| ID | Description |
|---|---|
| M0 | lab model: linear `V`–`T`, ideal diode |
| M1 | + prefactor `T^η` |
| M2 | + Varshni gap |
| M2b | Bose–Einstein gap instead of Varshni |
| M3 | + ideality `n` |
| M4 | + series resistance `R_s` |
| M5 | + sensor lag / latent junction temperature |
| M6 | + state-space GP discrepancy |

## The audit

The report reads the straight-line intercept as the gap and compares against 1.12 eV (Si) and 0.67 eV (Ge). Those are **room-temperature** gaps, while the fit's intercept is an extrapolation to `T = 0`. The Varshni `α = 7.02×10⁻⁴ eV/K, β = 1108 K` pair is usually quoted with `E_g(0) ≈ 1.16 eV`, not 1.12 eV.

So public copy says "the fitted intercept", never "the band gap at 0 K", and the landing page puts the intercept, the 0 K gap and the room-temperature gap side by side. Varshni curvature alone puts the chord extrapolation 37–43 mV above the true 0 K gap over 300–383 K, and a temperature-dependent prefactor adds about 29 mV per unit η.

The audit note is [`docs/physics-audit.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/physics-audit.md).

## The sloppy direction

Over a 60–100 K window, `E_g`, `ln B` and `η` are nearly collinear. S4 draws the Fisher spectrum that shows it, and S8 recommends the measurement that would break it. The S5 scene makes the same point by transport: freeing `η` widens the `E_g` marginal by about 26× at the synthetic design it uses.

## Colour

`λ[nm] = 1239.84 / E[eV]`. Spectra become sRGB through the analytic CIE 1931 fit (Wyman, Sloan and Shirley 2013). Si and Ge gaps are infrared, so they render in false colour with an explicit badge rather than a fake visible colour. The visible reference point in the CIE diagram is labelled illustrative and uses Si-like temperature coefficients; it is not Si or Ge. The `n_i(T)` link is labelled illustrative, not derived, and the EPM gap is a fixed-lattice model value, not a room-temperature device gap.

## What is implemented

`bgo-physics` holds the thermal voltage, unit conversions, photon wavelength, the Varshni and Bose–Einstein gaps, the ideal constant-current voltage, the implicit diode equation through Lambert W, and the CIE/sRGB conversion, with host tests. `bgo-infer` holds M0–M6 forward models, MCLMC, nested sampling, SVGD and the diagnostics. `bgo-info`, `bgo-ot` and `bgo-ssm` hold the Fisher, transport and state-space work the scenes use. `bgo-epm` holds the real-symmetric empirical pseudopotential Hamiltonian for Si and Ge on the 113-plane-wave Cohen–Bergstresser basis, tridiagonal QL and block Lanczos eigensolvers, the Γ–X–W–L–Γ–K path, band-edge extraction and a normalised DOS; S7 uses it through the worker and falls back to committed precomputed tables.
