# Inference and validation

## Engines

| Engine | Role | Tier |
|---|---|---|
| MCLMC | in-browser sampler: unit-norm velocity, built-in energy diagnostic, no tree building | T1 |
| Nested sampling | evidence `ln Z`, Bayes factors, Occam penalty | T1 |
| NPE (spline flow) | millisecond amortised posteriors, with SBC, TARP and OOD checks | T1 |
| SVGD | deterministic particle inference, visual and educational | T2 |
| Sinkhorn / sliced W2 | posterior comparison and morphing | T2 |
| UKF + RTS | latent junction temperature and marginal likelihood | T2 |
| Hankel-DMDc | data-driven thermal time constants | T2 |

NumPyro NUTS is the offline ground truth, never the shipped sampler. There is a dual-averaging HMC fallback if MCLMC proves fragile.

## Why microcanonical

The posterior is low-dimensional and smooth but strongly correlated. MCLMC keeps dynamics on a constant-energy surface, so energy conservation is a live diagnostic and adaptation is simple. That is fewer lines to audit than NUTS, and it makes a better talking point than a black-box sampler.

## Diagnostics are gates, not decoration

The "converged" badge requires split R-hat, bulk ESS and energy error to pass. A failed diagnostic hides the badge. The energy-error trace is rendered as an oscilloscope during sampling.

## Model comparison

Evidence (`ln Z`) and PSIS-LOO answer different questions: evidence is prior-sensitive and penalises complexity automatically; LOO is predictive. When they disagree, the ledger says so and shows prior sensitivity. `M2` versus `M2b` is expected to be indistinguishable over a 270–380 K window, which is a result, not a failure.

## Validation

Each claim has a test, a tolerance and an evidence location in [`docs/validation.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/validation.md). Headline rows:

| Claim | Tolerance | Status |
|---|---|---|
| AD derivatives vs finite differences | 1e-8 (first), 1e-6 (second) | verified (unit) |
| MCLMC vs NUTS on simulated M0–M4 | mean ≤ 0.05 σ, sd ≤ 0.10 σ | verified (CI; all six cases) |
| Nested sampling vs closed form | ≤ 0.2 nats | verified (integration) |
| Nested sampling vs dynesty | ≤ 0.3 nats | verified (integration) |
| SBC rank uniformity | chi-square p > 0.01 | verified (0.936, 0.998) |
| TARP coverage | max deviation ≤ 0.03 | verified (0.021) |
| OOD detector on a shifted design | TPR ≥ 0.9, FPR ≤ 0.02 | verified (1.00, 0.01) |
| Fisher inverse vs posterior covariance | ≤ 10% diagonal, ≤ 0.1 correlation | verified (max 2.3% sd) |
| D-optimal design vs an even sweep | win rate reported | verified (120/120 wins) |
| EIG vs the analytic mutual information | within two Monte Carlo standard errors | verified (largest gap 0.035 bits) |
| Sinkhorn vs exact 1D transport | ≤ 1e-6 after convergence | verified (6.9e-18 at `epsilon = 1e-3`) |
| S5 paths hit both endpoints | bit-identical; linear in `t` | verified (unit) |
| Thermal twin: UKF/RTS, GP, Matérn, DMDc, grey-box | tolerances in the table | verified (unit + CI e2e; Chromium, Firefox, WebKit) |
| Cross-browser matrix | every route asserted on all three engines | verified (CI; Chromium, Firefox, WebKit) |
| Forced degradation paths (§6.7) | hero chain, S3 WASM fallback, S7 EPM/lattice chains, core story without WebGPU/WebGL2/WASM | verified (CI; remaining gaps in [#150](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/150) and [#7](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/7)) |
| M0 reproduces report Table 1 | within report uncertainty | **unavailable** — recordings lost |
| Si/Ge band edges vs literature EPM | ≤ 0.1 eV | verified (unit; 113-plane-wave Cohen–Bergstresser basis, Si 0.824 eV, Ge 0.956 eV) |
| M2b Bose–Einstein reference | R-hat < 1.01, ESS > 400, zero divergences | verified (NUTS; committed `train/references/m2b.json`, synthetic observations) |
| Varshni vs Bose–Einstein comparison | synthetic flag, derived verdict, max Pareto-k ≤ 0.7, zero divergences | verified (artifact + unit; `gap-models.json`, ΔELPD 1.89 ± 5.65 = 0.33 SE, indistinguishable; `ln Z` not estimated) |
| S7 bands, DOS, IR badge and degradation paths | bands/DOS tables match the drawing; EPM full → reduced → precomputed; WebGPU → WebGL2 → SVG | verified (CI e2e; Chromium, Firefox, WebKit; WebGL2 lattice branch Chromium-only because headless Firefox/WebKit CI builds expose no WebGL2 context) |
| Conformal coverage | within 2% of nominal | verified (max deviation 1.15 pp across 8 levels; split conformal and CQR, 5,000 calibration + 15,000 held-out synthetic runs; committed `conformal-coverage.json` and `/npe/` dial) |

**Verified means a test ran and its evidence is committed.** **Pending** means the test does not exist yet. **Unavailable** means the input needed to make the claim no longer exists. Nothing on the site may claim a result this table has not measured.

## Calibration honesty

NPE is shown with its calibration evidence, not just its speed: SBC rank histograms, TARP coverage, and an out-of-distribution warning based on the embedding distance. An instant posterior that is miscalibrated is worse than no instant posterior. The shipped model is local: it is certified for `E_g ∈ [0.90, 1.10] eV` and `ln B ∈ [4.5, 6.5]`, and outside that box the OOD gate rejects the input.
