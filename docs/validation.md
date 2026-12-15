# Validation plan

Nothing on the site is allowed to claim more than this document has measured. Each row states the claim, the test, the tolerance and where the evidence lives. A row is only marked **verified** when a CI run or committed reference artifact backs it.

Status legend: **pending** (no implementation yet), **wired** (test exists, no reference artifact yet), **verified** (measured, artifact committed), **unavailable** (the input needed for the claim no longer exists).

## 1. Regression against the source report

| Claim | Test | Tolerance | Status |
|---|---|---|---|
| M0 least-squares fit recovers a synthetic straight line | `cargo test -p bgo-physics fit::` | ≤ 1e-12 on intercept and slope | verified (unit) |
| M0 reproduces report Table 1 intercepts (Ge 0.646, Si 1.002, red 2.030, blue 2.796, green 2.303 eV) | none — requires the five lost recordings | n/a | unavailable (original logs lost) |
| Report Table 1 percentage errors recompute from its stated values | `cargo test -p bgo-physics --test report_arithmetic` | ≤ 0.01 percentage point | verified (unit) |
| Report wavelengths round from the measured gaps, except red | same test | blue/green ≤ 1 nm; red 613 vs 610.76 flagged | verified (unit) |
| The straight-line intercept is neither the 0 K nor the room-temperature gap | [`docs/physics-audit.md`](physics-audit.md) §3–4 + `scripts/physics-audit.py` | qualitative, citation-backed | verified (note) |

Table 1 intercept reproduction is not pending: it is **unavailable**. No authentic runs exist, and no reconstructed data will be used to manufacture a pass. See [`docs/data.md`](data.md) and [`docs/adr/0006-no-recorded-dataset.md`](adr/0006-no-recorded-dataset.md).

## 2. Physics and automatic differentiation

| Claim | Test | Tolerance | Status |
|---|---|---|---|
| AD first and second derivatives are exact | `cargo test -p bgo-ad`; seeded property tests vs five-point differences | rel. error ≤ 1e-8 (first), ≤ 1e-6 (second) | verified (unit) |
| Ideal limit reduces to the lab equation | `cargo test -p bgo-physics diode::tests::ideal_limit` | ≤ 1e-12 V | verified (unit) |
| `W(z)` satisfies `W·e^W = z` | `cargo test -p bgo-physics lambert_w::`; both branches, large and near-zero arguments | ≤ 1e-12 relative | verified (unit) |
| Lambert W reproduces the implicit diode equation | `cargo test -p bgo-physics diode::tests::lambert_form` | ≤ 1e-12 V | verified (unit) |
| Gap models return `E_g(0)` at 0 K and the audited values at 300 K | `cargo test -p bgo-physics gap::` | ≤ 5e-5 eV | verified (unit) |
| CIE fit and sRGB conversion follow the cited approximation | `cargo test -p bgo-physics colour::` | 555 nm y ±0.01; equal-energy white ±5e-4; 6500 K ±0.01 of D65 | verified (unit) |
| Two-current identity holds on noiseless data | `cargo test -p bgo-physics diode::tests::two_current` | ≤ 1e-10 V | verified (unit) |
| Hamiltonian is real symmetric | `cargo test -p bgo-epm --test epm_validation hamiltonian_is_real_symmetric` | ≤ 1e-12 | verified (unit; residual is exactly 0 on the 113-plane-wave Si basis at Γ, X and L) |

## 3. Samplers

| Claim | Test | Tolerance | Status |
|---|---|---|---|
| MCLMC matches NUTS on simulated M0–M4 | `cargo test -p bgo-infer --test reference_posteriors`; production defaults (4 chains, 5000 warmup, 4000 draws, target 0.995, 16 mean trajectory steps) against the committed NumPyro summaries | mean ≤ 0.05 σ, sd ≤ 0.10 σ, max correlation difference ≤ 0.10 | verified (CI; all six cases) |
| Coverage is nominal | 200+ simulated replications | 95% interval covers in 93–97% | pending |
| Nested sampling `ln Z` is correct | `cargo test -p bgo-infer --test nested_evidence`; closed-form Gaussian evidence | ≤ 0.2 nats | verified (integration) |
| Nested sampling agrees with `dynesty` | same test against committed [`tests/references/nested_gaussian_dynesty.json`](../crates/bgo-infer/tests/references/nested_gaussian_dynesty.json) | ≤ 0.3 nats | verified (integration; dynesty 2.1.5) |
| Replicate scatter matches theory | same test; six fixed seeds | observed sd within 0.5–2× of `sqrt(H/N)` | verified (integration) |
| Diagnostics are honest | `cargo test -p bgo-infer --test diagnostics_contract`; deliberately broken chains | R-hat/ESS/energy/divergence gates fail the converged badge | verified (unit) |
| M2 fixed-point target matches NumPyro | `cargo test -p bgo-infer --test target_parity`; latent transform, AD gradient and one log-density difference | gradient rel. error ≤ 1e-5; log-density difference ≤ 1e-5 | verified (unit) |
| M0–M4 reproduce from config + seed | `uv run pytest`; regenerate with `--all`; `uv run python -m bgo_train.reference --check`; `--compare` against the committed directory | config/seed hashes match; every summary has zero divergences, R-hat < 1.01, ESS > 400; refresh shifts stay within 4 Monte Carlo standard errors per quantity, never tighter than 0.05 sd (mean/quantiles), 10% (sd) or 0.02 (correlation) | verified (committed references + tolerance tests) |
| Energy-error trace is the recorded gate input | `cargo test -p bgo-wasm`; sampler trace is finite and has one value per post-warmup draw | trace length matches draws; no fabricated samples | verified (unit) |
| Posterior predictive is generated from posterior draws | `cargo test -p bgo-wasm`; M0 predictive intervals and S1 lines | finite values; q05 ≤ median ≤ q95; line count matches request | verified (unit) |
| Report-anchored cases are visibly synthetic | manifest and per-case `synthetic`, `anchor.label`, and notes | no measured-data or Table 1 reproduction claim | verified (committed references) |
| No reconstructed or hash-pinned raw run | manifest records config/seed hashes only; `data/manifest.json` remains empty | no data hash, no `data/raw` output | verified (audit + references) |

Phase 1 validation is simulation-only. The original recordings were lost (ADR 0006), so report-anchored synthetic cases are labelled and are not a real-data comparison.

The S5 NPE is a **local, report-anchored M0 amortised model**, not a calibrated surrogate for the full broad M0 prior. Its committed SBC/TARP/OOD report only certifies the local prior box `E_g ∈ [0.90, 1.10] eV`, `ln B ∈ [4.5, 6.5]`; outside it the OOD gate must reject the input. This limitation is visible on the page and is not hidden by the calibration badge.

A full-prior retrain was attempted on 2026-11-26 with the MCLMC prior (`E_g ∈ [0.05, 3.5]`, `ln B ~ Normal(8, 8)` clipped to `[−30, 30]`), 80,000 simulations and 12,000 steps. It **failed** the gate: SBC p-values were 0.054 and 3.6e-11, TARP passed at 0.023, and OOD TPR was 0.00. A second retry on 2026-11-27 used a 6-layer rational-quadratic spline flow (80,000 simulations, 8,000 steps, 59,250 weights); it also failed, with SBC p-values 3.3e-50 and 6.6e-10, TARP 0.023, and OOD TPR 0.00. Neither artifact was committed; the local verified model remains the shipped NPE. The experiments are recorded here so the broad-prior claim is not resurrected by a weaker test.

Nested sampling replaces a live point with a draw from the **uniform prior restricted to the likelihood threshold**, not from the likelihood-weighted posterior. The fixed-threshold tests check that this draw preserves uniform constrained means; the integration test checks the closed-form 2D Gaussian, the committed dynesty run and replicate scatter together.

Reference refresh is a **tolerance-aware** comparison, not a byte-identical diff, and the tolerance scales with the sampler's own Monte Carlo error. For each mean, quantile, standard deviation and correlation, `--compare` computes the standard error of the difference between two independent runs from the smaller ESS of the two and, for quantiles, the local density estimated from the neighbouring committed quantile. A shift passes within 4 of those standard errors. The quantile density is a second-order difference over the three nearest committed levels, so the reference summarises nine (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99): with five levels the tails had to use a two-point secant over 0.20 of probability, which overestimated the density by more than a factor of two on a Gaussian and understated the error. The 1% and 99% levels are reported but not compared — a 2000-draw reference has about twenty draws beyond them, so their own Monte Carlo error is too large for a 4σ tripwire. The former constants — 0.05 sd for means and quantiles, 10% for standard deviations, 0.02 for correlations — remain as a floor, so the gate is never stricter than it was.

The earlier fixed limits were below the noise they were measuring: at 4 chains by 2000 draws, two runs differ by ~0.041 sd at the 5th percentile (1.2σ against the old 0.05 limit) and by ~0.033 in a weak correlation (0.6σ against 0.02), so the scheduled job reported drift from ordinary scatter ([#82](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/82)). Two dispatches of the same commit produced 51 and 50 violations with only 8 lines in common, which is the signature of noise rather than a moved posterior. Engine or config changes, failed diagnostics or genuinely larger shifts still fail the scheduled workflow. This does not relax the sampler-parity acceptance criteria.

The design §6.7 degradation matrix describes target paths, not all of which ship yet. Shipped paths are verified by forced-fallback tests in `web/tests/fallbacks.spec.ts`: the hero chain (WebGPU → WebGL2 → static SVG), SVGD with WebGPU absent (WASM pairwise, 192 particles ≤ 256), and the core story plus published numbers with WebGPU, WebGL2 and WASM absent (landing static readout/table, story, ledger, infer provenance, `/npe` coverage dial). The remaining levels — SVGD WebGPU kernels and precomputed replay, inference fewer-chain or precomputed posteriors, 3D renderer fallbacks and band-structure fallbacks — are tracked in [#150](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/150) and [#7](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/7); they are marked **pending**, not verified.

## 4. Sloppiness and information geometry

| Claim | Test | Tolerance | Status |
|---|---|---|---|
| Fisher inverse matches posterior covariance | `cargo test -p bgo-info --test fisher_validation` against the committed M0 NUTS reference; committed table in [`fisher_m0_comparison.json`](../crates/bgo-info/tests/references/fisher_m0_comparison.json) | ≤ 10% on diagonal, ≤ 0.1 on correlations | verified (integration; max 2.3% sd, 0.0037 correlation) |
| Cramér–Rao bound respected | same test; 400 repeated M0 fits | empirical/Fisher sd in 0.9–1.1; correlation within 0.01 | verified (integration) |
| D-optimal design beats an even sweep | `cargo test -p bgo-info --test d_optimal_benchmark`; 120 simulated M0 cases, committed [`d_optimal_benchmark.json`](../crates/bgo-info/tests/references/d_optimal_benchmark.json) | win rate reported; every failure listed | verified (integration; 120/120 wins, mean CRLB `eg_ev` sd ratio 0.866, zero failures; determinism and tie-break covered by the unit tests) |
| Nested-Monte-Carlo EIG matches the analytic mutual information | `cargo test -p bgo-info --test eig_benchmark`; a 12-candidate M0 grid against the same linear-Gaussian analytic value, committed [`eig_benchmark.json`](../crates/bgo-info/tests/references/eig_benchmark.json) | every candidate within two Monte Carlo standard errors; fixed seed reproduces the artifact exactly | verified (integration; largest gap 0.035 bits against a widest standard error of 0.045 bits, zero candidates outside; 0.13–0.54 bits across the grid) |
| EIG reports its own Monte Carlo error and uses common random numbers | `cargo test -p bgo-info eig::` | the standard error comes from the outer draws' spread; two candidates with the same sensitivity row return bit-identical values | verified (unit) |
| A candidate already measured contributes zero information | `cargo test -p bgo-info eig::`; the same candidate is also present in the committed artifact's start design | exactly zero bits, no double-counted setpoint | verified (unit + committed artifact; 2 duplicates) |
| The EIG grid evaluation is cheap enough for S8 to budget | `cost` block of [`eig_benchmark.json`](../crates/bgo-info/tests/references/eig_benchmark.json) | 12 candidates × 256 outer × 4 inner × 1024 marginal draws measured, with the per-candidate cost recorded | verified (integration; 163 ms per candidate in a debug test build on the recording machine, 1.96 s for the grid; S8 must re-measure a release WASM build) |
| The bare prior is not usable for EIG at the M0 signal-to-noise ratio | `wide_prior_probe` in the same artifact; the nested estimator is rerun from the campaign prior rather than the narrowed belief | recorded, not asserted: the gap measures why the recommender passes the belief | verified (integration; 28.9 ± 6.4 bits against an analytic 9.9, a bias of +19 bits) |

## 5. Optimal transport, SVGD, calibration

| Claim | Test | Tolerance | Status |
|---|---|---|---|
| Sinkhorn matches exact 1D transport | `cargo test -p bgo-ot sinkhorn`; analytic five-point fixture whose reference is the sorted pairing | ≤ 1e-6 after convergence | verified (unit; 6.9e-18 gap at `epsilon = 1e-3`, marginals ≤ 1e-9, gap falls monotonically from 1.3e-1 at `epsilon = 0.5`, a hard `epsilon` returns `converged = false`) |
| The Sinkhorn sweep is cache-friendly and does not re-measure the residual every sweep | paired A/B of the original and rewritten kernels in one release binary, seven alternating runs at 64 and 200 particles | no slower than the original, with the same sweep count | verified (local release; 1.31× at 64 particles, 1.33× at 200 and 1.24× at `epsilon = 5e-3`, medians, on a machine at load average 79 on 16 cores — the recording machine, not a dedicated runner) |
| S5 paths hit both endpoint sets exactly and move at constant speed | `cargo test -p bgo-ot interpolate`; the Sinkhorn five-point fixture and a pure-shift identity plan | endpoints bit-identical; distance to the target falls linearly in `t` to ≤ 1e-15 | verified (unit; the last frame is the matched target set, an exact tie breaks to the lowest target index, and the same plan reproduces the same paths) |
| A 1,000-particle path fits the scene's frame budget | same test; 1,000 particles, 61 frames, measured in the test that ships | per-frame cost reported and under 16 ms | verified (release 0.025 ms per frame, debug 0.291 ms per frame on the recording machine) |
| S5 transports the engine's M0 particles onto M1 and reports the coupling's cost | `cargo test -p bgo-wasm the_morph_paths_are_the_engine_interpolation`; 500 particles, 41 frames | marginals ≤ 1e-6; frame 0 is the source cloud bit for bit; every particle lands on a target particle bit for bit | verified (unit; 36 sweeps, marginal error 9.8e-7, W2 1.88 pooled sd, E_g sd 0.41 → 10.85 meV, ln B sd 0.014 → 2.63) |
| S5 draws the engine path and states which models it uses | Playwright `/explore/` (Chromium, Firefox, WebKit); `morph`, `morph-w2`, `morph-frame`, `morph-table`, `morph-progress` | the last frame is the engine's 41st; W2 labelled as the coupling's cost; both clouds named; axe clean | verified (CI e2e + a11y on all three engines) |
| Sliced-W2 noise floor is quantified | `cargo test -p bgo-ot`; Playwright S3 on all three engines | bootstrap over random projections; reported with the point estimate | verified (unit + CI e2e on all three engines) |
| SVGD converges on a Gaussian | `cargo test -p bgo-infer svgd` | mean within 0.05 σ; variance bias reported separately | verified (unit) |
| NPE matches the JAX reference and Rust golden vectors | `cargo test -p bgo-nn`; `python -m bgo_train.npe --check` | ≤ 1e-5 relative on log-prob | verified (unit + committed artifact) |
| SBC is uniform for the local M0 flow | 1000 synthetic simulations, 100 draws each; `web/static/data/npe-calibration.json` | chi-square p > 0.01 (observed 0.936 and 0.998) | verified (committed artifact) |
| TARP coverage is nominal for the local M0 flow | α grid 0.1–0.9 | max deviation ≤ 0.03 (observed 0.021) | verified (committed artifact) |
| OOD detector flags a shifted design | 300 shifted simulations; committed calibration report | TPR ≥ 0.9, FPR ≤ 0.02 (observed 1.00, 0.01) | verified (committed artifact) |
| Conformal coverage is nominal | `cargo test -p bgo-infer --test conformal_coverage`; `cd train && uv run python -m bgo_train.conformal --check`; committed [`conformal-coverage.json`](../web/static/data/conformal-coverage.json) | within 2 percentage points of nominal across 8 levels for both wrappers | verified (committed artifact; observed max deviation 1.15 pp on 5,000 calibration and 15,000 held-out synthetic runs) |

The conformal wrappers are split conformal on a linear-predictor voltage at the last sweep point and conformalised quantile regression on the local flow's central 90% `E_g` interval. Coverage is marginal and assumes calibration and evaluation runs are exchangeable; the artifact and the `/npe/` coverage dial state that assumption, and no guarantee is claimed for a shifted design, prior or model. The calibration/evaluation split is one seeded permutation of 20,000 runs and is never reused. `/npe/` shows the dial with an accessible table.

The S5 target model is **M1** (the `T^η` prefactor), not the M4 named in the scene's issue. `observation_jacobian_reported` supports M0 and M1 only: M2–M4 parameterise their latent vectors through a transform, so a reported-coordinate Jacobian for them would mix latent and reported derivatives and make the two clouds incomparable. Both S5 clouds come from the same seven-point design and the same nominal 1.05 eV and ln B = 5.5, so the transport shows the effect of freeing η and nothing else. The page says so where the reader meets the numbers, and the deviation is recorded in the issue rather than hidden behind an M4 label.

The S5 paths are the coupling's **hard assignment**: each source particle follows the target it sends most of its mass to. That is what makes both endpoints exact, and it is why the page reports the coupling's `sqrt(<plan, cost>)` and the assignment's own distance separately instead of calling them the same number.

## 6. State space and band structure

| Claim | Test | Tolerance | Status |
|---|---|---|---|
| UKF matches analytic Kalman filter | `cargo test -p bgo-ssm ukf::tests::ukf_matches_the_linear_gaussian_kalman_filter`; a plain KF/RTS over the same affine chain | ≤ 1e-8 K | verified (unit; max 6.8e-13 K filtered, 4.5e-13 K smoothed, log-likelihood gap 3.4e-11) |
| RTS smoothing improves RMSE | `cargo test -p bgo-ssm ukf::tests::rts_smoothing_beats_the_filter_on_the_synthetic_run`; five seeds | strictly lower RMSE | verified (unit; e.g. 0.0130 → 0.0115 K on the default seed, lower on every seed) |
| DMDc recovers simulated eigenvalues on a known plant with noiseless output | `cargo test -p bgo-ssm dmd::tests::recovers_the_chain_exactly_without_measurement_noise`; synthetic ARX fixture | ≤ 1% on |λ| | verified (unit; max 1.5e-10 on |λ|, 3.7e-10 on τ) |
| Kalman marginal likelihood agrees with a full latent-state HMC estimate | `cd train && uv run python -m bgo_train.thermal --check`; committed [`thermal_kalman_hmc.json`](../train/tests/references/thermal_kalman_hmc.json) | ≤ 0.5 nats; posterior mean and sd within 0.05 K | verified (offline artifact; difference +0.108 nats, max mean 0.0012 K, max sd 0.0015 K; monthly fresh HMC re-run within 0.15 nats and 0.05 K) |
| Si/Ge band edges match literature EPM | `cargo test -p bgo-epm --test epm_validation band_edges_match_the_committed_epm_reference_within_tolerance` against [`crates/bgo-epm/tests/references/band_edges.json`](../crates/bgo-epm/tests/references/band_edges.json) | ≤ 0.1 eV, ordering exact | verified (unit; 113-plane-wave Cohen–Bergstresser basis; Si Δ valley at 0.86 X with gap 0.824 eV against 0.824 reference, Ge L valley with gap 0.956 eV against 0.956 reference; Si CBM below L and Γ, Ge CBM at L below Δ and Γ) |
| DOS is normalised and converged | `cargo test -p bgo-epm --test epm_validation dos_is_normalised_and_converged_with_k_point_count`; 51-plane-wave basis, 6³ vs 8³ k-mesh | integral drift ≤ 1% | verified (unit; both integrals equal 1 to round-off and the mean-energy drift is under 1%) |
| Γ-point degeneracies are reproduced by QL and block Lanczos | `cargo test -p bgo-epm --test epm_validation gamma_point_degeneracies_are_reproduced_by_both_eigensolvers` | valence Γ25′ and conduction Γ15 spreads ≤ 1e-7 Ry; QL and Lanczos agree to ≤ 1e-4 eV | verified (unit; also checked at a general k-point to ≤ 5e-4 eV) |

## 7. UI, accessibility and budgets

| Claim | Test | Tolerance | Status |
|---|---|---|---|
| Landing page has no serious axe violations | Playwright + axe-core | zero serious/critical | verified (CI) |
| Lighthouse budgets hold | Lighthouse CI, median of five runs | thresholds in `lighthouserc.json` | verified (CI) |
| Web fonts load before first paint | Playwright smoke: the display `link[rel=preload][as=font]` on the landing page; Lighthouse CLS | CLS ≤ 0.1 | verified (CI; 0.001–0.002 across five runs, 0.31 before the preloads) |
| Landing-page LCP is the hero copy, painted with FCP | Lighthouse CI, five runs; `largest-contentful-paint-element` and the run trace | LCP ≤ 2.5 s simulated; the LCP element paints with FCP | verified (CI; LCP 2.29 s simulated, FCP 1.66 s, both observed at 164 ms with the fonts in at 77 ms) |
| Size budgets hold | `scripts/size-budget.mjs` + its negative self-test | design §8.6 table; oversized asset fails | verified (CI) |
| Accent contrast holds | `scripts/contrast.mjs` in both themes + its negative self-test | ≥ 4.5:1 for body text and links; a low-contrast palette and a raw hex colour both fail | verified (CI) |
| Permalinks round-trip | unit test | byte-identical state | verified (unit) |
| Base-path routing works | Playwright against `vite preview` | all routes reachable | verified (CI) |
| `/infer` serves the pinned synthetic M0 case | `web/src/lib/infer/case.test.ts`; SHA-256 and observation equality against `train/references/m0-report-si.json` | byte-pinned reference; no drift | verified (unit) |
| `/infer` labels the case synthetic | Playwright `/infer/` (Chromium, Firefox, WebKit); visible synthetic chip and provenance note | no measured-data or Table 1 reproduction claim | verified (CI; e2e + a11y on all three engines) |
| `/infer` renders only the Rust diagnostics verdict | Playwright production M0 run (Chromium, Firefox, WebKit); badge `data-pass` from `SamplerResult` | pass badge only when Rust gates pass | verified (CI; e2e + a11y on all three engines) |
| S1 renders posterior draws and predictive band | Playwright production M0 run (Chromium, Firefox, WebKit); canvas labels and table | synthetic observations; 500 posterior curves | verified (CI; e2e + a11y on all three engines) |
| `/infer` has no serious axe violations | Playwright + axe-core on `/infer/` (Chromium, Firefox, WebKit) | zero serious/critical | verified (CI; e2e + a11y on all three engines) |
| S2 runs the Rust nested sampler and exposes a scrubbable trace | Playwright production `/evidence/` (Chromium, Firefox, WebKit); `run_nested_gaussian` result | final `ln Z` and enabled trace scrubber | verified (CI e2e + a11y on all three engines) |
| S4 recomputes Fisher information when the temperature range changes | Playwright `/evidence/`; low bound 220 → 260 K | summary and condition number update | verified (CI e2e + a11y on all three engines) |
| `/evidence` has no serious axe violations | Playwright + axe-core on `/evidence/` | zero serious/critical | verified (CI e2e + a11y on all three engines) |
| Evidence ledger publishes evidence, Bayes factor, PSIS-LOO SE, Pareto-k and prior-sensitivity flag | committed [`evidence-ledger.json`](../web/static/data/evidence-ledger.json); Playwright `/ledger/` | synthetic contract; M0 Pareto-k > 0.7 shown, not hidden | verified (artifact + e2e on Chromium, Firefox, WebKit) |
| Committed evidence ledger matches a fresh regeneration | `.github/workflows/ledger.yml`; `python -m bgo_train.evidence --check` | engine/ArviZ and settings exact; `ln Z` 0.5 nat; ELPD 5; Pareto-k 0.1 | verified (CI; fresh regeneration) |
| S2 scrubber and S4 sliders are keyboard operable | Playwright `/evidence/`; Home/End and arrow keys | frame, temperature bounds and Fisher summary update | verified (CI e2e; Chromium, Firefox, WebKit) |
| S3 compares deterministic SVGD with MCLMC | Playwright `/evidence/` (Chromium, Firefox, WebKit); S3 run and keyboard sliders | finite sliced-W2 with bootstrap SE, variance-ratio table, accessible equivalent | verified (unit + CI e2e on all three engines) |
| S3 degrades to WASM pairwise SVGD when WebGPU is absent | Playwright `/evidence/` with `navigator.gpu` stubbed undefined (`web/tests/fallbacks.spec.ts`), all three engines | 192 particles (≤ 256) run through the WASM path; sliced-W2 and the accessible table render; status bar names `backend wasm` | verified (CI e2e on all three engines; WebGPU kernel sums and precomputed trajectory replay are not shipped — see #150) |
| `/ledger` has no serious axe violations | Playwright + axe-core on `/ledger/` | zero serious/critical | verified (CI e2e + a11y on all three engines) |
| `/npe` runs the frozen local M0 flow and labels OOD | Playwright `/npe/` (Chromium, Firefox, WebKit); `data-testid="npe"`, `npe-ood`, accessible table | draws and passing calibration report visible; OOD state explicit | verified (CI e2e on all three engines) |
| `/npe` has no serious axe violations | Playwright + axe-core on `/npe/` | zero serious/critical | verified (CI e2e + a11y on all three engines) |
| Guided story is keyboard operable | Playwright `/story/`; ArrowLeft/ArrowRight, retried until hydration attaches the handler | heading advances and returns | verified (CI e2e; Chromium, Firefox, WebKit) |
| Guided tour completes in about 90 seconds with captions and keyboard control | Playwright `/?tour=1` and `/story/`; `data-testid="tour"`, progress `aria-valuemax=90` | captions and previous/pause/next/exit; the timer freezes while paused | verified (CI e2e; Chromium, Firefox, WebKit) |
| Tour starts from the status bar and survives reduced motion | Playwright; hydrated launcher + Enter, and `prefers-reduced-motion` | tour visible with captions and controls in both modes | verified (CI e2e; Chromium, Firefox, WebKit) |
| Open Graph image is committed at 1200 × 630 and every route head resolves its absolute URL under the base path | `node scripts/og-image.mjs --check` in CI; Playwright `web/tests/og.spec.ts` | PNG signature and IHDR 1200 × 630; built `index.html` and `/infer/` carry `og:image=https://joeyhammoth.github.io<base>/og.png`, `og:image:width`, `og:image:height`, `twitter:card`; served `og.png` is `image/png` | verified (CI web + e2e; Chromium, Firefox, WebKit); reruns on another OS may change bytes because Chromium rasterises fonts per platform, while the pinned 300 K state, layout and dimensions stay fixed |
| Every route has an assertion on Chromium, Firefox and WebKit | Playwright projects `chromium`, `firefox`, `webkit`; `smoke`, `infer`, `evidence` (incl. `/ledger/`), `explore`, `design`, `npe`, `thermal`, `tour`/`story`, `share`, `receipts`, `og`, `palette`, `fallbacks` | no Chromium-only test skips remain except the hero WebGL2 branch, whose engine limit is stated in its test and row below | verified (CI e2e; all three engines) |
| Hero S0 degrades WebGPU → WebGL2 → static SVG and names the active path | Playwright `web/tests/fallbacks.spec.ts`: `navigator.gpu` and WebGL2 blocked on all three engines; WebGPU blocked with WebGL2 present in Chromium | static path shows the SVG, caption `static`, readout `1.111 eV` and status bar `backend static`; WebGL2 path shows the canvas, no SVG, readout `1.111 eV` and status bar `backend webgl2` | verified (CI e2e; WebGL2 branch is Chromium-only because headless Firefox and WebKit CI builds expose no WebGL2 context) |
| S3 degrades to WASM pairwise when WebGPU is absent | Playwright `/evidence/` with `navigator.gpu` stubbed undefined (`web/tests/fallbacks.spec.ts`), all three engines | 192 particles (≤ 256) run through the WASM path; sliced-W2 and the accessible table render | verified (CI e2e; all three engines) |
| Core story and published numbers stay reachable with WebGPU, WebGL2 and WASM absent | Playwright `web/tests/fallbacks.spec.ts`, all three engines: `navigator.gpu` and WebGL2 blocked and `**/wasm/**` aborted | landing hero copy, readout `1.111 eV` labelled as a recorded static fallback, 250/300/350 K table (1.123/1.111/1.097 eV), proof numbers, all seven story steps, ledger comparison, `/infer` provenance/settings and `/npe` coverage dial (`79.1%`) render; routes whose live results need the core show their honest error panel, not invented numbers | verified (CI e2e; all three engines) |
| S3 degradation beyond WASM pairwise | none | WebGPU kernel sums and precomputed trajectory replay are not shipped; with WASM blocked the page shows its error panel | pending (#150) |
| Inference degradation beyond Rust MCLMC in workers | none | fewer chains/samples and precomputed posteriors are not shipped; a failed run stays fail-closed with an error panel | pending (#150) |
| 3D scene degradation (WebGPURenderer → WebGL2 → SVG) | none | no 3D scene ships yet; S7 arrives in Phase 6 | pending (#7) |
| Band-structure degradation (EPM worker → fewer k-points → precomputed bands) | none | S7 and the EPM worker arrive in Phase 6 | pending (#7) |
| Command palette jumps to any route and runs the tour, share-card and permalink actions | Playwright `web/tests/palette.spec.ts`: open, filter, `aria-activedescendant`, Enter navigation, Escape focus restoration, reduced motion, axe; `web/src/lib/ui/command-filter.test.ts` | routes come from `import.meta.glob('/src/routes/**/+page.svelte')` so a new route appears without a second list; active option visible to assistive tech; no entrance animation under reduced motion | verified (CI e2e + a11y) |
| Share card exports the current reading as a 1200 × 630 PNG | Playwright `/`; download event, PNG signature and IHDR dimensions | filename carries the temperature and gap; QR drawn from the permalink; no network request during export | verified (CI e2e; Chromium, Firefox, WebKit) |
| Receipts footer publishes generated provenance on every route | `scripts/receipts.mjs` two-stage build; Playwright `/`, `/infer/`, `/evidence/`, `/thermal/`, `/story/` | commit link, synthetic-only data state, test status, JS+CSS gzip and SBC p-values present | verified (CI e2e; Chromium, Firefox, WebKit) |
| PWA manifest and service worker are served | Playwright `/` (Chromium, Firefox, WebKit); manifest link and `navigator.serviceWorker`; production build | manifest 200, worker registered under the configured base path | verified (CI e2e on all three engines) |
| PWA serves an offline navigation after activation | Playwright (Chromium, Firefox, WebKit): wait for `serviceWorker.ready` and an active controller, `context.setOffline(true)`, fetch `/thermal/` through the worker | worker answers 200 with the cached S6 heading and run control while the network is disabled | verified (CI e2e on all three engines) |
| Thermal chain recovers the configured sensor lag | `cargo test -p bgo-ssm thermal::recovers_the_sensor_time_constant` | relative error ≤ 2% | verified (unit) |
| UKF/RTS recovers the latent junction from the noisy sensor | `cargo test -p bgo-ssm ukf::tests::smoother_recovers_the_latent_junction` | smoothed junction RMSE ≤ 0.1 K | verified (unit) |
| GP residual diagnostic is finite and non-negative | `cargo test -p bgo-ssm ukf::tests::gp_discrepancy_is_finite` | finite mean, finite non-negative standard deviation | verified (unit) |
| Kalman marginal likelihood responds to a noise mismatch | `cargo test -p bgo-ssm ukf::tests::marginal_likelihood_penalises_a_mismatched_noise_level` | matched-noise score exceeds a 10× tighter filter by more than 10 nats | verified (unit) |
| Hankel-DMDc recovers the chain's damping constants | `cargo test -p bgo-ssm dmd::tests::recovers_the_chain_time_constants` | three distinct positive modes, maximum relative error ≤ 18% of the configured constants (observed 15.5%), fit residual ≤ 5% (observed 0.96%) | verified (unit) |
| Matérn-3/2 SDE discretisation is exact | `cargo test -p bgo-ssm matern::tests::discretisation_keeps_the_stationary_covariance` | stationary covariance is a fixed point to ≤ 1e-12, zero-lag autocovariance equals `σ²` | verified (unit) |
| Matérn-3/2 latent discrepancy recovers a smooth residual | `cargo test -p bgo-ssm matern::tests::smoother_recovers_a_smooth_residual` | smoothed RMSE ≤ 0.06 K on a 0.6 K sinusoid with 0.02 K noise | verified (unit) |
| Matérn hyperprior recovers a smooth component | `cargo test -p bgo-ssm matern::tests::posterior_fits_and_covers_a_smooth_component` | fitted signal scale above the grid floor, smoothed RMSE ≤ 0.08 K on a 0.4 K sinusoid, 95% predictive coverage ≥ 0.85 | verified (unit) |
| Matérn posterior is calibrated on a white residual | `cargo test -p bgo-ssm matern::tests::posterior_is_calibrated_on_a_white_residual` | 95% predictive coverage ≥ 0.90, smoothed discrepancy RMS ≤ 0.02 K on a 0.04 K white series | verified (unit) |
| DMDc has no structural bias without measurement noise | `cargo test -p bgo-ssm dmd::tests::recovers_the_chain_exactly_without_measurement_noise` | maximum relative error ≤ 1e-6 on a noise-free trace | verified (unit) |
| DMDc modal bands bracket the point estimate | `cargo test -p bgo-ssm dmd::tests::bootstrap_interval_brackets_the_point_estimate` | ≥ 32 of 64 replicates recover a model; every 5–95% band contains its point estimate and is narrower than 4× (observed 433 s: 365–527, 74 s: 57–98, 29 s: 23–39) | verified (unit) |
| DMDc band is not narrower than the seed-to-seed spread | `cargo test -p bgo-ssm dmd::tests::bootstrap_band_is_measured_against_the_seed_spread` | each mode's across-seed span ≤ 3× the median 5–95% band (observed span/band 0.15, 0.42, 0.45) | verified (unit) |
| Grey-box output-error fit recovers the chain's time constants | `cargo test -p bgo-ssm greybox::tests::recovers_the_chain_time_constants` | worst modal error ≤ 2% (observed 0.17%), output-error RMS ≤ 2× the sensor noise (observed 0.042 K) | verified (unit) |
| Grey-box fit beats the blind DMDc fit on the fastest pole across seeds | `cargo test -p bgo-ssm greybox::tests::fastest_pole_beats_the_blind_estimate_across_seeds` | worst fastest-pole error ≤ 5% (observed 2.9%) and below the blind fit's worst (observed 34.8%) | verified (unit) |
| Grey-box residual-bootstrap band brackets its point estimate and the truth | `cargo test -p bgo-ssm greybox::tests::bootstrap_band_brackets_the_point_estimate_and_the_truth` | ≥ 32 of 64 replicates converge; each 5–95% band contains the point estimate and the configured constant (observed 419.9–421.5, 73.8–76.3, 24.1–25.9) | verified (unit) |
| Grey-box band covers the configured constants across seeds | `cargo test -p bgo-ssm greybox::tests::bands_cover_the_configured_constants_across_seeds` | ≥ 80% of the 15 seed × mode cases contain the configured constant (observed 13/15); widest band ≤ 60% of its point estimate (observed 8.7%) | verified (unit) |
| Matérn band coverage holds across seeds | `cargo test -p bgo-ssm ukf::tests::matern_coverage_holds_across_seeds` | each of five seeds 0.90–1.00, mean 0.93–0.99 | verified (unit) |
| S6 runs the Rust thermal twin and exposes RTS/GP outputs | Playwright `/thermal/` (Chromium, Firefox, WebKit); `data-testid="thermal"`, `thermal-smoother`, `thermal-gp`, table | finite recovered lag, RTS/GP metrics, plot and accessible table | verified (CI e2e + a11y on all three engines) |
| S6 shows the filtered likelihood, the fitted Matérn discrepancy and the DMDc modes | Playwright `/thermal/`; `thermal-likelihood`, `thermal-matern`, `thermal-matern-fit`, `thermal-modes`, `thermal-greybox` | finite log-likelihood, positive fitted Matérn signal and length scales with 95% coverage between 0 and 1, three time constants with their bootstrap bands rendered next to the chain's constants, and three grey-box constants | verified (CI e2e + a11y on all three engines) |
| S6 accessible table carries the plotted uncertainty bands | Playwright `/thermal/`; `RTS 1σ (K)` and `Matérn 1σ (mK)` column headers | both bands drawn on the canvas have a table column and finite values | verified (CI e2e on all three engines) |
| S6 reports DMDc, grey-box and exact RC constants together | Playwright `/thermal/`; `thermal-rc`, `thermal-mode-table`, `RC τ (s, exact)` and `Disagreement` column headers | three constants per estimator, RC labelled exact, every mode outside the tolerance marked | verified (CI e2e + a11y on all three engines) |
| S6 reports both gap posteriors and the lag shift | Playwright `/thermal/`; `thermal-gap`, `thermal-gap-table`, `E_g at reference (µeV)` column header | raw and RTS-corrected intercepts, their posterior sds and the 95% shift interval, with a static table | verified (CI e2e + a11y on all three engines) |
| Analytic RC eigenmodes match the same linear ODE integrated numerically | `cargo test -p bgo-ssm rc::tests::analytic_eigenvalues_match_a_numerical_integration_of_the_same_ode`; RK4 on the rate matrix from each eigenvector | relative error ≤ 1e-9 | verified (unit; three modes, 5 s at 1 ms steps) |
| Exact RC constants are reported against both fitted estimators | `cargo test -p bgo-ssm rc::tests::comparison_flags_the_blind_fit_against_the_exact_constants` | configured 420/75/25 s exact; grey-box within 5%; a DMDc mode outside 5% is flagged | verified (unit; DMDc 3.1%, 1.6%, 15.5%, mode 3 flagged; grey-box 0.17%, 0.003%, 0.12%) |
| The lag-aware `E_g` readout shifts with the sensor lag | `cargo test -p bgo-ssm gap_shift::` | exactly zero at a zero configured lag; negative and larger in magnitude for a longer sensor constant across seeds; 95% posterior interval excludes zero | verified (unit; −115 µeV ± 1.8 at τ = 25 s, −219 µeV ± 3.4 at τ = 50 s, seed 1) |
| Both controllers drive the same plant model and the MPC wins the race | `cargo test -p bgo-ssm control::`; the matrix form is checked against the chain's own step, and the unit response against the plant under a constant command | same plant for both; MPC settles sooner, with less overshoot and a smaller residual; a fixed seed reproduces both traces | verified (unit; PID 1020 s, 9.1%, 0.138 K against MPC 490 s, 1.3%, 0.0002 K on a 15 K step, seed `0x5eed7e11`) |
| S6 shows the simulated PID-versus-MPC race with a static table | Playwright `/thermal/`; `thermal-race`, `thermal-race-plot`, `thermal-race-table`, `thermal-race-trace-table`, `Settling time (s)` and `Overshoot (%)` headers | both controllers' settling, overshoot and steady-state error, a static chart, an accessible trace table, and the simulation-only note | verified (CI e2e + a11y on all three engines) |
| `bgo-wasm` exposes the EIG grid and both design criteria | `cargo test -p bgo-wasm design_report_scores_every_candidate_and_skips_measured_points` | 12 candidates, two start-design duplicates at exactly zero bits, a D-optimal pick that is not already measured, and identical bits for a fixed seed | verified (unit; D-optimal 280 K at 0.1 mA, EIG maximum 400 K at 1.0 mA, belief sd `E_g` 0.7 meV) |
| The reader-versus-designer game uses the benchmark posterior-width metric | `cargo test -p bgo-wasm the_game_flags_a_match_with_the_designer_and_narrows_the_width` and `the_game_rejects_duplicate_and_out_of_range_picks` | a pick equal to the D-optimal point is flagged as a match, `E_g` sd falls after every round, and duplicate or out-of-range picks are refused | verified (unit) |
| S8 picks are a permalink | `web/src/lib/state/design-permalink.test.ts`; Playwright reloads `/design/#picks=0` | a whole valid run round-trips; a malformed, duplicated, out-of-range or oversized list restores nothing; the reload shows `1 / 5` and the same verdict | verified (unit + CI e2e on all three engines) |
| S8 terrain is the engine EIG grid and explains the D-optimal/EIG difference | Playwright `/design/`; `design-terrain`, `design-recommended`, `design-eig`, ranked table with `EIG (bits)` and `D-optimal ln det` columns | 12 candidates drawn from the returned bits with no client-side information; D-optimal 280 K at 0.1 mA and EIG maximum 400 K at 1.0 mA both labelled, with the criterion difference stated and the near-flat current axis explained | verified (CI e2e + a11y on all three engines) |
| S8 game reports a designer match with a table equivalent | Playwright `/design/`; `design-pick-0` then `design-verdict`, `design-race`, `design-race-table` | "You matched the designer", a start row plus one row per pick with both sd values, and a replay control | verified (CI e2e + a11y on all three engines) |
| S8 holds the size budgets and has a committed route measurement | `scripts/size-budget.mjs` on the production build; [`design-local-slow-4g-2026-12-09.json`](measurements/design-local-slow-4g-2026-12-09.json) | JS 150 KB, CSS 30 KB and total 60 MB gzip | verified (local build: JS 118.9 KB, CSS 13.9 KB, total 817.4 KB; local Slow-4G measurement 2 of 5 runs completed, FCP 1398 ms — the deployed five-run set is recorded by the `routes` workflow, now including `/design/`) |

| S5 holds the size budgets | `scripts/size-budget.mjs` on the production build | JS 150 KB, CSS 30 KB, WASM 700 KB, total 60 MB gzip | verified (local build: JS 125.8 KB, CSS 15.2 KB, WASM 183.6 KB, total 840.4 KB) |

## 8. How to run

```bash
# Rust
cargo test --workspace

# Web
cd web && npm ci && npm run check && npm run build && npm run test

# Reference refresh (offline, needs Python)
cd train && uv run python -m bgo_train.reference --all
cd train && uv run python -m bgo_train.reference --check

# Evidence ledger (synthetic M1; dynesty evidence + NUTS/PSIS-LOO)
cd train && uv run --with dynesty==3.2.0 python -m bgo_train.evidence
cd train && uv run --with dynesty==3.2.0 python -m bgo_train.evidence --check

# Conformal coverage artifact (offline; the artifact is committed)
cd train && uv run python -m bgo_train.conformal --check
# regenerate (about two minutes on CPU):
cd train && uv run python -m bgo_train.conformal --write

# Kalman-vs-HMC marginal likelihood (offline; the artifact is committed)
cd train && uv run python -m bgo_train.thermal --check
# regenerate (about 3.5 minutes on CPU):
cd train && uv run python -m bgo_train.thermal --write
# re-run HMC and compare with the committed artifact, without writing:
cd train && uv run python -m bgo_train.thermal --fresh-check
```

`web/package.json` requires `@playwright/test` 1.66.0. Playwright 1.65.0 through 1.65.2 shipped Firefox build 1572, which segfaults in its content process when `ariaLabelledByElements` is read from both the page world and Playwright's isolated world — exactly what an `@axe-core/playwright` scan followed by a locator lookup does ([playwright#43967](https://github.com/microsoft/playwright/issues/43967)). The fix reached stable with Playwright 1.66, so the 1.64.1 pin and the `playwright-core` override are gone and `npm ls playwright-core` reports a single version. The e2e `timeout` is 60 s: the heaviest scenes plus an axe scan finish in 8–11 s alone, and the margin exists so three parallel browsers on a contended machine do not fail on wall-clock time.

`cd web && npx playwright test` runs every spec on Chromium, Firefox and WebKit. Heavy WASM scenes (production M0, nested sampling, SVGD, S5 morph, S8 design, S6 thermal, NPE flow and the offline PWA navigation) run on all three engines; none is skipped for CI time. The only engine-specific skip is the hero WebGL2 branch (`web/tests/fallbacks.spec.ts`): headless Firefox and WebKit builds on CI expose no WebGL2 context, so that branch runs in Chromium while the static path is tested on all three. `web/tests/fallbacks.spec.ts` also blocks WebGPU/WebGL2 and aborts `**/wasm/**` to check the degraded paths and the static core story.

Reference artifacts are regenerated by `.github/workflows/refs.yml` on a schedule or manually; a regression opens an issue with the diff attached. The evidence ledger is checked against a fresh regeneration by `.github/workflows/ledger.yml` on every pull request and main push, and monthly on the default branch.

The Kalman-vs-HMC row is backed by `train/tests/references/thermal_kalman_hmc.json`. The HMC side takes about three and a half minutes, so CI does not re-run it; `--check` recomputes the Kalman likelihood from the committed observations, verifies the trace hash, and asserts the stored agreement. `--write` regenerates the whole artifact, and the unit tests fail if the committed numbers drift from the trace they describe. `--fresh-check` re-runs the HMC side and compares it with the committed artifact (0.15 nats on the evidence, 0.05 K on the posterior differences); `.github/workflows/thermal-hmc.yml` runs it monthly and on demand, and opens an issue when it drifts.

## 9. Reporting rules

- Tolerances may only be relaxed in a PR that explains why and links to the failing evidence.
- A test that is skipped must say why in the code and in this table.
- A claim whose input no longer exists is marked **unavailable**; it must not be revived with reconstructed data.
- "Verified" requires a committed artifact or a green CI run referenced from this document.
