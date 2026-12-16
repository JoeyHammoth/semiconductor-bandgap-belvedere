# Changelog

## Unreleased

### Added

- `M2b` Bose–Einstein gap model: train config, simulator branch, priors and a committed synthetic NUTS reference (`train/references/m2b.json`, O'Donnell–Chen 1991 Si parameters). `bgo-wasm` exports `bose_einstein_gap`.
- `bgo_train.gap_models` fits Varshni (M2) and Bose–Einstein (M2b) to the synthetic M2 observations, computes PSIS-LOO and commits `web/static/data/gap-models.json`; the models are indistinguishable over 270–380 K (ΔELPD 1.89 ± 5.65, 0.33 SE, max Pareto-k ≤ 0.45). `ln Z` is not estimated; the n_i(T) link is labelled illustrative. CI runs `--check`.
- S7 **Crystal to Colour** at `/colour/`: EPM bands, DOS, 3D diamond lattice (`CrystalLattice.svelte`, WebGPU → WebGL2 → SVG), infrared badge and false-colour lamp, CIE 1931 diagram with an illustrative visible reference that moves with temperature, gap-model comparison, accessible summary and full band/DOS tables. The worker path degrades from full to reduced on constrained devices and then to the committed `epm-bands.json`.
- S7 route discovery: scene index marks S7 shipped, navigation links include Colour on every main route, the guided story has a crystal-to-colour step and the 90-second tour includes `/colour/`.
- Precomputed degradation fallbacks: commit `web/static/data/svgd-replay.json` (S3 trajectory, MCLMC overlay and sliced-W2 from the Rust engine) and `web/static/data/m0-precomputed.json` (production M0 posterior, diagnostics, predictive curves and energy trace). `/evidence/` renders the labelled SVGD replay when WASM cannot load; `/infer/` renders the labelled precomputed M0 posterior when WASM cannot load and keeps live failures fail-closed. Playwright tests force both paths with `**/wasm/**` aborted on Chromium, Firefox and WebKit.
- `bgo-epm`: real-symmetric empirical pseudopotential Hamiltonian for Si and Ge on the 113-plane-wave Cohen–Bergstresser basis, Householder tridiagonalisation with implicit QL eigenvalues, block Lanczos for the lowest bands, Γ–X–W–L–Γ–K k-path sampling, band-edge extraction (Si Δ valley at 0.86 X, Ge L valley) and a normalised Gaussian-broadened DOS. `run_epm_report` in `bgo-wasm` exposes the bands, band edges, emission wavelength and DOS for S7; tests cover Hermiticity, Γ degeneracies in both solvers, the committed band-edge reference and k-mesh convergence.
- Cross-browser e2e: the heavy WASM scenes (`/infer`, `/evidence`, `/explore`, `/design`, `/npe`, `/thermal`, offline PWA) now run on Chromium, Firefox and WebKit instead of being skipped to Chromium. `web/tests/fallbacks.spec.ts` forces the hero WebGPU → WebGL2 → static chain, S3's WebGPU-absent WASM path, and the core story plus published numbers with WebGPU, WebGL2 and WASM absent; the landing page falls back to its recorded 250/300/350 K table when the core cannot load. SVGD WebGPU kernels and inference fewer-chain/sample fallback are not shipped.
- `web/scripts/og-image.mjs` renders `web/static/og.png` (1200 × 630) from the built landing page at its pinned 300 K state under reduced motion; the layout head emits `og:image`, `og:image:width`, `og:image:height` and `twitter:card` with an absolute URL that follows the base path. CI runs `--check` and a Playwright `og.spec.ts` test. This is the site card, not the repository social preview in #64.
- Keyboard command palette (`Ctrl-K` / `⌘K`) in the layout: fuzzy jump to every route (discovered from `src/routes/**/+page.svelte`), plus the guided tour, share-card export and copy-permalink actions; combobox/listbox semantics with `aria-activedescendant`, focus restoration and no entrance animation under reduced motion.
- `bgo-infer::conformal` adds split conformal prediction and conformalised quantile regression wrappers with a seeded calibration/evaluation split, plus the conformal quantile convention (`ceil((n + 1)(1 - alpha))`-th smallest score).
- Committed `web/static/data/conformal-coverage.json` from 5,000 calibration and 15,000 held-out synthetic local M0 runs; max deviation is 1.15 percentage points across eight nominal levels.
- `/npe/` adds a keyboard-operable coverage dial with an accessible table, the exchangeability statement and the local-M0-only caveat.
- `bgo-ot::interpolate` turns a coupling into one straight-line path per particle, with the plan's hard assignment (ties to the lowest target) so both endpoints are exact; it reports the coupling's cost and the assignment's distance separately, and exposes the per-particle share along a supplied Fisher direction for the scene's colouring.
- `run_morph_report` in `bgo-wasm` draws synthetic M0 and M1 particles from the same seven-point linearised posterior, couples them with log-domain Sinkhorn in pooled posterior standard deviations and returns the 41-frame trajectory, the W2 readout and the before/after summaries.
- S5 **Morph** at `/explore/`: the engine's path is animated with trails coloured by the stiff and sloppy Fisher directions, a W2 badge, a static before/after table, a frame scrubber, and a reduced-motion last frame. The target model is M1, not the issue's M4, because the reported-coordinate Jacobian supports M0 and M1 only; the page and `docs/validation.md` say so.
- The Sinkhorn sweep reads a transposed cost copy for its column pass and measures the marginal residual every fourth sweep instead of after every one; a paired A/B measured 1.24–1.33× at 64–200 particles with the sweep count unchanged.
- The `routes` workflow now records `/explore/` beside the other seven non-landing routes.
- Broad-prior M0 NPE experiments (affine and rational-quadratic spline) recorded as failed calibrations; the verified local v0.1.0 artifact is retained.
- First Phase 4 thermal-twin slice: deterministic plate/junction/sensor chain, WASM export and `/thermal/` S6 scene.
- S6 UKF/RTS state estimate with uncertainty band and fixed-hyperparameter GP residual diagnostic.
- S6 Kalman marginal likelihood and Hankel-DMDc time constants, with the fit residual and the modal error against the chain's configured constants.
- Three-pulse heater schedule shared by the forward twin, the UKF and DMDc; the slow and middle modal errors fall from 12–15% to 1–3%.
- S6 Matérn-3/2 latent discrepancy: a two-state linear SDE with exact discretisation, Kalman filter and RTS smoother, replacing the "future work" note for a state-space GP.
- Jeffreys hyperprior over the Matérn length and signal scales, fitted on an 8 × 6 grid with a moment-matched mixture and a reported 95% predictive coverage (95.6% on the default run).
- S6 residual strip plotting the post-smoother residual, the smoothed discrepancy and its 1σ band on a magnified axis.
- DMDc 5–95% modal bands from 64 parametric-bootstrap refits of the fitted ARX model, shown beside each time constant on S6.
- Grey-box output-error fit of the thermal chain (Levenberg–Marquardt on log time constants and the initial temperature), shown beside DMDc on S6 as a cross-check that separates the blind fit's errors-in-variables bias from the chain itself.
- 5–95% grey-box modal bands from 64 residual-bootstrap refits; the configured constant falls inside 13 of 15 seed × mode bands.
- S6 mode ladder under the plot draws both estimators' time constants and bands on a log axis.
- S6 accessible trace table now carries the RTS and Matérn 1σ columns drawn on the canvas.
- Share card: the current reading exports as a 1200 × 630 PNG with a permalink QR drawn client-side and no network request during export.
- The Kalman-vs-HMC agreement artifact is re-checked monthly by a scheduled workflow that opens an issue when it drifts.
- `npm run trend:routes` in `web/` prints every committed route measurement as one table with the change since the previous set.
- `npm run measure:deployed` in `web/` reports the deployed landing page's TTFB, FCP and LCP over a fresh context per run, with an optional Slow-4G and 4x-CPU profile; `--out` writes the per-run JSON that a release commits under `docs/measurements/`.
- `npm run trend:routes -- --write` regenerates that table into the release entry, between the `route-trend` markers in `CHANGELOG.md`.
- The `routes` workflow records the six deployed route medians after every successful deploy to `main`: five Slow-4G runs each, kept for 90 days as the `route-medians-<sha>` artifact and printed in the job summary. It reports and does not gate.
- That workflow compares each run with the previous `route-medians-*` artifact: the job summary carries the per-route change, a rise of at least 150 ms and 20% is raised as a workflow warning without failing, and `route-series.csv` is written into the measurement directory so the artifact holds a machine-readable series.
- `npm run trend:routes -- --baseline <dir>` compares the latest set per route with another directory, and `--csv <path>` writes the series as CSV; `--csv -` prints only the CSV.
- `npm run chart:routes` in `web/` draws the same committed series as one deterministic SVG at [`docs/measurements/route-series.svg`](docs/measurements/route-series.svg): a line per route over the chronological set order, so a release can read the trend rather than the table.
- S6 runs a simulated PID-versus-MPC race on the same three-stage chain: one matrix serves the plant and the MPC's prediction, a 15 K setpoint step against the heater's own range, and a static chart with an accessible settling/overshoot/steady-state table. Nothing commands a Peltier.
- `bgo-ssm::control` states the comparison before the numbers: a ±0.5 K settling band, overshoot as a percentage of the step, a 300 s horizon with a 0.5 move weight, and PID gains with a filtered derivative. On the default seed the MPC settles in 490 s with 1.3% overshoot and the PID in 1020 s with 9.1%; both traces reproduce from the seed in a unit test.
- `bgo-info` gains the full design path beside the D-optimal fast path: nested-Monte-Carlo expected information gain in bits with its own standard error, common random numbers across candidates, and a committed 12-candidate M0 artifact that matches the analytic mutual information within two standard errors.
- S8 Next Measurement ships at `/design/`: a luminous pillar terrain drawn only from the engine's EIG grid, the D-optimal recommendation ringed on it, the EIG maximum cross-marked, and a ranked table that carries every plotted value.
- The reader-versus-designer game replays up to five picks against the D-optimal designer and plots the posterior sd of `E_g` after each round, with a table equivalent and a replay control; a duplicate or out-of-range pick is refused rather than double-counted.
- `bgo-wasm` exposes `run_design_report` (12-candidate EIG grid, both criteria and the belief) and `run_design_game` (deterministic analytic posterior updates), so the scene never computes information on the main thread.
- The S8 page states the criterion difference instead of hiding it: D-optimal chooses 280 K at 0.1 mA on this belief, the EIG maximum is 400 K at 1.0 mA, and the copy explains why the joint determinant and the projected variance need not agree. The current axis is near-flat here, so scores within 1e-9 relative count as tied and break on the lowest temperature, then the lowest current.
- S8 picks are shareable: the reader's list travels in the URL hash (`#picks=0.5.7`), a page load replays it through the engine in one call, Replay clears it, and a Copy link button puts the whole run on the clipboard.
- The D-optimal pick no longer depends on the platform's rounding: scores that agree to 1e-9 relative are treated as tied, which reproduces the committed benchmark picks on Linux as well as Windows (the near-flat current axis previously let last-bit noise choose between 0.1 mA and 1.0 mA).
- `bgo-ot::sinkhorn` implements the log-domain Sinkhorn coupling (`sinkhorn_coupling`, #133): the scaling updates are carried as log-potentials, `epsilon` is annealed from the cost scale down to the requested value, the plan, its cost, the iteration count and a marginal-measured `converged` flag come back together, and a run that hits its budget reports non-convergence instead of success. On the committed five-point 1D fixture the cost is 6.9e-18 from the exact sorted transport at `epsilon = 1e-3` with marginals under 1e-9, and the gap falls monotonically from 1.3e-1 at `epsilon = 0.5`.
- `docs/measurements/design-local-slow-4g-2026-12-09.json` records a local Slow-4G measurement of the new route (2 of 5 runs completed before the local server stalled; FCP 1398 ms) and says it is a local preview rather than the deployed set.

### Changed

- `/thermal/`'s first-paint gap is diagnosed rather than fixed: it is the only route that loads the core during load, but aborting the core, disabling JavaScript and deferring the run all landed inside the run-to-run spread, and a second measurement set returned 1.93 s against the first set's 2.72 s. A ten-run trace shows first paint following the last JS response rather than the core, which started after paint in 9 of 10 runs.
- CSS inlining was retested with an absolute, base-aware font preload and still did not beat the three external sheets (FCP 2.17 s against 1.98 s); nothing shipped.
- First paint on the six non-landing routes is measured under the same Slow-4G profile, with per-run artifacts under `docs/measurements/routes-2026-12-07/`; `/thermal/` is the only route above the 2.5 s target (2.72 s), with the highest TTFB of the set.
- CI fails when a committed `docs/measurements` artifact is not Prettier-formatted (`npm run format:check:measurements`).
- The `routes` workflow now waits for and measures seven non-landing routes, adding `/design/` to the deployed Slow-4G set; it still reports rather than gates.
- `/thermal/` was re-measured on the deployed site after the draw split: nine Slow-4G runs put FCP at 1364 ms median (1008–1732 ms) and TTFB at 173 ms, the route's third set that day after 2724 ms and 1932 ms. Those three sets spread wider than any effect a byte change could have, so this is continuity inside the 2.5 s target, not a demonstrated first-paint win.
- `/thermal/`'s module preloads were measured rather than trimmed: its fifteen preloads are 50.7 KB gzip against ledger's thirteen at 45.9 KB, and the whole difference is the route itself — a 1.9 KB engine-pool chunk, a 137 B base helper and a page chunk 2.7 KB larger. Deferring the pool would remove one request and 3.7% of the set while starting its fetch after hydration, so it stays; the draw path, which the page cannot use before a run finishes, was split out instead (50,677 B → 49,168 B gzip with the same fifteen requests).

- Deployed landing-page measurements are committed per run under `docs/measurements/` (`--runs 9` unthrottled and under Slow-4G), so a release quotes a reproducible artifact rather than prose alone. `--out` writes the file in the repo's Prettier style, and a navigation that never reaches `load` is abandoned after 30 s instead of 90 s so one hung run cannot stall a release.

- DMDc keeps ordinary least squares: two-stage and total least squares were measured against it and both made the modal estimate worse; a new unit test pins the noise-free recovery.
- Offline-navigation Playwright coverage for the PWA service worker.
- The DMDc bootstrap band is documented as a single-trace sensitivity band: it is 2.2–6.7× wider than the seed-to-seed spread and is not a cross-trace confidence interval.
- The landing page ships one webfont instead of three: the display serif is preloaded and body plus monospace use system stacks. On the local Slow-4G profile the median pre-paint layout fell from 1.19–1.27 s to 0.54 s and FCP from 1.84 s to 1.48 s, with CLS staying at 0.001–0.002. The Lighthouse gate still runs five times and asserts the median, so a single contended CI runner cannot fail it.
- GitHub Actions and the web dev dependencies moved to their current majors (checkout 7, setup-node 7, setup-python 7, setup-uv 7, upload-artifact 7, upload-pages-artifact 5, configure-pages 6, deploy-pages 5, svelte 5.60.1).

### Route first paint

<!-- route-trend:start -->

| Measured (UTC)      | Route      | Throttle | Runs | FCP median | FCP range    | TTFB   |
| ------------------- | ---------- | -------- | ---- | ---------- | ------------ | ------ |
| 2026-12-07 08:17:53 | `infer`    | slow-4g  | 5    | 1692 ms    | 1528–2280 ms | 203 ms |
| 2026-12-07 08:19:50 | `evidence` | slow-4g  | 5    | 1524 ms    | 1388–2832 ms | 174 ms |
| 2026-12-07 08:21:07 | `ledger`   | slow-4g  | 5    | 1412 ms    | 1276–2804 ms | 172 ms |
| 2026-12-07 08:22:27 | `npe`      | slow-4g  | 5    | 1436 ms    | 1192–4508 ms | 169 ms |
| 2026-12-07 08:26:00 | `thermal`  | slow-4g  | 5    | 2724 ms    | 2592–2976 ms | 348 ms |
| 2026-12-07 08:27:05 | `story`    | slow-4g  | 5    | 1412 ms    | 1032–1940 ms | 186 ms |
| 2026-12-07 09:18:44 | `thermal`  | slow-4g  | 5    | 1932 ms    | 1016–3104 ms | 174 ms |
| 2026-12-07 09:21:31 | `ledger`   | slow-4g  | 5    | 1096 ms    | 972–1848 ms  | 177 ms |
| 2026-12-07 12:12:12 | `thermal`  | slow-4g  | 9    | 1364 ms    | 1008–1732 ms | 173 ms |

- ledger: 1412 ms (2026-12-07) → 1096 ms (2026-12-07), -316 ms
- thermal: 1932 ms (2026-12-07) → 1364 ms (2026-12-07), -568 ms

<!-- route-trend:end -->

### Fixed

- The share-card spec waits for the service worker to activate before it clears its request log: WebKit registers the worker after the load event, so the export looked like it made a network request. The assertion is unchanged — no request may follow the click.
- The e2e timeout is 60 s instead of the 30 s default: the heavy scenes plus an axe scan finish in 8–11 s in isolation, and three parallel browsers on a contended machine overran the default.
- Guided-story keyboard test no longer races hydration before pressing an arrow key.
- The guided tour no longer collides with the footer on phones.
- A failing Lighthouse run now uploads its `.lighthouseci` report: the hidden directory was silently skipped before.

### Changed

- `@playwright/test` moves from the 1.64.1 pin to 1.66.0 and the `playwright-core` override is gone. The Firefox 1572 crash that motivated the pin is fixed in the build 1.66 ships, so the three-browser suite runs on one Playwright version again.

## v0.1.0 — 2026-11-26

Phase 3 MVP: a calibrated local neural posterior, the Rust flow engine, an offline PWA shell and a guided story.

### Added

- JAX-trained conditional M0 flow with a committed affine export, manifest, golden vectors and calibration report.
- Rust `bgo-nn` flow engine, conditional affine and rational-quadratic spline coupling, and WASM `run_npe` protocol.
- `/npe/` page with five-summary inference, joint posterior canvas, accessible table, OOD gate and calibration receipt.
- `/story/` keyboard-operable guided tour.
- PWA manifest and SvelteKit 3 service worker with versioned precache.
- Permalink schema v2 with optional scene and case identifiers; v1 links still decode.
- ADR 0007 recording the local M0 NPE scope and the affine-vs-spline choice.

### Validation

- SBC: 1,000 synthetic simulations, 100 draws each; minimum p-value 0.936 (threshold 0.01).
- TARP: maximum deviation 0.021 (threshold 0.03).
- OOD: TPR 1.00, FPR 0.01 on the shifted-design fixture.
- `bgo-nn` golden-vector test, web unit suite, production build, size budgets and Chromium `/npe/` + `/story/` + PWA spec pass locally.

All data remains synthetic. The original recordings do not exist (ADR 0006); no measured-data or Table 1 reproduction claim is made.
