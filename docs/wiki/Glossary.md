# Glossary

The canonical list is [`GLOSSARY.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/GLOSSARY.md). This page is the short version for readers of the wiki.

## Physics

- **Band gap (`E_g`)** — energy between valence-band maximum and conduction-band minimum. Always say *which* gap and at what temperature: fitted intercept, 0 K extrapolation and room-temperature value differ.
- **Varshni relation** — empirical `E_g(T) = E_g(0) − αT²/(T+β)`.
- **Bose–Einstein gap** — single-effective-phonon form (Viña et al. 1984).
- **Ideality factor (`n`)** — deviation from the ideal Shockley exponential.
- **Series resistance (`R_s`)** — parasitic resistance that bends the `I–V` curve at high current.
- **PTAT** — proportional to absolute temperature; the two-current diode identity is PTAT and independent of `E_g`.
- **Lambert W** — inverse of `x·e^x`; closed-form `I(V)` with series resistance.
- **EPM** — empirical pseudopotential method, real-symmetric form for Si and Ge.
- **KPM** — Kernel Polynomial Method for densities of states in large disordered supercells.

## Inference

- **Sloppiness** — Fisher spectrum spanning orders of magnitude: some parameter combinations are tightly constrained, many are not.
- **Fisher information** — `F = JᵀΣ⁻¹J`; its inverse bounds covariance.
- **MCLMC** — microcanonical Langevin/HMC; constant-energy dynamics with unit-norm velocity.
- **Nested sampling** — evidence estimator that shrinks live points through prior volume.
- **Evidence (`Z`)** — marginal likelihood; basis for Bayes factors and Occam penalties.
- **Occam factor** — automatic complexity penalty, reported as information `H`.
- **SVGD** — Stein variational gradient descent; deterministic particles with attraction and repulsion.
- **Sinkhorn** — entropic optimal transport, used for posterior morphing.
- **Displacement interpolation** — the S5 morph: hard-assign each source particle a target, sort each group by projection on the mean difference, then interpolate linearly. Ties go to the lowest target, so endpoints are bit-identical.
- **Sliced Wasserstein-2** — average 1D Wasserstein over random projections; cheap agreement metric.
- **NPE** — neural posterior estimation, amortised inference with a conditional density estimator.
- **SBC / TARP** — calibration tests: rank histograms and expected coverage.
- **PSIS-LOO** — Pareto-smoothed importance-sampling leave-one-out cross-validation.
- **EIG** — expected information gain; objective of the next-measurement recommender.
- **D-optimal design** — maximises `log det F`.
- **UKF / RTS** — unscented Kalman filter and Rauch–Tung–Striebel smoother.
- **DMDc** — dynamic mode decomposition with control.

## Project

- **Scene (S0–S10)** — self-contained visual module with a documented data source and accessible equivalent.
- **Ledger (S10)** — evidence comparison table; also the accessible form of model comparison.
- **Receipts** — footer with commit hash, data state, test status and bundle size.
- **Degradation path** — documented fallback when WebGPU, workers or WASM are unavailable.
- **Simulator mode** — site running on literature parameters and the report summary, because no dataset can be published.
- **Sloppy axis** — Fisher eigenvector along which the posterior is widest; target of experiment design.
