# Band-Gap Observatory

A browser-native, zero-backend instrument for an undergraduate diode-thermometry experiment.

**Live site:** <https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/>

The lab measures a diode's forward voltage as a Peltier stage sweeps its temperature, fits a straight line, and calls the intercept the band gap. That analysis assumes an ideal diode, a temperature-independent prefactor, no series resistance and no sensor lag. This project tests those assumptions against simulations and the surviving report summary, then recommends the measurement that would settle the open question.

The most interesting result may be negative: over a 60–100 K window the fit parameters are nearly collinear, so the intercept is a mixture of the gap, the prefactor and the ideality. The instrument shows that degeneracy instead of hiding it.

## Scenes

Every scene runs its physics in Rust → WebAssembly in your browser, ships a table equal to its drawing, and states when its particles are synthetic.

| | Scene | Route | What it computes |
|---|---|---|---|
| S0 | The Gap | [`/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/) | Varshni gap at a chosen temperature, and the emission colour derived from it |
| S1 | The Noisy Line | [`/infer/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/infer/) | MCLMC posterior, 500 posterior lines, predictive band, fail-closed diagnostics |
| S2 | Shrinking Light | [`/evidence/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/evidence/) | Nested-sampling evidence with a scrubbable live-point trace |
| S3 | The Swarm | [`/evidence/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/evidence/) | SVGD particles against an MCLMC sample, compared by sliced Wasserstein-2 |
| S4 | Sloppiness | [`/evidence/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/evidence/) | Fisher eigenvalues, the Cramér–Rao ellipse, a temperature-range slider |
| S5 | Morph | [`/explore/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/explore/) | Sinkhorn coupling and displacement paths between two synthetic posteriors |
| S6 | Thermal Twin | [`/thermal/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/thermal/) | UKF/RTS junction estimate, Matérn discrepancy, DMDc and grey-box constants, PID-versus-MPC race |
| S7 | Crystal to Colour | [`/colour/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/colour/) | EPM bands and DOS, infrared badged false-colour lamp, CIE 1931 diagram with an illustrative visible reference, Varshni vs Bose–Einstein comparison |
| S8 | Next Measurement | [`/design/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/design/) | Expected information gain, the D-optimal pick, a reader-versus-designer game |
| S10 | Evidence Ledger | [`/ledger/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/ledger/) | Evidence, Bayes factors, PSIS-LOO, Pareto-k and prior sensitivity |

The guided tour at [`/story/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/story/) walks the arc in about 90 seconds, with captions and keyboard control.

## The one rule

Nothing is presented as measured when it is simulated. The original recordings were lost, so the site uses labelled literature parameters and the report's published summary; no measured dataset is published, and none will be reconstructed.

## Status

Phase 6: EPM bands and DOS, the M2b Bose–Einstein reference, the gap-model comparison artifact and S7 Crystal to Colour are in place. The thermal readouts, synthetic M0–M4 references, fail-closed diagnostics and MCLMC remain the foundation. The plan is in [Roadmap](Roadmap).

## Where to go next

- [Architecture](Architecture) — boundaries, worker model, budgets, degradation.
- [Physics and models](Physics-and-Models) — the forward model and the model variants.
- [Inference and validation](Inference-and-Validation) — engines, diagnostics, and where each claim is checked.
- [Data and provenance](Data-and-Provenance) — why there is no dataset, and what replaced it.
- [Contributing](Contributing) — setup, checks and the review rules.

The repository documents are the source of truth: [`README`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere#readme), [`docs/validation.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/validation.md), [`docs/architecture.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/architecture.md).
