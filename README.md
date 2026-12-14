# Band-Gap Observatory

**A browser-native, zero-backend inference and experiment-design instrument for an undergraduate diode-thermometry experiment.**

[![ci](https://img.shields.io/github/actions/workflow/status/JoeyHammoth/semiconductor-bandgap-belvedere/ci.yml?branch=main&label=ci&style=flat-square)](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/actions/workflows/ci.yml)
[![deploy](https://img.shields.io/github/actions/workflow/status/JoeyHammoth/semiconductor-bandgap-belvedere/deploy.yml?branch=main&label=deploy&style=flat-square)](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/actions/workflows/deploy.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue?style=flat-square)](LICENSE)
[![node](https://img.shields.io/badge/node-24-5FA04E?style=flat-square&logo=node.js&logoColor=white)](.nvmrc)
[![rust](https://img.shields.io/badge/rust-1.82%2B-B7410E?style=flat-square&logo=rust&logoColor=white)](rust-toolchain.toml)

<p align="center">
  <img src="docs/assets/infer.png" alt="The instrument's /infer page after a synthetic M0 run: the marginal posterior of E_g(0 K), the joint lower triangle, the posterior summary table and the passing diagnostics badge." width="900">
</p>

**Live:** <https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/> — Phase 5: the design pair, the transport scene and the thermal readouts are in place. The local calibrated neural posterior, the offline PWA and a synthetic thermal twin run alongside them, with UKF/RTS smoothing, a GP residual diagnostic, a Matérn-3/2 latent discrepancy, a Kalman marginal likelihood, Hankel-DMDc time constants with bootstrap bands, and a grey-box output-error cross-check. The original recordings no longer exist; the site uses labelled literature parameters and the report's published summary. No measured dataset is published.

## Contents

- [What this is](#what-this-is) · [The question](#the-question) · [Scenes](#scenes) · [What is and is not novel](#what-is-and-is-not-novel)
- [Quick start](#quick-start) · [Architecture](#architecture) · [Validation](#validation) · [Roadmap](#roadmap)
- [Free-tier constraints](#free-tier-constraints-that-shaped-the-design) · [Data and attribution](#data-and-attribution)
- [Documentation](#documentation) · [Contributing](#contributing) · [Licence](#licence)

## What this is

A static site that interrogates one imperfect measurement with modern inference, and refuses to claim more than its evidence. It is three things at once:

- **An instrument.** Ten scenes, each tied to a computation that runs in Rust → WebAssembly in your browser: a gap readout, posterior lines, nested-sampling evidence, Fisher spectra, optimal-transport morphing, a thermal twin, an expected-information-gain terrain and an evidence ledger.
- **An argument.** Over a 60–100 K window the fit parameters are nearly collinear. The straight-line intercept is a *mixture* of the gap, the prefactor and the ideality — so the honest result may be that the data are sloppy, not that the gap is 1.002 eV.
- **A receipt.** Every number traces to a test, a committed artifact or a cited source, and a commit hash. Nothing is presented as measured when it is simulated.

## The question

> *Given an imperfect measurement protocol and the surviving report, how much can we actually know about the band gap, which assumptions can simulations and the summary support, and what should we measure next?*

An undergraduate lab measures a diode's forward voltage as a Peltier stage sweeps its temperature, then fits a straight line and calls the intercept the band gap. That analysis quietly assumes an ideal diode, a temperature-independent prefactor, no series resistance and no sensor lag. This project tests those assumptions against simulations and the report's published summary, because the original recordings no longer exist. It reports which assumptions those inputs can actually support — and which they cannot.

The most interesting result may be negative: over a 60–100 K window around room temperature, `E_g`, `ln B` and the prefactor exponent are nearly collinear, so the intercept is a mixture of them rather than the band gap alone. The instrument shows that degeneracy, then recommends the measurement that would break it.

## Scenes

Each scene ships with an accessible table and a static, reduced-motion equivalent. Scene S1 runs on labelled synthetic data calibrated to the report's summary; the lost runs will not be reconstructed and no scene will present simulated output as measured.

| | Scene | Route | What you see |
|---|---|---|---|
| S0 | **The Gap** | [`/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/) | An electron sea separated by the temperature-dependent gap; thermal excitation and photon emission in the diode's real colour |
| S1 | **The Noisy Line** | [`/infer/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/infer/) | The lab's straight line, then 500 posterior lines, then the posterior predictive band |
| S2 | **Shrinking Light** | [`/evidence/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/evidence/) | Nested-sampling live points contracting while `ln Z` accumulates |
| S3 | **The Swarm** | [`/evidence/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/evidence/) | Stein-variational particles flowing into the posterior, compared with MCMC |
| S4 | **Sloppiness** | [`/evidence/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/evidence/) | A Fisher ellipsoid thin as a needle, and a temperature-range slider that thickens it |
| S5 | **Morph** | [`/explore/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/explore/) | Posterior particles transported from the lab model to the same fit with a free prefactor exponent |
| S6 | **Thermal Twin** | [`/thermal/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/thermal/) | Latent junction temperature, sensor lag, and data-driven time constants |
| S7 | **Crystal to Colour** | planned | Band structure and DOS for Si/Ge, an LED rendered in its emitted colour, CIE diagram |
| S8 | **Next Measurement** | [`/design/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/design/) | Expected-information-gain terrain and a "you versus the designer" game |
| S9 | **Constellation** | stretch goal | Candidate equations placed by complexity and loss |
| S10 | **Evidence Ledger** | [`/ledger/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/ledger/) | `ln Z`, Bayes factors, PSIS-LOO, prior sensitivity, and a plain-language verdict |

The guided tour at [`/story/`](https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/story/) walks the whole arc in about 90 seconds, with captions and keyboard control.

## What is and is not novel

**Not novel:** measuring a band gap from diode thermometry (Collings 1980; Precker and da Silva 2002), the Shockley equation, Varshni's relation, MCMC, nested sampling or neural posterior estimation. The site claims no new physics and no better band gap than the literature.

**The contribution** is the combination: an imperfect measurement protocol interrogated with simulations, the report's published summary, and sloppy-model analysis, microcanonical HMC, nested-sampling evidence, Stein variational inference, optimal transport, state-space models and amortised posteriors — every number validated, every visual tied to a computation, all running client-side on a free static host.

## Quick start

Requires Node 24 and a Rust toolchain; the scenes also need `wasm-pack` 0.15.1. Without Rust on the machine, open the repository in a Codespace or a dev container — [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) pins all three and runs the setup step for you.

```bash
# Check the toolchains and install the web dependencies
node scripts/setup.mjs          # add --check to report without changing anything

# Build the WASM core every scene loads
RUSTFLAGS="-C target-feature=+simd128" \
  wasm-pack build crates/bgo-wasm --release --target web --out-dir ../../web/static/wasm

# Web shell
cd web
npm run dev            # http://localhost:5173
npm run check
npm run build          # static output in web/build

# Rust workspace
cargo test --workspace
```

Expected: `setup.mjs` prints one line per toolchain and exits 0, and `npm run dev` serves the S0 landing page. The Rust toolchain is not installed on every development machine; CI builds and tests the workspace regardless. [`CONTRIBUTING.md`](CONTRIBUTING.md) has the manual setup, the full check list and single-test commands.

## Architecture

```mermaid
flowchart LR
  subgraph Offline[Offline: free compute]
    Data[Reference runs and weights] --> Refs[NumPyro + dynesty references]
    Data --> Train[Train NPE]
    Train --> Weights[Quantised weights]
  end
  subgraph Browser[Static site: no backend]
    UI[SvelteKit UI] --> Scenes[WebGPU / WebGL2 scenes]
    UI --> Workers[Worker pool]
    Workers --> WASM[Rust WASM core]
  end
  Refs --> WASM
  Weights --> WASM
  Data --> UI
```

- **Rust workspace** (`crates/bgo-*`): physics, autodiff, samplers, Fisher information, optimal transport, state space, flow engine, band structure, WASM surface.
- **SvelteKit** (`web/`): adapter-static, base-path aware, prerendered shell, lazy scenes.
- **Python** (`train/`): simulator, NPE training, reference posteriors, exports.
- **No server, no database, no paid API, no `SharedArrayBuffer`.** Details in [`docs/architecture.md`](docs/architecture.md).

## Validation

Nothing ships on trust. Each claim has a test, a tolerance and a committed artifact in [`docs/validation.md`](docs/validation.md). Current headline targets:

| Claim | Status |
|---|---|
| M0 reproduces the report's Table 1 intercepts | unavailable — original recordings lost |
| Report Table 1 arithmetic is internally consistent | verified (unit) |
| MCLMC matches NumPyro NUTS on simulated M0–M4 | verified (CI; all six cases) |
| Nested-sampling `ln Z` matches closed form and `dynesty` | verified (integration; included replicate scatter) |
| Fisher inverse matches the M0 posterior covariance | verified (integration; max 2.3% sd) |
| Sinkhorn matches exact 1D transport; S5 paths hit both endpoints exactly | verified (unit; 6.9e-18 cost gap at `epsilon = 1e-3`; endpoints bit-identical) |
| D-optimal design beats an even sweep on 120 simulated M0 cases | verified (integration; 120/120 wins) |
| S8 expected information gain matches the analytic value | verified (integration; largest gap 0.035 bits against a 0.045-bit standard error) |
| S2/S4 run in the browser; ledger reports LOO diagnostics honestly | verified (Chromium e2e + committed synthetic artifact) |
| Local synthetic M0 neural posterior passes SBC, TARP and OOD | verified (p 0.936/0.998, TARP 0.021, OOD TPR 1.00) |
| Thermal twin recovers the sensor lag; UKF/RTS, GP, Matérn-SDE, likelihood and DMDc outputs are finite, with bootstrap bands and a grey-box cross-check | verified (Rust unit + Chromium S6) |
| Accessibility and size budgets enforced in CI | verified (CI) |

Status values are honest: **pending** means the test does not exist yet; **unavailable** means the input needed to make the claim no longer exists.

## Roadmap

Eight phases; the MVP is v0.1.0 at the end of Phase 3.

| Phase | Ships |
|---|---|
| 0 | Walking skeleton: repo, CI/CD, Pages, tokens, data provenance audit |
| 1 | Physics, AD, simulation reference, MCLMC, hero and noisy-line scenes |
| 2 | Nested sampling, sloppiness, swarm, evidence ledger |
| 3 | Neural posteriors, calibration, PWA, **v0.1.0** |
| 4 | Thermal twin: UKF/RTS, GP and Matérn discrepancy, DMDc |
| 5 | Experiment design and optimal transport |
| 6 | Band structure, DOS, LED colour, Bose–Einstein evidence |
| 7 | Tour, share card, cross-browser, stretch goals |

Issues and acceptance criteria live in the [epics](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues?q=label%3A%22type%3Aepic%22) and in [`docs/roadmap.md`](docs/roadmap.md).

## Repository map

```text
crates/       Rust workspace: physics, inference, information geometry, OT, SSM, NN, EPM, WASM
web/          SvelteKit static site: engine, scenes, UI, state
train/        Python: simulator, NPE training, reference posteriors, exports
data/         Empty raw/clean slots, schema and manifest for any future authentic runs
docs/         Model, architecture, validation, accessibility, licences, data, ADRs
source/       Immutable input material: lab report, handout, design document
scripts/      Size budgets, data hashing, releases
```

## Free-tier constraints that shaped the design

GitHub Pages on a free plan cannot set COOP/COEP headers, so there is no `SharedArrayBuffer` or WASM threading: parallelism is several workers with separate WASM instances. The repository must be public. LFS is not served, so datasets and weights are small plain files. Budgets: initial route ≤ 150 KB JS, core WASM ≤ 700 KB gzip, total site ≤ 60 MB. The full table is in [`docs/architecture.md`](docs/architecture.md#8-budgets).

## Data and attribution

The measured runs came from a PHYC30021 lab report, but the original logs no longer exist. Publication with attribution was approved before the loss was confirmed; there is now no dataset to publish. The public site runs in simulator mode, quotes the report summary only where labelled, and does not ship the report text or figures. The decision is recorded in [`docs/adr/0006-no-recorded-dataset.md`](docs/adr/0006-no-recorded-dataset.md); provenance is in [`docs/data.md`](docs/data.md). The MIT licence covers the code and original writing, not the lost dataset, the report text or its figures.

## Documentation

The **[wiki](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/wiki)** is the short way in: what the project is, how to run it, and where each claim is checked. The repository documents are the source of truth.

| Document | Contents |
|---|---|
| [`docs/model.md`](docs/model.md) | normative physics and statistical model |
| [`docs/architecture.md`](docs/architecture.md) | boundaries, worker protocol, budgets, deployment |
| [`docs/validation.md`](docs/validation.md) | claims, tests, tolerances, evidence |
| [`docs/physics-audit.md`](docs/physics-audit.md) | what the lab numbers actually mean (open) |
| [`docs/data.md`](docs/data.md) | provenance, schema, units, known issues |
| [`docs/a11y.md`](docs/a11y.md) | WCAG 2.2 AA commitments and testing |
| [`docs/licences.md`](docs/licences.md) | asset and dependency licence register |
| [`docs/roadmap.md`](docs/roadmap.md) | phases, tasks, definition of done |
| [`docs/adr/`](docs/adr/) | architectural decision records |
| [`docs/wiki/`](docs/wiki/) | sources of the GitHub wiki pages, kept in step with the documents above |
| [`GLOSSARY.md`](GLOSSARY.md) | shared vocabulary |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | setup, checks, workflow and engineering rules |
| [`SUPPORT.md`](SUPPORT.md) | where to ask for help, and what to expect |

## Contributing

Contributions are welcome: docs fixes, tests, accessibility work and small features. Start with a [`good first issue`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues?q=is%3Aopen+label%3A%22good+first+issue%22) or a [`help wanted`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues?q=is%3Aopen+label%3A%22help+wanted%22) item, and read [`CONTRIBUTING.md`](CONTRIBUTING.md) for setup and the review rules. Questions go to [`SUPPORT.md`](SUPPORT.md); security reports go through [`SECURITY.md`](SECURITY.md), never a public issue.

## Licence

MIT for code and original writing — see [`LICENSE`](LICENSE). Recorded data, the lab report, the source figures and third-party assets are excluded by [`NOTICE`](NOTICE); their terms are listed in [`docs/licences.md`](docs/licences.md). Citation metadata is in [`CITATION.cff`](CITATION.cff).
