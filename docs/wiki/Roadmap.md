# Roadmap

Eight phases. The MVP is **v0.1.0** at the end of Phase 3. Every phase is a GitHub epic with acceptance criteria; the [epic list](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues?q=label%3A%22type%3Aepic%22) tracks status.

| Phase | State | Ships | Epic |
|---|---|---|---|
| 0 — Walking skeleton | done | repo, CI/CD, Pages, tokens, data and physics audits | [#1](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/1) |
| 1 — Physics, AD, sampler, hero | done | `bgo-physics`, `bgo-ad`, MCLMC, S0, S1 | [#2](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/2) |
| 2 — Evidence, sloppiness, swarm | done | nested sampling, Fisher, S2, S3, S4, S10 | [#3](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/3) |
| 3 — Amortised inference and MVP | done | NPE engine, calibration, PWA, **v0.1.0** | [#4](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/4) |
| 4 — Thermal twin | done | UKF/RTS, GP discrepancy, Matérn SDE, DMDc, grey-box, control race, S6 | [#5](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/5) |
| 5 — Design and transport | done | EIG recommender, D-optimal designer, S8, Sinkhorn, S5, conformal coverage | [#6](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/6) |
| 6 — Crystal to colour | landed | EPM, DOS, S7, Bose–Einstein evidence | [#7](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/7) |
| 7 — Polish and stretch | in progress | tour, share card, OG image, command palette, cross-browser matrix, KPM, constellation | [#8](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/8) |

## Phase 5 completion

| Item | State |
|---|---|
| D-optimal next design over a 12-candidate M0 grid | landed |
| Nested-Monte-Carlo EIG with its own standard error | landed |
| S8 terrain, ranked table and designer game | landed |
| Log-domain Sinkhorn with a measured convergence flag | landed |
| Displacement interpolation and the S5 scene | landed |
| Conformal wrappers and the `/npe/` coverage dial | landed (#135, PR #147) |

## Phase 6 tasks

| Task | Issue | State |
|---|---|---|
| `bgo-epm`: lattice, Hamiltonian, eigensolvers, DOS | [#151](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/151) | landed (PR #155) |
| M2b Bose–Einstein gap model and Varshni evidence comparison | [#152](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/152) | landed |
| S7 Crystal to Colour route, scene, IR badge, degradation paths | [#153](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues/153) | landed |

## Phase 7 progress

| Item | State |
|---|---|
| Tour mode and guided story | landed |
| Share card PNG with QR permalink | landed |
| Open Graph image and absolute og tags (#139, PR #149) | landed |
| Keyboard command palette (#138, PR #148) | landed |
| Cross-browser matrix and forced fallbacks (#140) | shipped for implemented paths, including S3 replay and `/infer/` precomputed M0 posterior; SVGD WebGPU kernels and inference fewer-chain fallback are not shipped |
| Stretch: KPM alloy DOS, Constellation symbolic regression | pending |

The S5 target model is M1, not M4: the reported-coordinate Jacobian supports M0 and M1, because M2–M4 parameterise their latent vectors through a transform. The page says so.

## Sequencing

- The physics audit gates public copy, not scaffolding.
- The data audit is closed as **unavailable**; it can only reopen with authentic runs.
- Stretch items (KPM alloy, symbolic regression) are droppable without affecting the story.

## Definition of done for a phase

1. Every acceptance box in the epic is checked and evidence is linked.
2. `docs/validation.md` rows owned by the phase are **verified**, not **pending**.
3. Scene has an accessible equivalent and a reduced-motion state.
4. Budgets still pass.
