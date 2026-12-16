# Architecture

A static SvelteKit site on GitHub Pages. No server, database, accounts or paid API at any stage. Inference runs client-side: Rust compiled to WebAssembly in a small pool of Web Workers; the GPU is reserved for visuals and particle inference.

## Data flow

```mermaid
flowchart LR
  subgraph Offline[Offline: free compute]
    Data[Reference runs and weights] --> Refs[NumPyro + dynesty references]
    Data --> Train[Train NPE]
    Train --> Weights[Quantised weights]
  end
  subgraph Browser[Static site]
    UI[SvelteKit UI] --> Scenes[WebGPU / WebGL2 scenes]
    UI --> Workers[Worker pool]
    Workers --> WASM[Rust WASM core]
  end
  Refs --> WASM
  Weights --> WASM
  Data --> UI
```

## Repository layout

```text
crates/bgo-*      physics, AD, inference, information, OT, state space, NN, EPM, WASM
web/              SvelteKit app: engine, scenes, UI, state
train/            simulator, NPE training, reference posteriors, exports
data/             empty raw/clean slots, schema.json, manifest.json
docs/             model, architecture, validation, a11y, licences, data, ADRs
source/           immutable input material (report, handout, design document)
scripts/          size budgets, data hashing, release helpers
.github/workflows ci, deploy, docs-check, ledger, refs, routes, thermal-hmc
```

## Boundaries

| Boundary | Contract | Reason |
|---|---|---|
| Web ↔ worker | structured messages, transferable typed arrays | no shared memory on Pages |
| Worker ↔ Rust | `wasm-bindgen` functions on `Float64Array` views | avoid per-element marshalling |
| Offline ↔ site | committed JSON, weights, golden vectors with hashes | reproducible, no backend |
| Scene ↔ engine | scenes request numbers, never compute physics | every visual traces to a computation |

The worker protocol is defined once in `web/src/lib/engine/protocol.ts` and mirrored by the `bgo-wasm` exports. Adding a message kind is a two-file change plus a test.

## Worker model

GitHub Pages cannot send COOP/COEP headers, so there is no `SharedArrayBuffer` and no WASM threading. Parallelism is several workers, each with its own WASM instance; chains map to workers.

- The main thread compiles the module once with `WebAssembly.compileStreaming` and transfers the compiled `WebAssembly.Module` to each worker.
- Pool size is `min(hardwareConcurrency − 1, 4)`, 2 on mobile.
- Cancellation terminates and respawns the worker, because WASM loops are not interruptible.
- Progress streams as `postMessage` events; large arrays are transferred, not cloned.
- Seeds are deterministic and part of the URL state, so any view can be re-run exactly.

## State

Model, dataset, slider values and seeds live in a URL-hash permalink: CBOR → deflate (`fflate`) → base64url, with a plain hash for a short list such as the S8 picks (`#picks=0`). Heavy results are cached in IndexedDB keyed by content hash. There are no accounts and no cookies.

## Degradation

| Capability | Preferred | Fallback 1 | Fallback 2 |
|---|---|---|---|
| Hero | WebGPU compute | WebGL2 stateless particles | static diagram |
| SVGD | WebGPU kernels | WASM pairwise (n ≤ 256) | committed replay |
| 3D scenes | WebGPURenderer | WebGL2 | SVG |
| Band structure | CPU worker | fewer k-points | precomputed |
| Inference | Rust MCLMC | fewer chains | committed M0 posterior |

The status bar names the active path. Shipped fallbacks: hero WebGPU → WebGL2 → static, S3 WASM pairwise → committed replay, S7 lattice WebGPU → WebGL2 → SVG and EPM full → reduced → precomputed, `/infer/` committed precomputed M0 posterior when WASM cannot load. SVGD WebGPU kernels and inference fewer-chain fallback are not shipped. Every scene ships an accessible table and a reduced-motion state.

## Budgets (gzip)

| Asset | Budget | Measured |
|---|---|---|
| JS / CSS | 150 KB / 30 KB | 127.6 KB / 15.8 KB |
| Core WASM | 700 KB | 183.6 KB |
| NPE weights | 700 KB | 457.1 KB |
| Fonts | 150 KB | 20.6 KB |
| Datasets | 2 MB | 4.5 KB |
| Total site | 60 MB | 844.3 KB |

`scripts/size-budget.mjs` enforces these in CI. The measured column is a local production build on 2026-12-14; CI re-measures it on every pull request.

Full detail: [`docs/architecture.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/architecture.md).
