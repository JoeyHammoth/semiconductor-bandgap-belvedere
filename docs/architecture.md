# Architecture

The site is a static SvelteKit application on GitHub Pages with no backend, no database and no paid service. All inference runs client-side: Rust compiled to WebAssembly in a small pool of Web Workers, with GPU work reserved for visuals and particle inference.

## 1. System overview

```mermaid
flowchart LR
  subgraph Offline[Offline, free compute]
    D[Raw lab data + manifest] --> C[Clean + validate]
    C --> SIM[JAX simulator]
    SIM --> TR[Train NPE]
    C --> REF[NumPyro NUTS + dynesty + ArviZ]
    C --> SR[PySR / KAN]
    TR --> W[Quantised weights + manifest]
    REF --> G[Golden posteriors for CI]
    SR --> S[Static result JSON]
  end
  subgraph Browser[Browser: static site, no backend]
    UI[SvelteKit UI]
    SM[SceneManager: WebGPU / WebGL2]
    POOL[Worker pool]
    CORE[Rust WASM core x N workers]
    SW[Service worker: offline cache]
    UI --> SM
    UI --> POOL --> CORE
    SW -.-> UI
  end
  W --> CORE
  S --> UI
  C --> UI
```

The raw-data path is retained for a future authentic recovery. No runs exist today, so the site uses labelled simulations and the report summary; see [ADR 0006](adr/0006-no-recorded-dataset.md).

## 2. Repository layout

```text
crates/                      Rust workspace, no server-only dependencies
  bgo-physics/               diode, Varshni, Bose–Einstein, Lambert W, CIE colour, units
  bgo-ad/                    dual and hyper-dual numbers
  bgo-infer/                 MCLMC, nested sampling, SVGD, Laplace, diagnostics
  bgo-info/                  Fisher, Cramér–Rao, D-optimal, EIG, sloppy spectrum
  bgo-ot/                    Sinkhorn, sliced Wasserstein, displacement interpolation
  bgo-ssm/                   UKF, RTS, Matérn-3/2 state, Hankel-DMDc, SVD
  bgo-nn/                    flow inference engine (MLP + rational-quadratic spline)
  bgo-epm/                   EPM Hamiltonian, tridiagonal QL/Lanczos, DOS, KPM
  bgo-wasm/                  wasm-bindgen surface, typed-array I/O
web/                         SvelteKit app, adapter-static
  src/lib/engine/            worker pool, protocol, WASM loader
  src/lib/scenes/            S0..S10, one module per scene
  src/lib/ui/                tokens, components, status bar, command palette
  src/lib/state/             runes stores, URL-hash permalinks, IndexedDB
  src/routes/                /, /infer, /evidence, /ledger, /npe, /thermal, /colour, /explore, /design, /story
  src/service-worker.ts
  static/{wasm,weights,data}/
train/                       Python: simulator, NPE training, references, export
data/                        raw/, clean/, schema.json, manifest.json
docs/                        model, architecture, validation, accessibility, licences, ADRs
scripts/                     budgets, data validation, release helpers
.github/workflows/           ci.yml, deploy.yml, refs.yml
```

The Rust workspace deliberately has no heavyweight linear-algebra dependency: the dense symmetric solves, Cholesky, SVD and tridiagonal eigensolvers the project needs are short enough to own, and owning them keeps the WASM payload inside budget.

## 3. Boundaries

| Boundary | Contract | Why it is where it is |
|---|---|---|
| Web ↔ worker | `postMessage` request/response, typed arrays as transferables | no `SharedArrayBuffer` on GitHub Pages |
| Worker ↔ Rust | `wasm-bindgen` functions taking/returning `Float64Array` views | avoids per-element marshalling |
| Offline ↔ site | committed JSON, weights and golden vectors with hashes | no backend, reproducible |
| Scenes ↔ engine | scene asks for numbers, never computes physics itself | every visual traces to a computation |

The worker protocol is defined once in `web/src/lib/engine/protocol.ts` and mirrored by the `bgo-wasm` exports. Adding a message kind is a two-file change plus a test.

## 4. Worker architecture

- The main thread compiles the WASM module once with `WebAssembly.compileStreaming` and transfers the compiled `WebAssembly.Module` to each worker.
- Pool size: `min(hardwareConcurrency − 1, 4)`, 2 on mobile.
- Cancellation terminates and respawns the worker; WASM loops are not interruptible. No listener leaks, no stale results.
- Progress streams as `postMessage` events; large arrays are transferred, not cloned.
- Seeds are deterministic and part of the URL state, so any view can be re-run exactly.

## 5. State and permalinks

Full view state (model, dataset id, slider values, seeds) is serialised to the URL hash: CBOR → deflate (`fflate`) → base64url. Heavy results are cached in IndexedDB keyed by content hash. A permalink is a first-class artefact: the share card embeds a QR code generated client-side.

## 6. Rendering and degradation

three.js with `WebGPURenderer`/TSL when available, automatic WebGL2 otherwise. A single `SceneManager` owns the device and a shared rAF loop; scenes mount through `IntersectionObserver` and pause on the Page Visibility API. A frame-time governor adapts particle counts and render scale.

| Capability | Preferred | Fallback 1 | Fallback 2 |
|---|---|---|---|
| Hero (S0) | WebGPU compute particles | WebGL2 stateless particles | pre-rendered poster + static diagram |
| SVGD (S3) | WebGPU kernel sums | WASM pairwise (n ≤ 256) | precomputed trajectory replay |
| 3D scenes | WebGPURenderer | WebGL2 | 2D SVG diagrams |
| Band structure | CPU worker (EPM) | fewer k-points | precomputed bands |
| Inference | Rust MCLMC in workers | fewer chains/samples | precomputed posteriors |

Shipped fallbacks: hero WebGPU → WebGL2 → static, S3 WASM pairwise → committed replay, S7 lattice WebGPU → WebGL2 → SVG and EPM full → reduced → precomputed, and `/infer/` committed precomputed M0 posterior when WASM cannot load. SVGD WebGPU kernel sums and inference fewer-chain/sample fallback are not shipped. The core story and every number remain available on every path. Feature detection happens at load and the status bar names the active path.

## 7. Deployment

GitHub Pages, source "GitHub Actions", base path `/semiconductor-bandgap-belvedere`. `static/.nojekyll` is required. Pages serves `.wasm` with the correct MIME type, so streaming instantiation works.

```bash
BASE_PATH=/semiconductor-bandgap-belvedere npm run build   # in web/
```

`deploy.yml` publishes only from `main`; pull requests build and test without deploying. The output is plain static files, so the same build deploys to Cloudflare Pages or Netlify by clearing `BASE_PATH` and adding a `_headers` file.

## 8. Budgets

| Asset | Budget (gzip) |
|---|---|
| Initial route HTML + JS + CSS | ≤ 150 KB JS, ≤ 30 KB CSS |
| Hero scene (S0) code + shaders | ≤ 60 KB |
| Core WASM (lazy) | ≤ 700 KB |
| NPE weights (lazy) | ≤ 700 KB |
| three.js tree-shaken bundle (lazy) | ≤ 250 KB |
| Fonts (subset woff2, total) | ≤ 150 KB |
| Datasets (all runs) | ≤ 2 MB |
| **Total published site** | **≤ 60 MB** (hard ceiling 200 MB) |

`scripts/size-budget.mjs` enforces these in CI. Runtime targets: LCP under 2.5 s on a fast connection and a mid-range phone, instant inference under 100 ms, MCLMC on M0–M2 under 10 s, hero at 30+ fps with adaptive scaling.

The layout preloads the one webfont it paints with: the Latin display serif. Left to `fonts.css` discovery it arrived after first paint and the swap moved the whole page, which Lighthouse scored as CLS 0.31; preloaded, the same page measures 0.001–0.002. Body text and monospace use system stacks, so they cost no request and no swap. Lighthouse runs five times and asserts the median, so a single contended CI runner cannot fail the gate.

That is a measured reduction, not only a byte saving. On the local production build served by `vite preview`, with Lighthouse's Slow-4G profile (1.6 Mbit/s down, 150 ms RTT, 4× CPU) and a fresh context per run, three sets of seven runs put the three-face build at a median 1.19–1.27 s of pre-paint layout and 1.84–2.42 s FCP (96 KB gzip of woff2, three font requests). Moving monospace to the system stack measured 0.85 s layout; moving the UI sans as well measured 0.54 s and 0.59 s layout and 1.48 s and 1.63 s FCP across two sets of nine runs. The remaining 21 KB serif is the only face that can move type metrics, and it is the only one preloaded. These are local preview numbers on one contended laptop, where single runs reached 2.19 s FCP and 1.07 s layout, so the medians across runs carry the claim and the deployed spot check below remains the production figure.

The three render-blocking stylesheets look like another lever, and two builds were tried. `inlineStyleThreshold: 12_000` inlined all 11.5 KB of page CSS and removed the stylesheet requests, but in a same-session A/B it measured a median 1.13 s of pre-paint layout against 0.80 s for the three-sheet build, with FCP unchanged at about 1.84 s; the inline block also sits ahead of the font preload, so the font is discovered later in the stream. `build.cssCodeSplit: false` is not applied to the prerendered routes and still emitted nine CSS files. A later attempt moved the serif to `static/fonts` and preloaded it from `app.html` so the inline block could not delay it, but the relative asset URLs that `%sveltekit.assets%` and Vite emit would 404 on nested routes under the Pages base. Setting `paths.relative: false` fixed that — the preload and the inlined `url()` both became `/semiconductor-bandgap-belvedere/fonts/...` — and the comparison was repeated under the real base path. Inline and external were then indistinguishable: FCP 2.17 s against 1.98 s and pre-paint layout 1.05 s against 1.04 s over seven runs each, with single runs at 4.2 s and 3.9 s. Nothing shipped; the hashed font and the three small sheets stay.

The remaining LCP is not a late paint. The element is the hero lede paragraph (`p.lede`), and in the run trace it paints in the same frame as FCP: both observed timestamps are 164 ms, and the three fonts finish at 77 ms. Lighthouse's mobile simulation turns the same page into FCP 1.66 s and LCP 2.29 s; of that, 454 ms is the simulated time to first byte — one round trip against the gate's own `vite preview` under the Slow-4G profile, not a GitHub Pages measurement — and about 100 ms is the three render-blocking stylesheets. Both figures sit inside the 2.5 s target, and that round trip is the largest lever left. The one audit that reads worse than production is `uses-text-compression` at 0.5: the preview server sends the 386 KB WASM body uncompressed, so the gate measures the preview, not the host.

Measured against the deployed Pages URL, the figures are much smaller. Nine runs with a fresh browser context each — Chrome, mobile viewport, no network throttling — put TTFB at 27 ms median (20–36 ms after the first run's 810 ms cold connect) and the hero lede, still the LCP element, at 556 ms median, in the same frame as FCP in every run; the worst run was 2.2 s, on that cold connect. The host also gzips the WASM body to 157 KB, which is the other half of the `uses-text-compression` gap. Under the same mobile profile with Slow-4G applied (1.6 Mbit/s down, 750 kbit/s up, 150 ms RTT, 4x CPU), eighteen runs over two sessions put TTFB at 180 ms median and LCP at 2.24 s median, again the hero lede in the same frame as FCP, with single runs ranging from 1.7 s to 4.8 s.

That is inside the 2.5 s target on a profile close to Lighthouse's mobile settings. It also settles the question of prioritising the core fetch: on that profile the WASM request only starts at about 3 s, after the LCP paint, so its priority cannot move the metric, and raising it would only take bandwidth from the JS and CSS that do gate first paint.

The release that shipped the single webfont was measured the same way on 2026-12-07: nine runs put TTFB at 186 ms and LCP at 2.02 s median under Slow-4G, and nine unthrottled runs put them at 29 ms and 556 ms, with the hero lede still the LCP element and FCP equal to LCP in every run. The Slow-4G runs ranged 1.63–2.98 s, so that median is continuity with the earlier 2.24 s, not a demonstrated production win; the local A/B above is where the layout reduction was measured. Both per-run files are committed: [`deployed-2026-12-07-slow-4g.json`](measurements/deployed-2026-12-07-slow-4g.json) and [`deployed-2026-12-07.json`](measurements/deployed-2026-12-07.json).

First paint on the other routes was measured the same way on 2026-12-07, five slow-4G runs each: ledger 1.41 s, story 1.41 s, npe 1.44 s, evidence 1.52 s, infer 1.69 s, thermal 2.72 s (medians of FCP, equal to LCP in every run), with TTFB between 169 ms and 348 ms. The LCP element is the route lede everywhere except `/story/`, where it is the headline. `/thermal/` was the only route above the 2.5 s target. It is also the only route that fetches the 386 KB core during load — its `onMount` starts the twin run — and it has the largest route graph of the six (25 resources and 55 KB of module preloads, against ledger's 21 and 46 KB). That is not a single defect, though: aborting the WASM request put its FCP median at 1.71 s against 1.94 s, disabling JavaScript at 1.56 s, and deferring the run with `requestIdleCallback` measured 1.48 s against 1.49 s on the local build, so that change was reverted. A second five-run production set returned 1.93 s (1.02–3.10 s) while ledger returned 1.10 s, so the 2.72 s set was a slow window rather than a stable route cost, and no route change was made. Per-run files, including the reruns, are in [`docs/measurements/routes-2026-12-07/`](measurements/routes-2026-12-07/).

A ten-run trace of `/thermal/` on the same profile says where that spread comes from: first paint follows the last script response, not the core. Median FCP was 1.68 s against a median 2.28 s for the last JS response, and the WASM request started after first paint in nine of the ten runs — so neither deferring nor prioritising the core fetch can move this metric, and the remaining lever is the route's 55 KB of module preloads. The single run where the core did start first paint was also the slowest (3.23 s) and pulled 243 KB against the usual 81 KB, which is a cold-cache or throttling event rather than a code path; the trace is [`thermal-trace.json`](measurements/routes-2026-12-07/thermal-trace.json).

The module-preload lever named there is smaller than the resource count suggested. Measured on the build this release publishes, `/thermal/` preloads fifteen modules totalling 50.7 KB gzip (50,677 B), against ledger's thirteen at 45.9 KB (45,924 B), and the whole 4.8 KB difference is the route itself: a 1,885 B engine-pool chunk, the 137 B base helper it imports, and a page chunk 2.7 KB larger than ledger's. The only piece that can be deferred without splitting the page component is the pool, by importing it inside `onMount`; that removes one request and 3.7% of the set, but starts the fetch after hydration instead of at HTML parse — a round trip later on this profile — and the trace above puts first paint on the shared scripts, not on the pool, so the pool stays.

The route's own chunk does have a real seam: the canvas drawing moved to `web/src/lib/thermal/plot.ts` and is imported the first time a trace is drawn. On the same build the route's fifteen preloads fall from 50,677 B to 49,168 B gzip with the same fifteen requests, and the drawing becomes a 1,743 B chunk fetched after the run instead of the 1,515 B gzip that used to sit in the page chunk before hydration. That is a byte reduction on the parse path, not a resolved latency claim: the extra request lands while the twin is still computing, and the trace above is unchanged.

The deployed route was measured again after that split: nine Slow-4G runs put `/thermal/` at 1364 ms FCP median (1008–1732 ms) with TTFB 173 ms, against 2724 ms and 1932 ms in the two earlier sets from the same day. The three medians span 1364 ms to 2724 ms, a spread far wider than a byte-level change could account for, so this is continuity — the route is inside the 2.5 s target in this set — and not evidence that the split moved first paint. The per-run file is [`thermal-slow-4g-post-split.json`](measurements/routes-2026-12-07/thermal-slow-4g-post-split.json).

Route medians are now also recorded automatically: `.github/workflows/routes.yml` runs after a successful deploy to `main`, measures the six routes with five Slow-4G runs each, prints the table in the job summary and keeps the per-run JSON for 90 days as the `route-medians-<sha>` artifact. It reports and does not gate, and a CI runner is a different host from the laptop that produced the spot checks, so the series is continuity for the release checklist rather than a replacement for a committed measurement set.

The workflow also fetches the newest earlier `route-medians-*` artifact and passes it to `trend:routes --baseline`, so the summary carries each route's change against the previous run. A route that rises by at least 150 ms and 20% is marked in the table and raised as a workflow warning; the job still passes, because five runs on one CI host cannot separate a small regression from runner noise. The same step writes `route-series.csv` into the measurement directory, so the artifact carries a machine-readable series beside the per-run JSON.

Two consecutive runs on the same commit exercised that path: the second fetched the first as its baseline and read +8 to +48 ms per route (+1% to +7%, `npe` the largest), with no route near either limit. That is the run-to-run spread of one CI host and the reason the comparison reports rather than gates.

The committed sets also draw themselves: `cd web && npm run chart:routes` renders [`route-series.svg`](measurements/route-series.svg) from the same reader `trend:routes` uses, one line per route over the chronological set order, with each point carrying its exact value and run time. The output is deterministic, so a regeneration that changes the file is a change in the measurements rather than in the drawing.

![Route first-paint series: one line per route across the recorded sets](measurements/route-series.svg)

These are hand spot checks against production, not a gate: the gate stays the simulated five-run median. Re-run either profile with `cd web && npm run measure:deployed -- --runs 9 --throttle slow-4g`; add `--out ../docs/measurements/deployed-<date>.json` to commit the per-run artifact a release quotes. `cd web && npm run trend:routes` reads every committed route set and prints it as one table with the change since the previous one, so successive releases can be compared without reading old pull requests.

Where the throttled gap goes is mostly rendering, not one defect. On that profile the page collects its twenty subresources — 57 KB of JS chunks, 96 KB of woff2, 4 KB of CSS — in about 1.4 s over the 1.6 Mbit/s pipe, and a run then logs 0.8–1.6 s of layout, 0.1–0.5 s of style and 0.16–0.42 s of script on the 4x-throttled CPU before first paint lands at 1.8–2.8 s. Three controls land inside the run-to-run spread: aborting every script leaves first paint at 1.5–2.1 s, aborting the woff2 files at 1.6–2.5 s, and `content-visibility: auto` on the six sections moved the five-run median by 124 ms while two runs got markedly worse. Hydration, the fonts and the core fetch are therefore not where the time goes on this profile, and no change was made for it.

## 9. Invariants

1. No server, database, account system or paid API at any stage.
2. No `SharedArrayBuffer`, no COOP/COEP requirement, no `coi-serviceworker` hacks.
3. Every published number traces to code, a cited source or a hash-pinned dataset, and a commit.
4. Physics lives in Rust crates, never in scene code.
5. Datasets and weights are plain files in git, each well under 10 MB, never LFS.
6. The public site never connects to hardware or commands an actuator.
7. If a diagnostic fails, the UI must not show a "converged" badge.

## 10. Decisions

See [`docs/adr/`](adr/): static site, MCLMC in the browser, hand-written flow engine, CPU band structure, worker parallelism without shared memory, and the lost-dataset decision.
