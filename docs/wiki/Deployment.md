# Deployment

Free static hosting, no backend. GitHub Pages with the source set to **GitHub Actions**.

- URL: `https://joeyhammoth.github.io/semiconductor-bandgap-belvedere/`
- Base path: `/semiconductor-bandgap-belvedere`
- Pages is enabled with `build_type=workflow`; `deploy.yml` publishes only from `main`.

## Build

```bash
# 1. Rust core
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" \
  wasm-pack build crates/bgo-wasm --release --target web --out-dir ../../web/static/wasm

# 2. Site
cd web
npm ci
BASE_PATH=/semiconductor-bandgap-belvedere npm run build
node ../scripts/size-budget.mjs
```

`static/.nojekyll` is required so Pages does not process underscore-prefixed folders. Pages serves `.wasm` with the correct MIME type, so streaming instantiation works.

## Workflows

| Workflow | Trigger | Jobs |
|---|---|---|
| `ci.yml` | push to main, pull requests, manual | rust (fmt, clippy, test), web (check, unit, build, budgets, manifest), wasm (build + 700 KB gate), e2e (Playwright + axe + Lighthouse) |
| `deploy.yml` | push to main, manual | build artifact, deploy to Pages |
| `docs-check.yml` | pull requests | documentation links and required rows |
| `ledger.yml` | pull requests, main, monthly | regenerate the evidence ledger and compare |
| `refs.yml` | schedule, manual | refresh NumPyro and dynesty references, open an issue on drift |
| `routes.yml` | after a successful deploy, manual | record eight route medians (five Slow-4G runs each), report only |
| `thermal-hmc.yml` | monthly, manual | re-run the Kalman-vs-HMC comparison and open an issue on drift |

Pull requests build and test without deploying.

## Limits that shaped the design

| Constraint | Consequence |
|---|---|
| No COOP/COEP headers | no `SharedArrayBuffer`, no WASM threads; workers instead |
| Public repo required | repository is treated as a product: licence, history, no secrets |
| LFS not served | datasets and weights are small plain files |
| Short cache lifetime | content hashes plus a service worker for offline navigation |
| ~1 GB site, ~100 GB/month bandwidth | 60 MB total budget, 150 KB initial JS |

## Exit path

The build output is plain static files. Set `BASE_PATH` empty, add a `_headers` file, and the same `web/build` deploys to Cloudflare Pages or Netlify — which would also unlock cross-origin isolation if it ever became necessary.

Measured production build on 2026-12-14: 127.6 KB JS, 15.8 KB CSS, 183.6 KB WASM, 844.3 KB total (gzip), all inside budget.
