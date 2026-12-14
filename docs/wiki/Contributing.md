# Contributing

Personal project, scientific-codebase conventions: claims traceable, budgets enforced, nothing shipped unverified.

## Run it

Node 24 and the Rust toolchain pinned in `rust-toolchain.toml` are expected; the scenes also need `wasm-pack` 0.15.1. The dev container pins all three.

```bash
node scripts/setup.mjs          # check toolchains, install web dependencies; --check to report only

RUSTFLAGS="-C target-feature=+simd128" \
  wasm-pack build crates/bgo-wasm --release --target web --out-dir ../../web/static/wasm

cd web && npm run dev            # http://localhost:5173
```

`node scripts/setup.mjs` prints one line per toolchain and exits 0. If Rust is unavailable, CI is the verifier — say so in the pull request rather than claiming a local pass.

## Checks

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

cd web
npm run check
npm run test
BASE_PATH=/semiconductor-bandgap-belvedere npm run build
node ../scripts/size-budget.mjs
node ../scripts/hash-data.mjs --check
npm run e2e -- --project=chromium
```

`npm run e2e` includes axe-core on every scene. The size gate is why the WASM core stays under 700 KB gzip and the route JavaScript under 150 KB.

## Workflow

1. Branch from `main`: `phase-N/<topic>` or `<type>/<topic>`.
2. Commits scoped and imperative: `physics: add Varshni inverse`.
3. PR states the linked issue, acceptance criteria, evidence and blast radius.
4. Merge only with green CI, including budgets and accessibility.

## Invariants

- No server, database, paid API or account system.
- No `SharedArrayBuffer` or COOP/COEP dependency.
- Scene code never computes physics; it asks the engine.
- Every published number traces to code, a cited source or a hash-pinned file, and a commit.
- Datasets and weights are plain files under 10 MB; never Git LFS.
- A failed sampler diagnostic hides the "converged" badge.
- New browser dependencies need a row in `docs/licences.md` in the same PR.
- Update `docs/validation.md` when a claim becomes measurable; mark **verified** only with committed evidence.
- Never present a simulation as a measurement, and never reconstruct the lost recordings.

## Where to ask

- Questions and ideas: [`SUPPORT.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/SUPPORT.md), or the issue templates.
- Security reports: [`SECURITY.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/SECURITY.md). Never open a public issue for a vulnerability.
- Conduct: [`CODE_OF_CONDUCT.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/CODE_OF_CONDUCT.md).
- Shared vocabulary: [`GLOSSARY.md`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/GLOSSARY.md).

Start with [`good first issue`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues?q=is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/issues?q=is%3Aopen+label%3A%22help+wanted%22).

## Licence

MIT for code and original writing. Recorded data, the lab report, the source figures and third-party assets are excluded by [`NOTICE`](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/NOTICE).
