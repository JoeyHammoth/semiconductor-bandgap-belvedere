# Overhaul audit — README, repository docs and site

Phase 0 of `SITE_STYLE_GUIDE.md` v1.3. Written before any change. It records what exists, what must survive, and the one place this repository departs from the guide.

## 1. Inventory

### Site routes (SvelteKit, `adapter-static`)

| Route | Source | What it is |
|---|---|---|
| `/` | `web/src/routes/+page.svelte` | Landing: hero readout (S0), question, receipt, method, honesty, status |
| `/infer/` | `web/src/routes/infer/+page.svelte` | S1 noisy line + MCLMC run and diagnostics |
| `/evidence/` | `web/src/routes/evidence/+page.svelte` | S2 nested sampling, S3 swarm, S4 sloppiness |
| `/ledger/` | `web/src/routes/ledger/+page.svelte` | S10 evidence ledger |
| `/npe/` | `web/src/routes/npe/+page.svelte` | Amortised local M0 posterior, OOD gate |
| `/thermal/` | `web/src/routes/thermal/+page.svelte` | S6 thermal twin: UKF/RTS, GP, DMDc, control race |
| `/design/` | `web/src/routes/design/+page.svelte` | S8 EIG terrain and designer game |
| `/explore/` | `web/src/routes/explore/+page.svelte` | S5 morph: M0 → M1 transport |
| `/story/` | `web/src/routes/story/+page.svelte` | Guided tour, keyboard operable |

Every route is prerendered, has an axe check in CI, a reduced-motion equivalent and a table equivalent of its canvas.

### Documentation

`README.md`, `AGENTS.md`, `CONTRIBUTING.md`, `SUPPORT.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `GLOSSARY.md`, `CHANGELOG.md`, `CITATION.cff`, `NOTICE`, `LICENSE`, plus `docs/`: `model`, `architecture`, `validation`, `physics-audit`, `data`, `a11y`, `licences`, `roadmap`, `adr/`, `measurements/`, `assets/`, `agents/`.

The GitHub wiki is enabled on the repository but holds no pages.

### Assets and automation

`.github/workflows/`: `ci`, `deploy`, `docs-check`, `ledger`, `refs`, `routes`, `thermal-hmc`. CI runs `cargo fmt`, `cargo clippy -D warnings`, `cargo test --workspace`, `npm run check`, `npm run build`, unit tests, Playwright (Chromium, Firefox, WebKit) with axe, Lighthouse budgets, size budgets and link checks.

## 2. Brand facts (do not change)

- Name: **Band-Gap Observatory**. Tagline: *How wide is the gap, and how sure are we?*
- The look is "Spectral Instrument": darkroom canvas, hairline panels, and **light as the only saturated colour**. The accent is set at runtime from the computed gap colour (`--gap-colour`, fallback `oklch(0.8 0.16 70)`), with a daylight theme.
- Type: Instrument Serif for display, system UI sans for body, monospace with tabular numerals for data.
- Voice: plain, honest, numbers first. Nothing is presented as measured when it is simulated.

## 3. Constraints that decide the work

1. **No runtime backend.** Static Pages only.
2. **No `SharedArrayBuffer`.** Parallelism is separate workers with separate WASM instances.
3. **Budgets:** JS 150 KB, CSS 30 KB, WASM 700 KB, fonts 150 KB, total 60 MB gzip. Current build: JS 127.6 KB, CSS 15.8 KB, WASM 183.6 KB, total 844.3 KB.
4. **Every published number traces to a test, an artifact or a cited source** (`docs/validation.md`).
5. **The lost recordings are never reconstructed.**

## 4. Theme Manifest (adapted)

```ts
character: {
  archetype: 'editorial',        // long-form reading with interactive figures
  preset: 'aurora',              // dark, luminous, hairline: the existing darkroom
  modifiers: ['glow', 'grain'],  // already present in tokens and the hero scene
  mood: ['rigorous', 'calm', 'luminous'],
  accentHue: 70,                 // the fallback gap colour; overridden at runtime by E_g
  accent2Hue: 265,               // the darkroom neutral tint
  defaultTheme: 'dark',
  motifs: ['soft-glow', 'grain'],
}
stage: {
  kind: 'diagram3d',
  concept: 'An electron sea separated by the gap, heated by a slider, emitting in the computed colour.',
  interaction: 'param-slider',
  fallback: 'static poster plus the accessible readout table',
}
motion: { intensity: 'minimal', smoothScroll: false, pageTransitions: true }
repoDocs: {
  banner: 'none',            // the real product screenshot is stronger than a generated banner
  badgeStyle: 'flat-square',
  badges: ['ci', 'deploy', 'licence', 'node', 'rust'],
  diagrams: 'mermaid',
  wiki: 'synced',
  agentsFile: true,
  emoji: 'none',
}
```

`preset: 'aurora'` is the guide's closest base look: dark, luminous, developer-native, hairline surfaces, medium motion. The project's *editorial* reading rhythm (serif display, long prose, figures with captions) comes from `archetype: 'editorial'`, which the guide resolves after the preset. The preset changes tokens only, and no token changes here.

## 5. Departure from the guide, with a reason

**The site stays on SvelteKit, not Astro + Starlight.** The guide's section 15.3 permits this with a written reason; this is that reason.

- The ten scenes are not documents. They are interactive instruments that share one worker pool, one WASM module compiled once and transferred to each worker, one typed-array protocol and one Playwright suite. Astro islands would wrap each scene in its own framework boundary and re-create the pool per island, or force a rewrite of the protocol.
- The PWA, the service-worker precache list, the base-path handling, the size-budget gate and the installed-route measurements are all built on this app shell. A migration is a new project, not a restyle.
- The guide's own rule is to preserve content and URLs and to make small, reviewable changes. A framework swap would touch every route at once.

What still applies from the guide, and is done here:

- The Core/Stage split is already the project's split: prose is HTML, every scene is an enhancement with a table and a reduced-motion state.
- Tokens, one accent hue, dark and light themes, `prefers-reduced-motion`, focus rings, 44 px targets, axe in CI.
- Landing structure (hero → proof → scenes → quick start → docs → honesty → footer).
- Repository documentation system: banner, flat-square badges, mermaid, quick start, docs table, wiki.

## 6. Risk list

| Risk | Handling |
|---|---|
| Landing rewrite drops the live readout or the S0 scene | Keep both in place; only add sections and reorder |
| New nav links break existing smoke tests | Run `smoke`, `design`, `explore` specs after the edit |
| Wiki pages duplicate `docs/` and drift | Wiki is a short entry point that links to `docs/`; no measured claim lives only in the wiki |
| Badge URLs 404 after a workflow rename | Only link workflows that exist and are on `main` |
| Size budget creeps over 150 KB JS | Measured after the build; no new dependency |

## 7. URL map

No route moves. `/about` is listed in `docs/architecture.md` as a planned route but does not exist yet; the README's documentation table is its current stand-in. No stub pages are needed.

## 8. Out of scope

- No animation library is added. The existing CSS motion and the scene code already meet the guide's motion rules.
- No Starlight sidebar or Pagefind search: the site has nine routes, and the README's documentation table plus in-page nav are the index.
- No generated OG banner: the committed `/infer/` screenshot is real output and is the honest choice for `repoDocs.banner: 'none'`.
