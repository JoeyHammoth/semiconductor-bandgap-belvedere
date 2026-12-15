<script lang="ts">
  import { onMount } from 'svelte';
  import { EnginePool, defaultPoolSize } from '../lib/engine/pool';
  import HeroGap from '../lib/scenes/HeroGap.svelte';
  import ShareCard from '../lib/ui/ShareCard.svelte';
  import StatusBar from '../lib/ui/StatusBar.svelte';
  import { DEFAULT_STATE, decodeState, encodeState } from '../lib/state/permalink';

  // Si literature Varshni set, resolved by the Phase 0 physics audit and
  // labelled as literature in the UI; never presented as a measured value.
  const SI = { eg0: 1.1557, alpha: 7.021e-4, beta: 1108 };

  // Recorded output of the Rust/WASM core at the three table temperatures.
  // Used only when the core cannot load, so the published readout and static
  // table stay reachable with WASM absent; it is labelled as a fallback.
  const STATIC_TABLE = [
    { t: 250, eg: 1.123 },
    { t: 300, eg: 1.111 },
    { t: 350, eg: 1.097 },
  ];

  let pool: EnginePool | null = null;
  let backend = $state<'detecting' | 'webgpu' | 'webgl2' | 'static'>('detecting');
  let daylight = $state(false);
  let core = $state('starting');
  let temperature = $state(DEFAULT_STATE.temperature);
  let gap = $state<number | null>(null);
  let table = $state<{ t: number; eg: number }[]>([]);
  let error = $state<string | null>(null);
  let available = $state(false);

  const commit = typeof __COMMIT_HASH__ === 'string' ? __COMMIT_HASH__ : 'dev';

  // The scene index is static copy, not engine output. A scene that has not
  // shipped says so instead of linking to a route that does not exist.
  const scenes = [
    {
      id: 'S1',
      name: 'The Noisy Line',
      href: 'infer/',
      text: 'The lab straight line, then 500 posterior lines, then the predictive band.',
      shipped: true,
    },
    {
      id: 'S2',
      name: 'Shrinking Light',
      href: 'evidence/',
      text: 'Nested-sampling live points contracting while the evidence accumulates.',
      shipped: true,
    },
    {
      id: 'S3',
      name: 'The Swarm',
      href: 'evidence/',
      text: 'Stein particles flowing into the posterior, measured against MCMC.',
      shipped: true,
    },
    {
      id: 'S4',
      name: 'Sloppiness',
      href: 'evidence/',
      text: 'A Fisher ellipsoid thin as a needle, and the slider that thickens it.',
      shipped: true,
    },
    {
      id: 'S5',
      name: 'Morph',
      href: 'explore/',
      text: 'Particles transported into the same fit with a free prefactor exponent.',
      shipped: true,
    },
    {
      id: 'S6',
      name: 'Thermal Twin',
      href: 'thermal/',
      text: 'Latent junction temperature, sensor lag and data-driven time constants.',
      shipped: true,
    },
    {
      id: 'S7',
      name: 'Crystal to Colour',
      href: 'colour/',
      text: 'Band structure and DOS, an LED in its emitted colour, the CIE diagram.',
      shipped: true,
    },
    {
      id: 'S8',
      name: 'Next Measurement',
      href: 'design/',
      text: 'An information-gain terrain, and a race against the D-optimal designer.',
      shipped: true,
    },
    {
      id: 'S10',
      name: 'Evidence Ledger',
      href: 'ledger/',
      text: 'Evidence, Bayes factors, LOO diagnostics and a plain-language verdict.',
      shipped: true,
    },
  ];

  // Recorded facts, not live claims: each one is a row in docs/validation.md.
  const proof = [
    { value: '120 / 120', label: 'design wins over an even sweep' },
    { value: '0.936 · 0.998', label: 'SBC p-values, local M0 flow' },
    { value: '127.6 KB', label: 'JS, gzip, budget 150 KB' },
    { value: '0', label: 'serious axe violations, CI' },
  ];

  const docs = [
    {
      name: 'Validation',
      href: 'https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/validation.md',
      text: 'Every claim, its test, tolerance and artifact.',
    },
    {
      name: 'Model',
      href: 'https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/model.md',
      text: 'The normative physics and statistical model.',
    },
    {
      name: 'Architecture',
      href: 'https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/architecture.md',
      text: 'Boundaries, worker protocol, budgets, deployment.',
    },
    {
      name: 'Physics audit',
      href: 'https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/physics-audit.md',
      text: 'What the lab numbers actually mean.',
    },
    {
      name: 'Wiki',
      href: 'https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/wiki',
      text: 'The short way in: what it is, how to run it.',
    },
    {
      name: 'Roadmap',
      href: 'https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/roadmap.md',
      text: 'Phases, tasks and the definition of done.',
    },
  ];

  function applyTheme() {
    document.documentElement.dataset.theme = daylight ? 'daylight' : 'darkroom';
    localStorage.setItem('bgo-theme', daylight ? 'daylight' : 'darkroom');
  }

  function toggleTheme() {
    daylight = !daylight;
    applyTheme();
  }

  async function readGap(t: number) {
    if (!pool) return;
    if (!available) {
      const recorded = STATIC_TABLE.find((row) => row.t === Math.round(t));
      gap = recorded ? recorded.eg : null;
      return;
    }
    const result = await pool.varshni(SI.eg0, SI.alpha, SI.beta, t);
    if (result.ok && typeof result.value === 'number') {
      gap = result.value;
      error = null;
    } else if (!result.ok) {
      error = result.error;
    }
  }

  onMount(() => {
    daylight = localStorage.getItem('bgo-theme') === 'daylight';
    applyTheme();

    const hash = window.location.hash.slice(1);
    if (hash) temperature = decodeState(hash).temperature;

    // Workers resolve relative imports against their own chunk URL, so the
    // base must be absolute. The glue is generated, so it is not part of the
    // typed asset manifest; on this root route the document base is the app
    // base (including any configured subpath).
    const glue = new URL('wasm/bgo_wasm.js', document.baseURI);
    const basePath = new URL('../', glue).href.replace(/\/$/, '');
    pool = new EnginePool(defaultPoolSize(), basePath);
    void (async () => {
      const ready = await pool!.version();
      if (!ready.ok) {
        available = false;
        core = 'unavailable';
        error = `core not built: ${ready.error}`;
        table = STATIC_TABLE;
        const recorded = STATIC_TABLE.find((row) => row.t === Math.round(temperature));
        gap = recorded ? recorded.eg : null;
        return;
      }
      available = true;
      core = String(ready.value);
      const temps = [250, 300, 350];
      const values = await Promise.all(
        temps.map((t) => pool!.varshni(SI.eg0, SI.alpha, SI.beta, t)),
      );
      table = temps.map((t, i) => ({
        t,
        eg: values[i].ok && typeof values[i].value === 'number' ? (values[i].value as number) : NaN,
      }));
      await readGap(temperature);
    })();

    return () => {
      pool?.dispose();
      pool = null;
    };
  });

  function onTemperature(event: Event) {
    temperature = Number((event.currentTarget as HTMLInputElement).value);
    void readGap(temperature);
    const state = { ...DEFAULT_STATE, temperature };
    history.replaceState(null, '', `#${encodeState(state)}`);
  }

  const display = $derived(gap === null ? '—' : gap.toFixed(3));
</script>

<svelte:head>
  <title>Band-Gap Observatory — how wide is the gap, and how sure are we?</title>
  <meta
    name="description"
    content="A browser-native, zero-backend instrument for diode thermometry: a gap readout, posterior inference, evidence, a thermal twin and an experiment designer, all running in Rust/WASM."
  />
</svelte:head>

<div class="shell">
  <header class="top">
    <a class="mark" href="./" aria-label="Band-Gap Observatory home">
      <span class="aperture" aria-hidden="true"></span>
      <span>Band-Gap Observatory</span>
    </a>
    <nav aria-label="Sections">
      <a href="#question">Question</a>
      <a href="#scenes">Scenes</a>
      <a href="#start">Start</a>
      <a href="infer/">Infer</a>
      <a href="evidence/">Evidence</a>
      <a href="ledger/">Ledger</a>
      <a href="npe/">Instant</a>
      <a href="thermal/">Thermal</a>
      <a href="colour/">Colour</a>
      <a href="design/">Design</a>
      <a href="explore/">Morph</a>
      <a href="story/">Story</a>
      <a href="#honesty">Honesty</a>
      <a href="https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere#readme">Docs</a>
      <button class="theme" type="button" onclick={toggleTheme} aria-pressed={daylight}>
        {daylight ? 'Darkroom' : 'Daylight'}
      </button>
    </nav>
  </header>

  <main>
    <section class="hero" aria-labelledby="hero-title">
      <p class="eyebrow">Diode thermometry · PHYC30021 · static, zero-backend</p>
      <h1 id="hero-title">How wide is the gap,<br />and how sure are we?</h1>
      <p class="lede">
        A classic, imperfect measurement protocol: a diode's forward voltage against temperature.
        The lab fits a straight line and calls the intercept the band gap. This instrument asks
        which assumptions that line hides, and what the surviving report and simulations can
        actually support.
      </p>

      <div class="readout panel">
        <div class="readout-main">
          <span class="eyebrow">
            Varshni gap at <span class="tabular">{temperature.toFixed(0)}</span> K
          </span>
          <p class="value tabular" aria-live="polite">
            {display}<span class="unit">eV</span>
          </p>
          <p class="caveat">
            Silicon Varshni (1967) parameters, verified in the
            <a
              href="https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/physics-audit.md"
            >
              physics audit
            </a>. Computed in Rust/WASM, not in this component.
          </p>
          {#if !available && error}
            <p class="caveat" data-testid="readout-fallback">
              Static fallback: the recorded table value, not a live reading. The Rust/WASM core is
              unavailable in this browser.
            </p>
          {/if}
        </div>

        <div class="controls">
          <label for="temp">Temperature</label>
          <input
            id="temp"
            type="range"
            min="150"
            max="400"
            step="1"
            value={temperature}
            oninput={onTemperature}
            disabled={!available}
          />
          <div class="range-labels tabular" aria-hidden="true">
            <span>150 K</span><span>400 K</span>
          </div>
          <ShareCard {temperature} {gap} {commit} />
          {#if error}
            <p class="error" role="status">{error}</p>
          {:else if !available}
            <p class="error" role="status">Starting the Rust core…</p>
          {/if}
        </div>
      </div>

      <HeroGap {gap} {temperature} onbackend={(value) => (backend = value)} />

      {#if table.length > 0}
        <table class="readout-table">
          <caption>Static equivalent of the readout above</caption>
          <thead>
            <tr><th scope="col">Temperature (K)</th><th scope="col">Gap (eV)</th></tr>
          </thead>
          <tbody>
            {#each table as row (row.t)}
              <tr><th scope="row">{row.t}</th><td class="tabular">{row.eg.toFixed(3)}</td></tr>
            {/each}
          </tbody>
        </table>
      {/if}
    </section>

    <section class="proof" aria-label="What is verified">
      {#each proof as item (item.label)}
        <p>
          <strong class="tabular">{item.value}</strong>
          <span>{item.label}</span>
        </p>
      {/each}
      <p class="proof-note">
        Recorded in
        <a
          href="https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/validation.md"
        >
          the validation table
        </a>, not asserted here.
      </p>
    </section>

    <section id="question" aria-labelledby="q-title">
      <p class="eyebrow">01 — The question</p>
      <h2 id="q-title">The intercept is not the band gap</h2>
      <div class="prose">
        <p>
          Under the ideal assumptions — no series resistance, unit ideality, a prefactor with no
          temperature dependence — the forward voltage falls on a straight line whose intercept is
          <code>E<sub>g</sub>/q</code>. Relax any one of those and the intercept becomes a mixture
          of the gap, the prefactor and the ideality.
        </p>
        <p>
          Over a 60–100 K window around room temperature, those parameters are nearly collinear.
          That is <em>sloppiness</em>, and it is the honest headline: the data constrain a
          combination far better than they constrain the gap itself.
        </p>
      </div>
    </section>

    <section id="receipt" aria-labelledby="r-title">
      <p class="eyebrow">Receipt 01 — the intercept</p>
      <h2 id="r-title">What the straight line actually estimates</h2>
      <div class="prose">
        <p>
          The lab reports the y-intercept as the band gap. It is not: Varshni curvature alone puts
          the chord extrapolation 37–43 mV above the true 0 K gap over 300–383 K, and a
          temperature-dependent prefactor adds about 29 mV per unit η. The measured intercepts sit
          below even that chord.
        </p>
      </div>
      <table class="readout-table">
        <caption>Report summary intercepts against Varshni (1967) gaps</caption>
        <thead>
          <tr>
            <th scope="col">Diode</th>
            <th scope="col">Fitted intercept (eV)</th>
            <th scope="col">E<sub>g</sub>(0 K) (eV)</th>
            <th scope="col">E<sub>g</sub>(300 K) (eV)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Si (1N4007)</th>
            <td class="tabular">1.002 ± 0.011</td>
            <td class="tabular">1.1557</td>
            <td class="tabular">1.1108</td>
          </tr>
          <tr>
            <th scope="row">Ge (1N60P)</th>
            <td class="tabular">0.646 ± 0.007</td>
            <td class="tabular">0.7412</td>
            <td class="tabular">0.6607</td>
          </tr>
        </tbody>
      </table>
      <p class="caveat">
        The original per-run recordings no longer exist, so this table quotes the report's summary
        and cannot be refitted here. Uncertainties are trend-line spreads, not total uncertainties.
        LEDs are compared with the same die's room-temperature emission instead, because an alloy
        LED has no well-defined 0 K gap. Sources and arithmetic:
        <a
          href="https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/physics-audit.md"
        >
          physics audit
        </a>.
      </p>
    </section>

    <section id="scenes" aria-labelledby="s-title">
      <p class="eyebrow">02 — The instrument</p>
      <h2 id="s-title">Nine ways into the same measurement</h2>
      <p class="prose">
        Each scene asks a different question of the same protocol. Every one runs its physics in
        Rust/WASM, ships a table equal to its drawing, and states when its particles are synthetic.
      </p>
      <ul class="scenes">
        {#each scenes as scene (scene.id)}
          <li class="panel scene-card">
            {#if scene.shipped && scene.href}
              <a href={scene.href}>
                <span class="scene-id">{scene.id}</span>
                <h3>{scene.name}</h3>
                <p>{scene.text}</p>
              </a>
            {:else}
              <div class="scene-pending">
                <span class="scene-id">{scene.id}</span>
                <h3>{scene.name}</h3>
                <p>{scene.text}</p>
                <span class="pending">Planned</span>
              </div>
            {/if}
          </li>
        {/each}
      </ul>
    </section>

    <section id="method" aria-labelledby="m-title">
      <p class="eyebrow">03 — Method</p>
      <h2 id="m-title">Everything runs in your browser</h2>
      <div class="cards">
        <article class="panel card">
          <h3>Inference</h3>
          <p>
            Microcanonical HMC, nested-sampling evidence, Stein particles and amortised posteriors —
            validated against NumPyro offline.
          </p>
        </article>
        <article class="panel card">
          <h3>Information</h3>
          <p>
            Fisher spectra and Cramér–Rao ellipsoids show which parameter combinations the data pin
            down, and which they do not.
          </p>
        </article>
        <article class="panel card">
          <h3>Design</h3>
          <p>
            Expected information gain ranks the next measurement, so the recommendation is a
            calculation rather than an opinion.
          </p>
        </article>
      </div>
    </section>

    <section id="start" aria-labelledby="st-title">
      <p class="eyebrow">04 — Quick start</p>
      <h2 id="st-title">Run it locally</h2>
      <p class="prose">
        Node 24 and a Rust toolchain; <code>wasm-pack</code> 0.15.1 builds the core every scene loads.
        The dev container pins all three if you would rather not install them.
      </p>
      <pre class="quickstart" aria-label="Local setup commands"><code
          >node scripts/setup.mjs
RUSTFLAGS="-C target-feature=+simd128" \
  wasm-pack build crates/bgo-wasm --release --target web --out-dir ../../web/static/wasm
cd web &amp;&amp; npm run dev</code
        ></pre>
      <p class="caveat">
        Full check list and single-test commands are in
        <a
          href="https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/CONTRIBUTING.md"
        >
          CONTRIBUTING.md
        </a>.
      </p>
    </section>

    <section id="honesty" aria-labelledby="h-title">
      <p class="eyebrow">05 — Honesty</p>
      <h2 id="h-title">What this is not</h2>
      <div class="prose">
        <p>
          Not new physics. Not a better band gap than the literature. The measurement is a classic
          teaching experiment, and the straight-line analysis is a known simplification. The
          contribution is the interrogation: which assumptions the protocol supports, how much
          simulations and the surviving summary actually constrain, and what to measure next.
        </p>
        <p>
          Every number traces to code, a cited source or a hash-pinned dataset, and a commit. Claims
          that are not verified are labelled, not hidden. If a sampler diagnostic fails, the site
          does not show a "converged" badge.
        </p>
      </div>
    </section>

    <section class="docs" aria-labelledby="d-title">
      <p class="eyebrow">06 — Documents</p>
      <h2 id="d-title">Read the evidence</h2>
      <ul class="docs-grid">
        {#each docs as doc (doc.name)}
          <li class="panel doc-card">
            <a href={doc.href}>
              <h3>{doc.name}</h3>
              <p>{doc.text}</p>
            </a>
          </li>
        {/each}
      </ul>
    </section>

    <section class="next" aria-labelledby="n-title">
      <h2 id="n-title">Status</h2>
      <p>
        Phase 5 — the design pair and the transport scene are in place: an expected-information-gain
        terrain, the D-optimal designer, and posterior particles transported between two models with
        a measured Wasserstein readout. The thermal readouts, synthetic M0–M4 references,
        fail-closed diagnostics and MCLMC remain the foundation. The original recordings no longer
        exist, so every scene uses labelled simulated and report-anchored data. Full plan in
        <a
          href="https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/roadmap.md"
        >
          the roadmap
        </a>.
      </p>
    </section>
  </main>

  <StatusBar {backend} {core} phase="Phase 5" {commit} />
</div>

<style>
  .shell {
    display: flex;
    flex-direction: column;
    min-height: 100dvh;
  }

  .top {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    justify-content: space-between;
    align-items: center;
    width: var(--page);
    margin: 0 auto;
    padding: 1.2rem 0;
    border-bottom: var(--hairline);
  }

  .mark {
    display: inline-flex;
    gap: 0.6rem;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink);
    text-decoration: none;
  }

  .aperture {
    width: 0.7rem;
    height: 0.7rem;
    border-radius: 50%;
    border: 1px solid var(--accent);
    box-shadow: 0 0 12px var(--accent);
  }

  nav {
    display: flex;
    flex-wrap: wrap;
    gap: 1.1rem;
    font-size: 0.82rem;
  }

  nav a {
    color: var(--ink-dim);
    text-decoration: none;
  }

  nav a:hover {
    color: var(--ink);
  }

  main {
    flex: 1;
    width: var(--page);
    margin: 0 auto;
    padding: clamp(2rem, 6vw, 5rem) 0 4rem;
  }

  section {
    margin-bottom: clamp(3rem, 7vw, 6rem);
  }

  .hero h1 {
    font-size: var(--step-3);
    max-width: 18ch;
    margin: 0.6rem 0 1.2rem;
    text-wrap: balance;
  }

  .lede {
    max-width: 62ch;
    font-size: 1.1rem;
    color: var(--ink-dim);
  }

  .readout {
    display: grid;
    grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
    gap: 1.5rem;
    padding: clamp(1.2rem, 3vw, 2rem);
    margin: 2rem 0 1rem;
    border-top: 1px solid color-mix(in oklch, var(--accent), transparent 40%);
  }

  @media (max-width: 720px) {
    .readout {
      grid-template-columns: 1fr;
    }
  }

  .value {
    font-family: var(--font-display);
    font-size: clamp(3.4rem, 9vw, 6rem);
    line-height: 0.95;
    margin: 0.4rem 0 0.6rem;
    color: var(--accent);
    text-shadow: 0 0 40px color-mix(in oklch, var(--accent), transparent 70%);
  }

  .unit {
    font-family: var(--font-mono);
    font-size: 1rem;
    margin-left: 0.6rem;
    color: var(--ink-dim);
    letter-spacing: 0.08em;
  }

  .caveat,
  .error {
    font-size: 0.78rem;
    color: var(--ink-dim);
    max-width: 46ch;
  }

  .error {
    color: oklch(0.78 0.12 40);
  }

  .controls {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    justify-content: center;
  }

  .controls label {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ink-dim);
  }

  input[type='range'] {
    width: 100%;
    accent-color: var(--accent);
    min-height: 44px;
  }

  .range-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.7rem;
    color: var(--ink-dim);
  }

  .proof {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0;
    border-top: var(--hairline);
    border-bottom: var(--hairline);
    margin: -1rem 0 clamp(3rem, 7vw, 5rem);
  }

  .proof p {
    margin: 0;
    padding: 1.1rem 1rem;
    border-right: var(--hairline);
  }

  .proof p:last-of-type {
    border-right: 0;
  }

  .proof strong {
    display: block;
    font-family: var(--font-display);
    font-size: 1.5rem;
    font-weight: 400;
    color: var(--accent);
  }

  .proof span {
    font-size: 0.76rem;
    color: var(--ink-dim);
  }

  .proof .proof-note {
    grid-column: 1 / -1;
    border-right: 0;
    border-top: var(--hairline);
    padding: 0.6rem 1rem;
    font-size: 0.74rem;
    color: var(--ink-dim);
  }

  .readout-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-mono);
    font-size: 0.8rem;
    margin-top: 1rem;
  }

  .readout-table caption {
    text-align: left;
    color: var(--ink-dim);
    font-size: 0.75rem;
    padding-bottom: 0.5rem;
  }

  .readout-table th,
  .readout-table td {
    text-align: left;
    padding: 0.4rem 0.6rem;
    border-bottom: var(--hairline);
  }

  h2 {
    font-size: var(--step-2);
    margin: 0.4rem 0 1rem;
    max-width: 24ch;
  }

  .prose {
    max-width: 68ch;
    color: var(--ink-dim);
  }

  .prose code {
    color: var(--ink);
    font-size: 0.92em;
  }

  .scenes {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(255px, 1fr));
    gap: 1rem;
    list-style: none;
    padding: 0;
    margin: 1.4rem 0 0;
  }

  .scene-card a,
  .scene-pending {
    display: block;
    padding: 1.15rem;
    color: inherit;
    text-decoration: none;
  }

  .scene-card a:hover h3,
  .scene-card a:focus-visible h3 {
    color: var(--accent);
  }

  .scene-card {
    transition: border-color var(--ease-out) 160ms;
  }

  .scene-card:hover {
    border-color: color-mix(in oklch, var(--accent), transparent 55%);
  }

  .scene-id {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    letter-spacing: 0.14em;
    color: var(--ink-dim);
  }

  .scene-card h3,
  .doc-card h3 {
    font-size: 1.35rem;
    margin: 0.35rem 0 0.45rem;
  }

  .scene-card p,
  .doc-card p {
    margin: 0;
    color: var(--ink-dim);
    font-size: 0.88rem;
  }

  .scene-pending {
    opacity: 0.72;
  }

  .pending {
    display: inline-block;
    margin-top: 0.6rem;
    font-family: var(--font-mono);
    font-size: 0.66rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink-dim);
    border: var(--hairline);
    border-radius: 999px;
    padding: 0.15rem 0.5rem;
  }

  .cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 1rem;
  }

  .card {
    padding: 1.25rem;
  }

  .card h3 {
    font-size: 1.4rem;
    margin-bottom: 0.5rem;
  }

  .card p {
    color: var(--ink-dim);
    font-size: 0.92rem;
    margin: 0;
  }

  .quickstart {
    margin: 1.2rem 0 0.6rem;
    padding: 1.1rem 1.2rem;
    overflow-x: auto;
    background: var(--surface-2);
    border: var(--hairline);
    border-radius: var(--radius);
    font-size: 0.82rem;
    line-height: 1.75;
    color: var(--ink);
  }

  .docs-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 1rem;
    list-style: none;
    padding: 0;
    margin: 1.4rem 0 0;
  }

  .doc-card a {
    display: block;
    padding: 1rem 1.15rem;
    color: inherit;
    text-decoration: none;
  }

  .doc-card a:hover h3,
  .doc-card a:focus-visible h3 {
    color: var(--accent);
  }

  .next {
    border-top: var(--hairline);
    padding-top: 2rem;
    color: var(--ink-dim);
  }

  .next p {
    max-width: 68ch;
  }

  .theme {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-dim);
    background: transparent;
    border: var(--hairline);
    border-radius: 999px;
    padding: 0.35rem 0.7rem;
    cursor: pointer;
  }

  .theme:hover {
    color: var(--ink);
    border-color: var(--accent);
  }

  @media (prefers-reduced-motion: no-preference) {
    .card,
    .scene-card,
    .doc-card {
      transition:
        transform 220ms var(--ease-out),
        border-color 160ms var(--ease-out);
    }

    .card:hover,
    .scene-card:hover,
    .doc-card:hover {
      transform: translateY(-2px);
    }
  }

  @media (max-width: 840px) {
    .proof {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .proof p:nth-of-type(2) {
      border-right: 0;
    }

    .proof p:nth-of-type(3),
    .proof p:nth-of-type(4) {
      border-top: var(--hairline);
    }
  }

  @media (max-width: 520px) {
    .proof {
      grid-template-columns: 1fr;
    }

    .proof p {
      border-right: 0;
      border-top: var(--hairline);
    }
  }
</style>
