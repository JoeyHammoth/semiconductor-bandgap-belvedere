<script lang="ts">
  import { onMount } from 'svelte';
  import { EnginePool, defaultPoolSize } from '../../lib/engine/pool';
  import type { MorphReportResult } from '../../lib/engine/protocol';
  import { wasmBase } from '../../lib/infer/case';
  import StatusBar from '../../lib/ui/StatusBar.svelte';

  let pool: EnginePool | null = null;
  let report = $state<MorphReportResult | null>(null);
  let frame = $state(0);
  let error = $state<string | null>(null);
  let running = $state(false);
  let playing = $state(false);
  let daylight = $state(false);
  let reducedMotion = $state(false);
  let canvas = $state<HTMLCanvasElement | null>(null);
  let readyToDraw = $state(false);
  let playTimer: ReturnType<typeof setInterval> | undefined;

  const commit = typeof __COMMIT_HASH__ === 'string' ? __COMMIT_HASH__ : 'dev';
  const SEED = 0x0e16_0e16;
  const PARTICLES = 500;

  const lastFrame = $derived(report ? report.frameCount - 1 : 0);
  const currentFrame = $derived(Math.min(frame, lastFrame));

  function meV(value: number): string {
    return (value * 1e3).toFixed(3);
  }

  function stopPlayback() {
    if (playTimer) clearInterval(playTimer);
    playTimer = undefined;
    playing = false;
  }

  function startPlayback() {
    if (!report || reducedMotion) return;
    stopPlayback();
    playing = true;
    playTimer = setInterval(() => {
      if (!report || frame >= report.frameCount - 1) {
        stopPlayback();
        return;
      }
      frame += 1;
    }, 45);
  }

  const description = $derived.by(() => {
    if (!report) return 'S5 Morph has not run yet.';
    return `S5 Morph. Frame ${currentFrame + 1} of ${report.frameCount}. ${
      report.particleCount
    } synthetic particles flow from the M0 posterior to the M1 posterior. Wasserstein-2 from the coupling is ${report.w2Plan.toFixed(
      4,
    )} pooled standard deviations. Mean E_g ${meV(report.sourceMean[0])} to ${meV(
      report.targetMean[0],
    )} meV; sd E_g ${meV(report.sourceSd[0])} to ${meV(report.targetSd[0])} meV.`;
  });

  function applyTheme() {
    document.documentElement.dataset.theme = daylight ? 'daylight' : 'darkroom';
    localStorage.setItem('bgo-theme', daylight ? 'daylight' : 'darkroom');
  }

  function toggleTheme() {
    daylight = !daylight;
    applyTheme();
  }

  function colourFor(share: number): string {
    // Sloppy displacement is cool, stiff displacement warm. The share comes
    // from the engine, not from this page.
    const sloppy = [110, 150, 245];
    const stiff = [247, 178, 96];
    const channel = (index: number) =>
      Math.round(sloppy[index] + (stiff[index] - sloppy[index]) * share);
    return `rgb(${channel(0)}, ${channel(1)}, ${channel(2)})`;
  }

  function draw() {
    const element = canvas;
    const data = report;
    if (!element || !data) return;
    const width = Math.max(320, Math.floor(element.clientWidth));
    const height = Math.max(320, Math.floor(element.clientHeight));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (element.width !== width * dpr) element.width = width * dpr;
    if (element.height !== height * dpr) element.height = height * dpr;

    const context = element.getContext('2d');
    if (!context) return;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);

    const styles = getComputedStyle(document.documentElement);
    const ink = styles.getPropertyValue('--ink').trim() || 'CanvasText';
    const dim = styles.getPropertyValue('--ink-dim').trim() || 'CanvasText';
    const hair = styles.getPropertyValue('--hair').trim() || 'CanvasText';

    const plot = { x: 66, y: 22, width: width - 92, height: height - 74 };
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    const include = (x: number, y: number) => {
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    };
    for (let index = 0; index < data.source.length; index += 2) {
      include(data.source[index], data.source[index + 1]);
      include(data.target[index], data.target[index + 1]);
    }
    if (!Number.isFinite(minX) || !Number.isFinite(minY)) return;
    const padX = (maxX - minX) * 0.06 || 1e-4;
    const padY = (maxY - minY) * 0.06 || 1e-4;
    minX -= padX;
    maxX += padX;
    minY -= padY;
    maxY += padY;
    const xScale = (value: number) => plot.x + ((value - minX) / (maxX - minX)) * plot.width;
    const yScale = (value: number) =>
      plot.y + plot.height - ((value - minY) / (maxY - minY)) * plot.height;

    context.font = '10px ui-monospace, monospace';
    context.textBaseline = 'middle';
    context.strokeStyle = hair;
    context.lineWidth = 1;
    context.strokeRect(plot.x, plot.y, plot.width, plot.height);
    context.fillStyle = dim;
    for (let tick = 0; tick <= 4; tick += 1) {
      const x = plot.x + (tick / 4) * plot.width;
      const y = plot.y + plot.height - (tick / 4) * plot.height;
      context.strokeStyle = hair;
      context.beginPath();
      context.moveTo(x, plot.y);
      context.lineTo(x, plot.y + plot.height);
      context.stroke();
      context.beginPath();
      context.moveTo(plot.x, y);
      context.lineTo(plot.x + plot.width, y);
      context.stroke();
      context.textAlign = 'center';
      context.fillText(
        (minX + (tick / 4) * (maxX - minX)).toFixed(4),
        x,
        plot.y + plot.height + 14,
      );
      context.textAlign = 'right';
      context.fillText((minY + (tick / 4) * (maxY - minY)).toFixed(3), plot.x - 8, y);
    }

    // The two endpoint clouds are the model posteriors; the moving particles
    // follow the engine's path exactly.
    context.globalAlpha = 0.3;
    context.fillStyle = dim;
    for (let index = 0; index < data.source.length; index += 2) {
      context.beginPath();
      context.arc(xScale(data.source[index]), yScale(data.source[index + 1]), 1.2, 0, Math.PI * 2);
      context.fill();
    }
    for (let index = 0; index < data.target.length; index += 2) {
      context.beginPath();
      context.arc(xScale(data.target[index]), yScale(data.target[index + 1]), 1.2, 0, Math.PI * 2);
      context.fill();
    }
    context.globalAlpha = 1;

    const stride = data.particleCount * data.dimension;
    const offset = currentFrame * stride;
    const trailFrom = Math.max(0, currentFrame - 3);
    const share = data.stiffShare;
    for (let particle = 0; particle < data.particleCount; particle += 1) {
      const index = offset + particle * data.dimension;
      const x = data.trajectory[index];
      const y = data.trajectory[index + 1];
      context.strokeStyle = colourFor(share[particle] ?? 0);
      context.globalAlpha = 0.55;
      context.lineWidth = 1;
      context.beginPath();
      for (let step = trailFrom; step <= currentFrame; step += 1) {
        const trail = step * stride + particle * data.dimension;
        const tx = data.trajectory[trail];
        const ty = data.trajectory[trail + 1];
        if (step === trailFrom) context.moveTo(xScale(tx), yScale(ty));
        else context.lineTo(xScale(tx), yScale(ty));
      }
      context.stroke();
      context.globalAlpha = 0.95;
      context.fillStyle = colourFor(share[particle] ?? 0);
      context.beginPath();
      context.arc(xScale(x), yScale(y), 1.7, 0, Math.PI * 2);
      context.fill();
    }
    context.globalAlpha = 1;

    context.fillStyle = ink;
    context.textAlign = 'left';
    context.fillText(`t = ${(currentFrame / Math.max(1, lastFrame)).toFixed(2)}`, plot.x, 10);
    context.fillStyle = dim;
    context.textAlign = 'right';
    context.fillText(`W2 ${data.w2Plan.toFixed(3)} (pooled sd)`, plot.x + plot.width, 10);
    context.textAlign = 'center';
    context.fillText('E_g (eV) at 340 K', plot.x + plot.width / 2, height - 14);
    context.save();
    context.translate(16, plot.y + plot.height / 2);
    context.rotate(-Math.PI / 2);
    context.fillText('ln B', 0, 0);
    context.restore();
  }

  async function run() {
    if (running) return;
    running = true;
    error = null;
    try {
      pool ??= new EnginePool(defaultPoolSize(), wasmBase());
      const response = await pool.morphReport(PARTICLES, SEED);
      if (!response.ok) throw new Error(response.error);
      const value = response.value;
      if (typeof value !== 'object' || value === null || !('trajectory' in value)) {
        throw new Error('morph worker returned no transport paths');
      }
      report = value as unknown as MorphReportResult;
      frame = reducedMotion ? report.frameCount - 1 : 0;
      if (!reducedMotion) startPlayback();
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause);
    } finally {
      running = false;
    }
  }

  onMount(() => {
    daylight = localStorage.getItem('bgo-theme') === 'daylight';
    applyTheme();
    reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    readyToDraw = true;
    const element = canvas;
    const observer = element ? new ResizeObserver(() => draw()) : null;
    if (element && observer) observer.observe(element);
    void run();
    return () => {
      observer?.disconnect();
      stopPlayback();
      pool?.dispose();
      pool = null;
    };
  });

  $effect(() => {
    void daylight;
    report;
    currentFrame;
    if (readyToDraw) draw();
  });
</script>

<svelte:head>
  <title>Morph — Band-Gap Observatory</title>
  <meta
    name="description"
    content="Synthetic M0 posterior particles transported onto the M1 posterior along a Sinkhorn coupling, with displacement trails coloured by the stiff and sloppy Fisher directions."
  />
</svelte:head>

<div class="shell">
  <header class="top">
    <a class="mark" href="../" aria-label="Band-Gap Observatory home">
      <span class="aperture" aria-hidden="true"></span><span>Band-Gap Observatory</span>
    </a>
    <nav aria-label="Sections">
      <a href="../">Home</a>
      <a href="../infer/">Infer</a>
      <a href="../evidence/">Evidence</a>
      <a href="../npe/">Instant</a>
      <a href="../thermal/">Thermal</a>
      <a href="../design/">Design</a>
      <a href="../colour/">Colour</a>
      <a href="../explore/" aria-current="page">Morph</a>
      <a href="../story/">Story</a>
      <button class="theme" type="button" onclick={toggleTheme} aria-pressed={daylight}>
        {daylight ? 'Darkroom' : 'Daylight'}
      </button>
    </nav>
  </header>

  <main>
    <p class="eyebrow">Phase 5 · S5 · synthetic transport</p>
    <h1>What an assumption does to the posterior</h1>
    <p class="lede">
      The lab's model fixes the prefactor exponent. Let it float and the posterior moves: the
      gradient of the diode equation lets the gap trade against ln B, so removing that assumption
      opens a direction the five-point design had pinned shut. The particles below travel along the
      optimal-transport map between the two beliefs.
    </p>

    <section class="panel run" aria-labelledby="run-title">
      <div>
        <h2 id="run-title">M0 to M1 on the same seven points</h2>
        <p class="caveat">
          Both clouds are synthetic Gaussian draws from the linearised M0 and M1 posteriors at 1.05
          eV and ln B = 5.5, with σ = 125.3 µV at 280–400 K and 0.3 mA. M1's particles are its
          marginal over <em>E</em><sub>g</sub> and ln B after marginalising η. No lab data and no measured
          particle set is used, and nothing here reproduces Table 1.
        </p>
        <p class="caveat model-note">
          The issue for this scene names M4 as the target model. The engine's reported-coordinate
          Jacobian supports M0 and M1 only — M2 to M4 parameterise their latent vectors through a
          transform, and mixing latent and reported derivatives would make the two clouds
          incomparable — so the target here is M1, the bare <em>T</em><sup>η</sup> prefactor, and the
          page says so rather than labelling an M1 cloud M4.
        </p>
      </div>
      <button type="button" onclick={run} disabled={running} data-testid="morph-run">
        {running ? 'Transforming…' : report ? 'Recompute' : 'Compute transport'}
      </button>
      {#if error}<p class="error" role="status">{error}</p>{/if}
    </section>

    {#if report}
      <section class="result" data-testid="morph" aria-labelledby="morph-title">
        <div class="section-head">
          <h2 id="morph-title">Displacement interpolation</h2>
          <span class="badge" data-testid="morph-w2">
            W2 {report.w2Plan.toFixed(4)} pooled sd
          </span>
        </div>
        <figure class="plot">
          <div class="canvas-wrap" role="img" aria-label={description}>
            <canvas bind:this={canvas} aria-hidden="true"></canvas>
          </div>
          <figcaption>
            Each particle follows the path the Rust interpolation returned, frame by frame; the page
            never interpolates on its own. The faint clouds are the two posteriors. Trails run from
            the stiff end of the Fisher spectrum to the sloppy end: an orange trail moves along the
            direction the data constrains, a blue trail along the direction it does not.
          </figcaption>
        </figure>

        <div class="controls">
          {#if !reducedMotion}
            <button
              type="button"
              class="secondary"
              onclick={() => (playing ? stopPlayback() : startPlayback())}
              disabled={!report}
            >
              {playing ? 'Pause' : 'Play'}
            </button>
            <button
              type="button"
              class="secondary"
              onclick={() => {
                stopPlayback();
                frame = 0;
              }}
              disabled={!report}
            >
              Restart
            </button>
          {:else}
            <span class="static-note">Reduced motion: the last frame is shown.</span>
          {/if}
          <label class="control" for="morph-frame">
            <span>Frame</span>
            <input
              id="morph-frame"
              type="range"
              min="0"
              max={lastFrame}
              step="1"
              value={currentFrame}
              oninput={(event) => {
                stopPlayback();
                frame = Number((event.currentTarget as HTMLInputElement).value);
              }}
              data-testid="morph-frame"
            />
            <span class="tabular" data-testid="morph-progress">
              {currentFrame + 1} / {report.frameCount}
            </span>
          </label>
          <span class="legend" aria-hidden="true">
            <i class="swatch stiff"></i>stiff
            <i class="swatch sloppy"></i>sloppy
          </span>
        </div>

        <div class="metrics">
          <p>
            <span class="label">Particles</span>
            <strong class="tabular">{report.particleCount}</strong>
          </p>
          <p>
            <span class="label">Coupling sweeps</span>
            <strong class="tabular">{report.sinkhornIterations}</strong>
          </p>
          <p>
            <span class="label">Marginal error</span>
            <strong class="tabular">{report.sinkhornMarginalError.toExponential(2)}</strong>
          </p>
          <p>
            <span class="label">Entropic weight ε</span>
            <strong class="tabular">{report.sinkhornEpsilon.toFixed(3)}</strong>
          </p>
        </div>

        <p class="status" role="status" aria-live="polite">
          {report.sinkhornConverged
            ? 'The coupling reached the requested marginal tolerance.'
            : 'The coupling did not reach the requested tolerance; this frame is reported, not hidden.'}
          W2 is <code>sqrt(&lt;plan, cost&gt;)</code> in pooled posterior standard deviations — the
          number the coupling test validates, not a client-side estimate. The assignment's own
          distance at <code>t = 0</code> is {report.w2Matched.toFixed(4)}.
        </p>

        <h3 class="subhead">Before and after</h3>
        <table class="data-table" data-testid="morph-table">
          <caption>
            S5 accessible equivalent: the two synthetic posteriors the particles come from
          </caption>
          <thead>
            <tr>
              <th scope="col">Cloud</th>
              <th scope="col">E_g mean (eV)</th>
              <th scope="col">E_g sd (meV)</th>
              <th scope="col">ln B mean</th>
              <th scope="col">ln B sd</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">M0 (lab model)</th>
              <td>{report.sourceMean[0].toFixed(4)}</td>
              <td>{meV(report.sourceSd[0])}</td>
              <td>{report.sourceMean[1].toFixed(4)}</td>
              <td>{report.sourceSd[1].toFixed(4)}</td>
            </tr>
            <tr>
              <th scope="row">M1 (+ T^η)</th>
              <td>{report.targetMean[0].toFixed(4)}</td>
              <td>{meV(report.targetSd[0])}</td>
              <td>{report.targetMean[1].toFixed(4)}</td>
              <td>{report.targetSd[1].toFixed(4)}</td>
            </tr>
          </tbody>
        </table>
        <p class="receipt">
          The E_g sd widens by a factor of
          {(report.targetSd[0] / report.sourceSd[0]).toFixed(1)} and the ln B sd by
          {(report.targetSd[1] / report.sourceSd[1]).toFixed(1)} when η is marginalised. That is the sloppy
          direction the S4 Fisher spectrum shows: the data constrain one combination, and freeing the
          prefactor spends the constraint there. The M0 information condition number is
          {report.conditionNumber.toFixed(1)}. Seed 0x{report.seed.toString(16)}; the same seed
          reproduces the same clouds and the same paths.
        </p>

        <h3 class="subhead">What is and is not claimed</h3>
        <p class="caveat">
          This is a visual argument about a synthetic linear-Gaussian model, not evidence about the
          lost lab recordings. It uses the same linearised Jacobian the design and Fisher scenes
          use. The paths are the plan's hard assignment — each source particle follows the target it
          sends the most mass to — so the coupling's cost and the assignment's distance are reported
          separately instead of being conflated.
        </p>
      </section>

      <StatusBar backend="wasm" core="morph" phase="Phase 5" {commit} />
    {/if}
  </main>
</div>

<style>
  .shell {
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  .top {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    align-items: center;
    justify-content: space-between;
    padding: 1rem clamp(1rem, 4vw, 3rem);
    border-bottom: var(--hairline);
  }
  .mark {
    display: inline-flex;
    gap: 0.6rem;
    align-items: center;
    color: var(--ink);
    text-decoration: none;
    font-size: 0.9rem;
  }
  .aperture {
    width: 0.9rem;
    height: 0.9rem;
    border-radius: 50%;
    border: 1px solid var(--accent);
    box-shadow: inset 0 0 0 3px var(--surface);
    background: var(--accent);
  }
  nav {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    font-size: 0.82rem;
  }
  nav a {
    color: var(--ink-dim);
    text-decoration: none;
  }
  nav a[aria-current='page'] {
    color: var(--accent);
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
  main {
    flex: 1;
    width: var(--page);
    margin: 0 auto;
    padding: clamp(2rem, 6vw, 5rem) 0 4rem;
  }
  h1 {
    font-size: var(--step-3);
    margin: 0.5rem 0 1rem;
    max-width: 22ch;
  }
  h2 {
    font-size: var(--step-2);
    margin: 0;
  }
  .lede {
    max-width: 72ch;
    color: var(--ink-dim);
  }
  .run {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    justify-content: space-between;
    align-items: center;
    padding: 1.2rem;
    margin: 2rem 0;
  }
  .run h2 {
    font-size: var(--step-1);
  }
  button {
    min-height: 44px;
    padding: 0.7rem 1rem;
    border-radius: 999px;
    border: 1px solid var(--accent);
    background: color-mix(in oklch, var(--accent), transparent 75%);
    color: var(--ink);
    cursor: pointer;
  }
  button:disabled {
    opacity: 0.55;
    cursor: wait;
  }
  .secondary {
    border-color: var(--hairline);
    background: transparent;
    color: var(--ink-dim);
  }
  .caveat,
  .error,
  .receipt,
  .status {
    font-size: 0.8rem;
    color: var(--ink-dim);
    max-width: 80ch;
  }
  .model-note {
    border-left: 2px solid var(--hairline);
    padding-left: 0.7rem;
  }
  .error {
    color: oklch(0.78 0.12 40);
    flex-basis: 100%;
  }
  .result {
    margin-top: 3rem;
  }
  .section-head {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    align-items: center;
    justify-content: space-between;
  }
  .badge {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    padding: 0.3rem 0.6rem;
    border-radius: 999px;
    border: 1px solid var(--hairline);
    color: oklch(0.82 0.15 40);
  }
  .plot {
    margin: 1rem 0 0.4rem;
  }
  .canvas-wrap canvas {
    display: block;
    width: 100%;
    height: 420px;
    background: var(--surface);
    border: var(--hairline);
    border-radius: var(--radius);
  }
  figcaption {
    font-size: 0.78rem;
    color: var(--ink-dim);
    padding-top: 0.4rem;
    max-width: 80ch;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    align-items: end;
    margin: 0.9rem 0;
  }
  .control {
    display: grid;
    gap: 0.25rem;
    min-width: min(22rem, 100%);
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--ink-dim);
  }
  .control input {
    width: 100%;
    min-height: 44px;
    accent-color: var(--accent);
  }
  .static-note {
    color: var(--ink-dim);
    font-family: var(--font-mono);
    font-size: 0.7rem;
  }
  .legend {
    display: inline-flex;
    gap: 0.4rem;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--ink-dim);
  }
  .swatch {
    display: inline-block;
    width: 0.9rem;
    height: 0.9rem;
    border-radius: 50%;
  }
  .swatch.stiff {
    background: rgb(247, 178, 96);
  }
  .swatch.sloppy {
    background: rgb(110, 150, 245);
  }
  .metrics {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.7rem;
    margin: 1rem 0 0.8rem;
  }
  .metrics p {
    margin: 0;
    padding: 0.7rem;
    border: var(--hairline);
    border-radius: 8px;
  }
  .label {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.64rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-dim);
  }
  .metrics strong,
  .tabular {
    font-variant-numeric: tabular-nums;
  }
  .metrics strong {
    display: block;
    margin-top: 0.2rem;
  }
  .subhead {
    font-size: var(--step-1);
    margin: 2rem 0 0.8rem;
  }
  .data-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-mono);
    font-size: 0.78rem;
  }
  .data-table caption {
    text-align: left;
    color: var(--ink-dim);
    font-size: 0.75rem;
    padding-bottom: 0.5rem;
  }
  .data-table th,
  .data-table td {
    text-align: left;
    padding: 0.45rem 0.5rem;
    border-bottom: var(--hairline);
  }
  @media (prefers-reduced-motion: no-preference) {
    .swatch {
      transition: background-color 200ms ease;
    }
  }
  @media (max-width: 860px) {
    .metrics {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
</style>
