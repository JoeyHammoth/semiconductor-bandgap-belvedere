<script lang="ts">
  import { onMount } from 'svelte';
  import { EnginePool, defaultPoolSize } from '../../lib/engine/pool';
  import type { DesignGameResult, DesignReportResult } from '../../lib/engine/protocol';
  import { wasmBase } from '../../lib/infer/case';
  import { decodeDesignPicks, encodeDesignPicks } from '../../lib/state/design-permalink';
  import StatusBar from '../../lib/ui/StatusBar.svelte';

  let pool: EnginePool | null = null;
  let report = $state<DesignReportResult | null>(null);
  let game = $state<DesignGameResult | null>(null);
  let picks = $state<number[]>([]);
  let error = $state<string | null>(null);
  let running = $state(false);
  let daylight = $state(false);
  let shareNote = $state('');

  const commit = typeof __COMMIT_HASH__ === 'string' ? __COMMIT_HASH__ : 'dev';
  const SEED = 0x0e16_0e16;
  const MAX_ROUNDS = 5;

  interface Candidate {
    index: number;
    temperatureK: number;
    currentA: number;
    bits: number;
    standardErrorBits: number;
    duplicate: boolean;
    dOptimalScore: number;
  }

  const candidates = $derived(
    report
      ? Array.from(report.candidateTemperatureK, (temperatureK, index): Candidate => ({
          index,
          temperatureK,
          currentA: report!.candidateCurrentA[index],
          bits: report!.candidateBits[index],
          standardErrorBits: report!.candidateStandardErrorBits[index],
          duplicate: report!.candidateDuplicate[index] === 1,
          dOptimalScore: report!.candidateDOptimalScore[index],
        }))
      : [],
  );
  const ranked = $derived(candidates.slice().sort((left, right) => right.bits - left.bits));
  const recommended = $derived(report ? candidates[report.dOptimalIndex] : undefined);
  const eigPick = $derived(report ? candidates[report.eigOptimalIndex] : undefined);
  const samePick = $derived(report !== null && report.dOptimalIndex === report.eigOptimalIndex);
  const canPick = $derived(report !== null && picks.length < MAX_ROUNDS && !running);

  function pointLabel(candidate: Candidate | undefined): string {
    if (!candidate) return '—';
    return `${candidate.temperatureK.toFixed(0)} K · ${(candidate.currentA * 1e3).toFixed(1)} mA`;
  }

  function meV(value: number): string {
    return (value * 1e3).toFixed(3);
  }

  // The terrain is the returned EIG grid, drawn as one luminous pillar per
  // candidate. No interpolation and no information is recomputed here: height
  // is `bits / max(bits)` over the values the engine sent.
  const terrain = $derived.by(() => {
    if (!report) return null;
    const temperatures = Array.from(new Set(candidates.map((candidate) => candidate.temperatureK)));
    const currents = Array.from(new Set(candidates.map((candidate) => candidate.currentA)));
    const maximum = Math.max(1e-9, ...candidates.map((candidate) => candidate.bits));
    const width = 880;
    const height = 400;
    const left = 74;
    const right = 24;
    const top = 40;
    const bottom = 62;
    const cellWidth = (width - left - right) / temperatures.length;
    const cellHeight = (height - top - bottom) / currents.length;
    const pillars = candidates.map((candidate) => {
      const column = temperatures.indexOf(candidate.temperatureK);
      const row = currents.indexOf(candidate.currentA);
      const x = left + column * cellWidth + cellWidth / 2;
      const base = top + (row + 1) * cellHeight - 8;
      const barHeight = (candidate.bits / maximum) * (cellHeight - 26);
      return {
        ...candidate,
        x,
        base,
        y: base - barHeight,
        barHeight,
        width: cellWidth * 0.56,
        row,
      };
    });
    return {
      width,
      height,
      pillars,
      temperatures,
      currents,
      cellWidth,
      left,
      top,
      labelY: height - bottom + 26,
      currentX: left - 16,
      tickX: (column: number) => left + column * cellWidth + cellWidth / 2,
      tickY: (row: number) => top + (row + 1) * cellHeight - 8,
      maximum,
    };
  });

  const gameRows = $derived(
    game
      ? Array.from(game.roundIndex, (_, index) => ({
          round: index + 1,
          reader: candidates[game!.readerPick[index]],
          designer: candidates[game!.designerPick[index]],
          readerSd: game!.readerSdEgEv[index],
          designerSd: game!.designerSdEgEv[index],
          matched: game!.matched[index] === 1,
        }))
      : [],
  );

  const race = $derived.by(() => {
    if (!game || !report || game.roundIndex.length === 0) return null;
    const rounds = game.roundIndex.length + 1;
    const reader = [game.initialSdEgEv, ...Array.from(game.readerSdEgEv)];
    const designer = [game.initialSdEgEv, ...Array.from(game.designerSdEgEv)];
    const low = Math.min(...reader, ...designer) * 0.92;
    const high = game.initialSdEgEv * 1.02;
    const width = 880;
    const height = 280;
    const left = 78;
    const right = 24;
    const top = 18;
    const bottom = 44;
    const x = (round: number) => left + ((width - left - right) * round) / Math.max(1, rounds - 1);
    const y = (value: number) =>
      top + (height - top - bottom) * (1 - (value - low) / Math.max(1e-12, high - low));
    const path = (values: number[]) =>
      values
        .map(
          (value, round) =>
            `${round === 0 ? 'M' : 'L'}${x(round).toFixed(1)},${y(value).toFixed(1)}`,
        )
        .join(' ');
    return {
      reader: path(reader),
      designer: path(designer),
      points: {
        reader: reader.map((value, round) => ({ round, value, cx: x(round), cy: y(value) })),
        designer: designer.map((value, round) => ({ round, value, cx: x(round), cy: y(value) })),
      },
      left,
      top,
      right: width - right,
      baseline: height - bottom,
      height,
      rounds,
      labelY: height - bottom + 24,
    };
  });

  const verdict = $derived.by(() => {
    if (!game || !report || game.roundIndex.length === 0) return '';
    const last = game.roundIndex.length - 1;
    const yours = candidates[game.readerPick[last]];
    const theirs = candidates[game.designerPick[last]];
    if (game.matched[last] === 1) {
      return `You matched the designer: ${pointLabel(yours)}.`;
    }
    return `You chose ${pointLabel(yours)}; the designer chose ${pointLabel(theirs)}.`;
  });

  function applyTheme() {
    document.documentElement.dataset.theme = daylight ? 'daylight' : 'darkroom';
    localStorage.setItem('bgo-theme', daylight ? 'daylight' : 'darkroom');
  }

  function toggleTheme() {
    daylight = !daylight;
    applyTheme();
  }

  async function run() {
    if (running) return;
    running = true;
    error = null;
    try {
      pool ??= new EnginePool(defaultPoolSize(), wasmBase());
      const response = await pool.designReport(SEED);
      if (!response.ok) throw new Error(response.error);
      const value = response.value;
      if (typeof value !== 'object' || value === null || !('candidateBits' in value)) {
        throw new Error('design worker returned no EIG grid');
      }
      report = value as unknown as DesignReportResult;
      game = null;
      picks = [];
      shareNote = '';
      remember();
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause);
    } finally {
      running = false;
    }
  }

  /** Replay one run of picks through the engine and keep it if it is valid. */
  async function applyPicks(next: number[]): Promise<boolean> {
    error = null;
    running = true;
    try {
      pool ??= new EnginePool(defaultPoolSize(), wasmBase());
      const response = await pool.designGame(new Uint32Array(next));
      if (!response.ok) throw new Error(response.error);
      game = response.value as unknown as DesignGameResult;
      picks = next;
      return true;
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause);
      return false;
    } finally {
      running = false;
    }
  }

  /** Keep the picks in the URL so a run is a link. */
  function remember() {
    const hash = encodeDesignPicks(picks);
    history.replaceState(null, '', hash || window.location.pathname + window.location.search);
    shareNote = '';
  }

  async function choose(candidate: Candidate) {
    if (!report || !canPick || candidate.duplicate) return;
    if (picks.includes(candidate.index)) return;
    if (await applyPicks([...picks, candidate.index])) remember();
  }

  function replay() {
    picks = [];
    game = null;
    error = null;
    remember();
  }

  async function share() {
    try {
      await navigator.clipboard.writeText(window.location.href);
      shareNote = 'Link copied.';
    } catch {
      shareNote = 'Copy failed; the address bar already holds the link.';
    }
  }

  onMount(() => {
    daylight = localStorage.getItem('bgo-theme') === 'daylight';
    applyTheme();
    const hashPicks = decodeDesignPicks(window.location.hash);
    void (async () => {
      await run();
      if (report && hashPicks.length > 0 && (await applyPicks(hashPicks))) remember();
    })();
    return () => {
      pool?.dispose();
      pool = null;
    };
  });
</script>

<svelte:head>
  <title>Next measurement — Band-Gap Observatory</title>
  <meta
    name="description"
    content="A synthetic M0 expected-information-gain terrain, the D-optimal measurement it recommends, and a reader-versus-designer posterior-width game."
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
      <a href="../design/" aria-current="page">Design</a>
      <a href="../colour/">Colour</a>
      <a href="../explore/">Morph</a>
      <a href="../story/">Story</a>
      <button class="theme" type="button" onclick={toggleTheme} aria-pressed={daylight}>
        {daylight ? 'Darkroom' : 'Daylight'}
      </button>
    </nav>
  </header>

  <main>
    <p class="eyebrow">Phase 5 · S8 · synthetic design</p>
    <h1>What should we measure next?</h1>
    <p class="lede">
      The five-point start design has already narrowed the belief. Each candidate temperature and
      current on this grid is scored by what it would add in bits, and by the D-optimal criterion
      the designer actually plays. Then you pick against the designer, round by round, and watch the
      posterior width of <em>E</em><sub>g</sub> fall.
    </p>

    <section class="panel run" aria-labelledby="run-title">
      <div>
        <h2 id="run-title">The M0 design grid</h2>
        <p class="caveat">
          Synthetic only. This is a linearised M0 forward model at a nominal 1.05 eV and ln B = 5.5,
          with σ = 125.3 µV. The belief is the posterior after 300, 320, 340, 360 and 380 K at 0.3
          mA. No measurement is being taken and no lab data is used.
        </p>
      </div>
      <button type="button" onclick={run} disabled={running} data-testid="design-run">
        {running && !report ? 'Evaluating…' : 'Recompute'}
      </button>
      {#if error}<p class="error" role="status">{error}</p>{/if}
    </section>

    {#if report && terrain}
      <section class="result" data-testid="design" aria-labelledby="terrain-title">
        <div class="section-head">
          <h2 id="terrain-title">Expected information gain over (T, I)</h2>
          <span class="badge" data-testid="design-belief">
            prior sd E_g {meV(report.beliefSdEgEv)} meV · ln B {report.beliefSdLnB.toFixed(3)}
          </span>
        </div>
        <figure class="plot">
          <svg
            class="terrain"
            viewBox={`0 0 ${terrain.width} ${terrain.height}`}
            aria-hidden="true"
            data-testid="design-terrain"
          >
            <defs>
              <linearGradient id="pillar" x1="0" y1="1" x2="0" y2="0">
                <stop offset="0%" stop-color="currentColor" stop-opacity="0.18" />
                <stop offset="100%" stop-color="currentColor" stop-opacity="0.95" />
              </linearGradient>
            </defs>
            <line
              class="axis"
              x1={terrain.left - 12}
              y1={terrain.top}
              x2={terrain.left - 12}
              y2={terrain.height - 62}
            />
            {#each terrain.currents as current, row (current)}
              <text x={terrain.currentX} y={terrain.tickY(row) - 8} text-anchor="end">
                {(current * 1e3).toFixed(1)} mA
              </text>
            {/each}
            {#each terrain.pillars as pillar (pillar.index)}
              <rect
                class="pillar"
                class:recommended={pillar.index === report.dOptimalIndex}
                class:eig={pillar.index === report.eigOptimalIndex}
                class:measured={pillar.duplicate}
                x={pillar.x - pillar.width / 2}
                y={pillar.y}
                width={pillar.width}
                height={Math.max(2, pillar.barHeight)}
                rx="4"
              />
              <circle class="tip" cx={pillar.x} cy={pillar.y} r="3" />
              {#if picks.includes(pillar.index)}
                <text class="pick-label" x={pillar.x} y={pillar.y - 10} text-anchor="middle">
                  {picks.indexOf(pillar.index) + 1}
                </text>
              {:else if pillar.index === report.dOptimalIndex}
                <g class="marker">
                  <circle
                    class="pulse"
                    cx={pillar.x}
                    cy={pillar.y - 14}
                    r="8"
                    fill="none"
                    stroke="currentColor"
                    stroke-width="2"
                  />
                  <circle cx={pillar.x} cy={pillar.y - 14} r="3" fill="currentColor" />
                </g>
              {:else if pillar.index === report.eigOptimalIndex}
                <g class="marker eig-marker">
                  <path
                    d={`M${pillar.x - 7},${pillar.y - 20} L${pillar.x + 7},${pillar.y - 8} M${pillar.x + 7},${pillar.y - 20} L${pillar.x - 7},${pillar.y - 8}`}
                    stroke="currentColor"
                    stroke-width="2"
                  />
                </g>
              {/if}
              <text class="value" x={pillar.x} y={terrain.height - 30} text-anchor="middle">
                {pillar.bits.toFixed(2)}
              </text>
            {/each}
            {#each terrain.temperatures as temperature, column (temperature)}
              <text x={terrain.tickX(column)} y={terrain.labelY} text-anchor="middle">
                {temperature.toFixed(0)} K
              </text>
            {/each}
            <text class="caption" x={terrain.left - 12} y={terrain.top - 14} text-anchor="start">
              height = EIG (bits), maximum {terrain.maximum.toFixed(2)}
            </text>
          </svg>
          <figcaption>
            One pillar per candidate, height proportional to the EIG the engine returned (no
            interpolation). The ring is the D-optimal pick; the cross is the EIG maximum. Numbered
            pillars are your picks. Dim pillars are the two points already in the start design,
            which add exactly zero bits.
          </figcaption>
        </figure>

        <div class="metrics">
          <p data-testid="design-recommended">
            <span class="label">D-optimal next</span>
            <strong>{pointLabel(recommended)}</strong>
          </p>
          <p>
            <span class="label">D-optimal ln det</span>
            <strong class="tabular">{report.dOptimalScore.toFixed(3)}</strong>
          </p>
          <p data-testid="design-eig">
            <span class="label">EIG maximum</span>
            <strong>{pointLabel(eigPick)}</strong>
          </p>
          <p>
            <span class="label">EIG settings</span>
            <strong class="tabular">
              {report.outer} × {report.inner} × {report.innerPrior}
            </strong>
          </p>
        </div>

        <p class="criterion" data-testid="design-criterion">
          {#if samePick}
            Both criteria choose the same point here, which is a coincidence of this belief rather
            than a rule.
          {:else}
            The two criteria need not agree, and here they do not: D-optimal maximises the joint
            determinant of the information matrix, while EIG maximises the variance this one
            observation removes along the most sensitive direction. The designer plays D-optimal,
            because that is the criterion the design benchmark reports. The current axis is almost
            flat at this belief — the three currents at one temperature differ only in the last bits
            of the sensitivity row — so the recommended point is the lowest current at the best
            temperature, not a rounding artefact.
          {/if}
        </p>

        <h3 class="subhead">Ranked candidates</h3>
        <table class="data-table" data-testid="design-table">
          <caption>
            S8 accessible equivalent: every candidate with its EIG in bits, Monte Carlo standard
            error, D-optimal score and status
          </caption>
          <thead>
            <tr>
              <th scope="col">Rank</th>
              <th scope="col">T (K)</th>
              <th scope="col">I (mA)</th>
              <th scope="col">EIG (bits)</th>
              <th scope="col">EIG 1σ (bits)</th>
              <th scope="col">D-optimal ln det</th>
              <th scope="col">Status</th>
            </tr>
          </thead>
          <tbody>
            {#each ranked as candidate, position (candidate.index)}
              <tr>
                <td>{position + 1}</td>
                <td>{candidate.temperatureK.toFixed(0)}</td>
                <td>{(candidate.currentA * 1e3).toFixed(1)}</td>
                <td>{candidate.bits.toFixed(3)}</td>
                <td>{candidate.standardErrorBits.toFixed(3)}</td>
                <td>
                  {candidate.duplicate ? 'not eligible' : candidate.dOptimalScore.toFixed(3)}
                </td>
                <td>
                  {#if candidate.duplicate}
                    already measured
                  {:else if candidate.index === report.dOptimalIndex}
                    D-optimal next
                  {:else if candidate.index === report.eigOptimalIndex}
                    EIG maximum
                  {:else}
                    —
                  {/if}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
        <p class="receipt">
          Measured with {report.candidates} candidates, seed 0x{report.seed.toString(16)}. The
          nested estimate reproduces the analytic value to 0.035 bits against a widest 1σ of 0.045
          bits; see the EIG benchmark. Two 300 K and 340 K candidates at 0.3 mA are in the start
          design, so they return exactly zero rather than double-counting a setpoint.
        </p>
      </section>

      <section class="game" aria-labelledby="game-title">
        <h2 id="game-title">You versus the designer</h2>
        <p class="caveat">
          Five rounds. You pick an unmeasured point; the designer separately takes the D-optimal
          point for its own current belief. Both posteriors are updated analytically, so the race
          plots the same posterior sd of <em>E</em><sub>g</sub> the design benchmark uses and never invents
          an observation.
        </p>
        <div class="picker" role="group" aria-label="Choose your next measurement">
          {#each candidates as candidate (candidate.index)}
            <button
              type="button"
              class="pick"
              class:chosen={picks.includes(candidate.index)}
              disabled={!canPick || candidate.duplicate || picks.includes(candidate.index)}
              onclick={() => choose(candidate)}
              data-testid={`design-pick-${candidate.index}`}
            >
              {pointLabel(candidate)}
              {#if picks.includes(candidate.index)}
                <span class="order">#{picks.indexOf(candidate.index) + 1}</span>
              {/if}
            </button>
          {/each}
        </div>
        <div class="game-actions">
          <button type="button" class="secondary" onclick={replay} disabled={picks.length === 0}>
            Replay
          </button>
          <button type="button" class="secondary" onclick={share} data-testid="design-share">
            Copy link
          </button>
          {#if game}
            <span class="rounds" data-testid="design-progress">
              {game.roundIndex.length} / {game.maxRounds} rounds · matched {game.matchedRounds}
            </span>
          {/if}
          <span class="rounds" role="status" data-testid="design-share-note">{shareNote}</span>
        </div>
        <p class="verdict" aria-live="polite" data-testid="design-verdict">
          {verdict || 'Pick a point to start the race.'}
        </p>

        {#if race && game}
          <div class="legend" aria-hidden="true">
            <span><i class="swatch you"></i>you</span>
            <span><i class="swatch designer"></i>designer (D-optimal)</span>
            <span><i class="swatch start"></i>start belief</span>
          </div>
          <svg
            class="race-plot"
            viewBox={`0 0 880 280`}
            aria-hidden="true"
            data-testid="design-race"
          >
            <line class="axis" x1={race.left} y1={race.top} x2={race.left} y2={race.baseline} />
            <line
              class="axis"
              x1={race.left}
              y1={race.baseline}
              x2={race.right}
              y2={race.baseline}
            />
            <line
              class="reference"
              x1={race.left}
              y1={race.top + (race.baseline - race.top) * 0.02}
              x2={race.right}
              y2={race.top + (race.baseline - race.top) * 0.02}
            />
            <text x={race.left - 10} y={race.top + 6} text-anchor="end">
              {meV(game.initialSdEgEv)} meV
            </text>
            <text x={race.left - 10} y={race.baseline + 4} text-anchor="end">
              {meV(Math.min(game.readerFinalSdEgEv, game.designerFinalSdEgEv))} meV
            </text>
            <path class="you" d={race.reader} />
            <path class="designer" d={race.designer} />
            {#each race.points.reader as point (point.round)}
              <circle class="you-dot" cx={point.cx} cy={point.cy} r="3.5" />
            {/each}
            {#each race.points.designer as point (point.round)}
              <circle class="designer-dot" cx={point.cx} cy={point.cy} r="3.5" />
            {/each}
            {#each Array.from({ length: race.rounds }, (_, index) => index) as round (round)}
              <text x={race.points.reader[round].cx} y={race.labelY} text-anchor="middle">
                {round === 0 ? 'start' : round}
              </text>
            {/each}
          </svg>
          <table class="data-table" data-testid="design-race-table">
            <caption>
              S8 game equivalent: posterior sd of E_g after each pick, in meV, with both picks
            </caption>
            <thead>
              <tr>
                <th scope="col">Round</th>
                <th scope="col">Your pick</th>
                <th scope="col">Designer pick</th>
                <th scope="col">Your sd (meV)</th>
                <th scope="col">Designer sd (meV)</th>
                <th scope="col">Matched</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>start</td>
                <td>—</td>
                <td>—</td>
                <td>{meV(game.initialSdEgEv)}</td>
                <td>{meV(game.initialSdEgEv)}</td>
                <td>—</td>
              </tr>
              {#each gameRows as row (row.round)}
                <tr>
                  <td>{row.round}</td>
                  <td>{pointLabel(row.reader)}</td>
                  <td>{pointLabel(row.designer)}</td>
                  <td>{meV(row.readerSd)}</td>
                  <td>{meV(row.designerSd)}</td>
                  <td>{row.matched ? 'yes' : 'no'}</td>
                </tr>
              {/each}
            </tbody>
          </table>
          <p class="receipt">
            Final sd: you {meV(game.readerFinalSdEgEv)} meV, designer
            {meV(game.designerFinalSdEgEv)} meV, from {meV(game.initialSdEgEv)} meV. A point already in
            your design is refused by the engine, not silently double-counted.
          </p>
        {/if}
      </section>

      <section class="method" aria-labelledby="method-title">
        <h2 id="method-title">What is and is not claimed</h2>
        <p>
          The grid, the belief and both criteria are computed in Rust from the M0 Jacobian; the page
          only draws the returned numbers. The EIG is nested Monte Carlo with common random numbers
          across candidates, and its 1σ comes from the outer draws. This is a synthetic model, not
          the lost lab data, and it does not reproduce Table 1.
        </p>
        <p>
          The D-optimal criterion is the one the design benchmark reports as beating an even sweep
          on 120 simulated M0 cases. Scores that agree to 1e-9 relative count as tied and break on
          the lowest temperature, then the lowest current, so near-flat candidates resolve by that
          rule instead of by the platform's <code>ln</code>. The game's width is the Cramér–Rao sd
          of <em>E</em><sub>g</sub>
          after each pick. Because the posterior covariance of a linear-Gaussian model does not depend
          on the realised observation, the race needs no simulated measurement and cannot favour either
          player through noise. The picks travel in the URL hash — <code>#picks=0.5.7</code> — so a run
          is a link, and reopening it replays exactly those picks in the worker.
        </p>
      </section>

      <StatusBar backend="wasm" core="design" phase="Phase 5" {commit} />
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
    max-width: 20ch;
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
  .caveat,
  .error,
  .receipt,
  .criterion {
    font-size: 0.8rem;
    color: var(--ink-dim);
    max-width: 78ch;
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
  .terrain {
    width: 100%;
    height: auto;
    color: var(--accent);
    background: var(--surface);
    border: var(--hairline);
    border-radius: var(--radius);
  }
  .terrain .axis {
    stroke: var(--ink-dim);
    stroke-width: 1;
    opacity: 0.4;
  }
  .terrain .pillar {
    fill: url(#pillar);
  }
  .terrain .pillar.measured {
    opacity: 0.25;
  }
  .terrain text {
    fill: var(--ink-dim);
    font-family: var(--font-mono);
    font-size: 12px;
  }
  .terrain .tip {
    fill: var(--accent);
  }
  .terrain .marker {
    color: var(--accent);
  }
  .terrain .eig-marker {
    color: oklch(0.82 0.15 40);
  }
  .terrain .pick-label {
    fill: var(--ink);
    font-size: 13px;
  }
  .terrain .value {
    font-size: 11px;
  }
  .terrain .caption {
    font-size: 11px;
  }
  @media (prefers-reduced-motion: no-preference) {
    .terrain .pulse {
      animation: pulse 2.4s ease-in-out infinite;
    }
    @keyframes pulse {
      0%,
      100% {
        opacity: 0.35;
        r: 6;
      }
      50% {
        opacity: 1;
        r: 11;
      }
    }
  }
  figcaption {
    font-size: 0.78rem;
    color: var(--ink-dim);
    padding-top: 0.4rem;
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
  .game {
    margin-top: 3.5rem;
    border-top: var(--hairline);
    padding-top: 2rem;
  }
  .picker {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.5rem;
    margin: 1rem 0;
  }
  .pick {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    border-radius: 8px;
    border-color: var(--hairline);
    background: transparent;
    text-align: left;
  }
  .pick.chosen {
    border-color: var(--accent);
    background: color-mix(in oklch, var(--accent), transparent 82%);
  }
  .pick:disabled {
    cursor: not-allowed;
  }
  .order {
    color: var(--accent);
  }
  .game-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    align-items: center;
  }
  .secondary {
    border-color: var(--hairline);
    background: transparent;
    color: var(--ink-dim);
  }
  .rounds {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--ink-dim);
  }
  .verdict {
    min-height: 1.5rem;
    font-size: 0.9rem;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    margin: 0.8rem 0 0.4rem;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--ink-dim);
  }
  .swatch {
    display: inline-block;
    width: 1.4rem;
    height: 2px;
    margin-right: 0.4rem;
    vertical-align: middle;
  }
  .swatch.you {
    background: oklch(0.72 0.12 250);
  }
  .swatch.designer {
    background: var(--accent);
  }
  .swatch.start {
    background: var(--ink-dim);
  }
  .race-plot {
    width: 100%;
    height: auto;
    background: var(--surface);
    border: var(--hairline);
    border-radius: var(--radius);
  }
  .race-plot .axis {
    stroke: var(--ink-dim);
    stroke-width: 1;
    opacity: 0.35;
  }
  .race-plot .reference {
    stroke: var(--ink-dim);
    stroke-width: 1;
    stroke-dasharray: 4 6;
    opacity: 0.4;
  }
  .race-plot text {
    fill: var(--ink-dim);
    font-family: var(--font-mono);
    font-size: 11px;
  }
  .race-plot .you,
  .race-plot .designer {
    fill: none;
    stroke-width: 2;
  }
  .race-plot .you {
    stroke: oklch(0.72 0.12 250);
  }
  .race-plot .designer {
    stroke: var(--accent);
  }
  .race-plot .you-dot {
    fill: oklch(0.72 0.12 250);
  }
  .race-plot .designer-dot {
    fill: var(--accent);
  }
  .method {
    border-top: var(--hairline);
    padding-top: 2rem;
    margin-top: 3rem;
  }
  .method p {
    max-width: 72ch;
    color: var(--ink-dim);
  }
  @media (max-width: 860px) {
    .metrics,
    .picker {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
</style>
