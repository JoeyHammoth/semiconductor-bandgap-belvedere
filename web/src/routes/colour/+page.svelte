<script lang="ts">
  import { onMount } from 'svelte';
  import { EnginePool } from '../../lib/engine/pool';
  import type { ColourReportResult, EpmResult } from '../../lib/engine/protocol';
  import { wasmBase } from '../../lib/infer/case';
  import StatusBar from '../../lib/ui/StatusBar.svelte';
  import CrystalLattice from '../../lib/scenes/CrystalLattice.svelte';

  type MaterialName = 'Si' | 'Ge';
  type EpmPath = 'detecting' | 'wasm full' | 'wasm reduced' | 'precomputed' | 'error';
  type RendererName = 'detecting' | 'webgpu' | 'webgl2' | 'svg';

  interface ColourRow {
    temperature_k: number;
    gap_ev: number;
    wavelength_nm: number;
    visible: boolean;
    x: number;
    y: number;
    r: number;
    g: number;
    b: number;
  }

  interface RawMaterial {
    material: string;
    lattice_constant_angstrom: number;
    path_distance: number[];
    path_label_indices: number[];
    path_label_names: string[];
    bands_ev: number[];
    point_count: number;
    band_count: number;
    plane_wave_count: number;
    indirect_gap_ev: number;
    direct_gap_gamma_ev: number;
    gamma_l_gap_ev: number;
    gamma_x_gap_ev: number;
    cbm_label: string;
    cbm_k_fractional: number[];
    cbm_t: number;
    l_minus_delta_ev: number;
    wavelength_nm: number;
    infrared: boolean;
    dos_energies_ev: number[];
    dos_density_per_ev: number[];
    dos_integral: number;
    dos_mean_energy_ev: number;
    dos_grid: number;
    dos_k_points: number;
    dos_plane_wave_count: number;
    dos_broadening_ev: number;
    colour_table: ColourRow[];
  }

  interface PrecomputedDocument {
    schema_version: number;
    note: string;
    generated_by: string;
    materials: Record<MaterialName, RawMaterial>;
    visible_reference: {
      note: string;
      eg0_ev: number;
      alpha_ev_per_k: number;
      beta_k: number;
      temperature_table: ColourRow[];
    };
    locus_xy: number[];
  }

  interface ColourInfo {
    gapEv: number;
    wavelengthNm: number;
    visible: boolean;
    x: number;
    y: number;
    r: number;
    g: number;
    b: number;
  }

  interface GapModelDoc {
    synthetic: boolean;
    note: string;
    verdict: string;
    models: {
      id: string;
      family: string;
      elpd_loo: number;
      elpd_loo_se: number;
      p_loo: number;
      pareto_k_max: number;
      loo_reliable: boolean;
      mean: Record<string, number>;
      sd: Record<string, number>;
    }[];
    comparison: {
      elpd_difference: number;
      elpd_difference_se: number;
      z_score: number;
      indistinguishable: boolean;
      direction: string;
      loo_reliable: boolean;
      ln_evidence_note: string;
    };
    curves: {
      window_k: number[];
      max_gap_difference_ev: number;
      max_voltage_difference_v: number;
      reference_300k_ev: { M2: number; M2b: number };
      reference_0k_ev: { M2: number; M2b: number };
    };
    n_i_link: { label: string; note: string };
  }

  const GAP_PARAMS: Record<MaterialName, { eg0: number; alpha: number; beta: number }> = {
    Si: { eg0: 1.1557, alpha: 7.021e-4, beta: 1108 },
    Ge: { eg0: 0.7412, alpha: 4.56e-4, beta: 210 },
  };
  const VISIBLE_REFERENCE = { eg0: 2.04, alpha: 7.021e-4, beta: 1108 };

  let pool: EnginePool | null = null;
  let precomputedDoc: PrecomputedDocument | null = null;
  let precomputedPromise: Promise<PrecomputedDocument> | null = null;
  let gapModelsFailed = $state(false);
  let loadToken = 0;

  let material = $state<MaterialName>('Si');
  let temperature = $state(300);
  let epm = $state<EpmResult | null>(null);
  let epmPath = $state<EpmPath>('detecting');
  let renderer = $state<RendererName>('detecting');
  let info = $state<ColourInfo | null>(null);
  let referenceInfo = $state<ColourInfo | null>(null);
  let locus = $state<number[]>([]);
  let gapModels = $state<GapModelDoc | null>(null);
  let error = $state<string | null>(null);
  let daylight = $state(false);
  let reducedMotion = $state(false);

  const commit = typeof __COMMIT_HASH__ === 'string' ? __COMMIT_HASH__ : 'dev';

  function applyTheme() {
    document.documentElement.dataset.theme = daylight ? 'daylight' : 'darkroom';
  }

  function toggleTheme() {
    daylight = !daylight;
    applyTheme();
    localStorage.setItem('bgo-theme', daylight ? 'daylight' : 'darkroom');
  }

  function fromPrecomputed(raw: RawMaterial): EpmResult {
    const mapped: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(raw)) {
      mapped[key.replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase())] = value;
    }
    return mapped as unknown as EpmResult;
  }

  function getPrecomputed(): Promise<PrecomputedDocument> {
    if (precomputedPromise) return precomputedPromise;
    precomputedPromise = (async () => {
      const response = await fetch(new URL('../data/epm-bands.json', window.location.href));
      if (!response.ok) throw new Error(`precomputed EPM fetch failed: ${response.status}`);
      const value = (await response.json()) as PrecomputedDocument;
      if (
        value.schema_version !== 1 ||
        !value.materials ||
        !['Si', 'Ge'].every((name) => value.materials[name as MaterialName])
      ) {
        throw new Error('precomputed EPM artifact failed its contract');
      }
      precomputedDoc = value;
      return value;
    })();
    return precomputedPromise;
  }

  async function updateColour() {
    if (!epm) return;
    const params = GAP_PARAMS[material];
    if (epmPath.startsWith('wasm') && pool) {
      const gapResult = await pool.varshni(params.eg0, params.alpha, params.beta, temperature);
      if (gapResult.ok && typeof gapResult.value === 'number') {
        const colour = await pool.colourReport(gapResult.value, temperature);
        if (colour.ok) {
          const value = colour.value as ColourReportResult;
          info = {
            gapEv: gapResult.value,
            wavelengthNm: value.wavelengthNm,
            visible: value.visible,
            x: value.x,
            y: value.y,
            r: value.r,
            g: value.g,
            b: value.b,
          };
          locus = Array.from(value.locusXy);
        }
        const refGap = await pool.varshni(
          VISIBLE_REFERENCE.eg0,
          VISIBLE_REFERENCE.alpha,
          VISIBLE_REFERENCE.beta,
          temperature,
        );
        if (refGap.ok && typeof refGap.value === 'number') {
          const refColour = await pool.colourReport(refGap.value, temperature);
          if (refColour.ok) {
            const value = refColour.value as ColourReportResult;
            referenceInfo = {
              gapEv: refGap.value,
              wavelengthNm: value.wavelengthNm,
              visible: value.visible,
              x: value.x,
              y: value.y,
              r: value.r,
              g: value.g,
              b: value.b,
            };
            if (locus.length === 0) locus = Array.from(value.locusXy);
          }
        }
        return;
      }
    }
    const doc = precomputedDoc ?? (await getPrecomputed().catch(() => null));
    if (!doc) return;
    const raw = doc.materials[material];
    const row =
      raw.colour_table.find((entry) => entry.temperature_k === temperature) ?? raw.colour_table[0];
    info = {
      gapEv: row.gap_ev,
      wavelengthNm: row.wavelength_nm,
      visible: row.visible,
      x: row.x,
      y: row.y,
      r: row.r,
      g: row.g,
      b: row.b,
    };
    const refRow =
      doc.visible_reference.temperature_table.find(
        (entry) => entry.temperature_k === temperature,
      ) ?? doc.visible_reference.temperature_table[0];
    referenceInfo = {
      gapEv: refRow.gap_ev,
      wavelengthNm: refRow.wavelength_nm,
      visible: refRow.visible,
      x: refRow.x,
      y: refRow.y,
      r: refRow.r,
      g: refRow.g,
      b: refRow.b,
    };
    locus = doc.locus_xy;
  }

  function prefersReduced(): boolean {
    return (
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
  }

  function constrainedDevice(): boolean {
    const cores = navigator.hardwareConcurrency || 4;
    const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8;
    return cores <= 2 || memory <= 2;
  }

  async function selectMaterial(next: MaterialName) {
    material = next;
    const token = ++loadToken;
    epm = null;
    info = null;
    referenceInfo = null;
    locus = [];
    epmPath = 'detecting';
    error = null;

    if (pool) {
      const reduced = prefersReduced() || constrainedDevice();
      const attempts = reduced
        ? [{ pointsPerSegment: 4, dosGrid: 4, refine: 24, label: 'wasm reduced' as const }]
        : [
            { pointsPerSegment: 8, dosGrid: 5, refine: 64, label: 'wasm full' as const },
            { pointsPerSegment: 4, dosGrid: 4, refine: 24, label: 'wasm reduced' as const },
          ];
      for (const attempt of attempts) {
        const result = await pool.epm({
          material: next,
          pointsPerSegment: attempt.pointsPerSegment,
          dosGrid: attempt.dosGrid,
          refine: attempt.refine,
        });
        if (token !== loadToken) return;
        if (
          result.ok &&
          typeof result.value === 'object' &&
          result.value !== null &&
          'bandsEv' in result.value
        ) {
          epm = result.value as EpmResult;
          epmPath = attempt.label;
          await updateColour();
          return;
        }
      }
    }

    try {
      const doc = await getPrecomputed();
      if (token !== loadToken) return;
      epm = fromPrecomputed(doc.materials[next]);
      epmPath = 'precomputed';
      await updateColour();
    } catch (cause) {
      if (token !== loadToken) return;
      epmPath = 'error';
      error = cause instanceof Error ? cause.message : String(cause);
    }
  }

  async function setTemperature(value: number) {
    temperature = value;
    await updateColour();
  }

  const infrared = $derived(
    info ? !info.visible || info.wavelengthNm > 780 : (epm?.infrared ?? false),
  );

  const lampColour = $derived.by(() => {
    const source = info ?? {
      r: 0.93,
      g: 0.24,
      b: 0.46,
    };
    return `rgb(${Math.round(source.r * 255)}, ${Math.round(source.g * 255)}, ${Math.round(
      source.b * 255,
    )})`;
  });

  function rgbLabel(source: { r: number; g: number; b: number }): string {
    return `${Math.round(source.r * 255)}, ${Math.round(source.g * 255)}, ${Math.round(
      source.b * 255,
    )}`;
  }

  const bandChart = $derived.by(() => {
    if (!epm) return null;
    const data = epm;
    const points = data.pointCount;
    const bands = data.bandCount;
    const width = 600;
    const height = 330;
    const left = 54;
    const right = 16;
    const top = 18;
    const bottom = 42;
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;
    const low = -13;
    const high = 8;
    const maxDistance = data.pathDistance[points - 1] || 1;
    const x = (index: number) => left + (plotWidth * data.pathDistance[index]) / maxDistance;
    const y = (energy: number) => top + plotHeight * (1 - (energy - low) / (high - low));
    const paths = Array.from({ length: bands }, (_, band) => {
      let path = '';
      for (let index = 0; index < points; index += 1) {
        const energy = data.bandsEv[index * bands + band];
        path += `${index === 0 ? 'M' : 'L'}${x(index).toFixed(1)} ${y(energy).toFixed(1)} `;
      }
      return { band, path, valence: band < 4 };
    });
    const labelIndex = Array.from(data.pathLabelIndices);
    const cbmX = (() => {
      const gammaX = labelIndex[1] ?? points - 1;
      if (data.cbmLabel === 'Δ') {
        const start = x(labelIndex[0] ?? 0);
        const end = x(gammaX);
        return start + (end - start) * data.cbmT;
      }
      if (data.cbmLabel === 'L') return x(labelIndex[3] ?? points - 1);
      if (data.cbmLabel === 'X') return x(labelIndex[1] ?? points - 1);
      if (data.cbmLabel === 'Γ') return x(labelIndex[0] ?? 0);
      return x(gammaX);
    })();
    const labels = labelIndex.map((pointIndex, index) => ({
      x: x(pointIndex),
      name: data.pathLabelNames[index] ?? '',
    }));
    return {
      width,
      height,
      left,
      top,
      plotWidth,
      plotHeight,
      low,
      high,
      paths,
      labels,
      vbmX: x(0),
      vbmY: y(0),
      cbmX,
      cbmY: y(data.indirectGapEv),
      zeroY: y(0),
      gapLabelY: Math.max(top + 14, y(data.indirectGapEv) - 8),
      energies: [low, -6, 0, 6],
    };
  });

  const dosChart = $derived.by(() => {
    if (!epm) return null;
    const data = epm;
    const energies = data.dosEnergiesEv;
    const density = data.dosDensityPerEv;
    const width = 420;
    const height = 300;
    const left = 50;
    const right = 16;
    const top = 16;
    const bottom = 38;
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;
    let low = Infinity;
    let high = -Infinity;
    let maxDensity = 0;
    for (const energy of energies) {
      low = Math.min(low, energy);
      high = Math.max(high, energy);
    }
    for (const value of density) maxDensity = Math.max(maxDensity, value);
    if (!Number.isFinite(low) || !Number.isFinite(high) || high <= low) return null;
    maxDensity = maxDensity > 0 ? maxDensity : 1;
    const x = (energy: number) => left + (plotWidth * (energy - low)) / (high - low);
    const y = (value: number) => top + plotHeight * (1 - value / maxDensity);
    let path = '';
    for (let index = 0; index < energies.length; index += 1) {
      path += `${index === 0 ? 'M' : 'L'}${x(energies[index]).toFixed(1)} ${y(
        density[index],
      ).toFixed(1)} `;
    }
    return {
      width,
      height,
      left,
      top,
      plotWidth,
      plotHeight,
      low,
      high,
      maxDensity,
      path,
      zeroX: x(0),
      gapX: x(data.indirectGapEv),
      baseline: top + plotHeight,
    };
  });

  const cieChart = $derived.by(() => {
    if (locus.length < 4) return null;
    const width = 360;
    const height = 310;
    const left = 28;
    const right = 14;
    const top = 14;
    const bottom = 30;
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;
    const px = (x: number) => left + (plotWidth * x) / 0.8;
    const py = (y: number) => top + plotHeight * (1 - y / 0.9);
    let path = '';
    for (let index = 0; index + 1 < locus.length; index += 2) {
      path += `${index === 0 ? 'M' : 'L'}${px(locus[index]).toFixed(1)} ${py(
        locus[index + 1],
      ).toFixed(1)} `;
    }
    const materialPoint =
      info && info.visible && Number.isFinite(info.x) && Number.isFinite(info.y)
        ? { x: px(info.x), y: py(info.y) }
        : null;
    const referencePoint =
      referenceInfo && referenceInfo.visible
        ? { x: px(referenceInfo.x), y: py(referenceInfo.y) }
        : null;
    const redEndIndex = locus.length - 2;
    return {
      width,
      height,
      left,
      top,
      plotWidth,
      plotHeight,
      path,
      materialPoint,
      referencePoint,
      redEnd: { x: px(locus[redEndIndex]), y: py(locus[redEndIndex + 1]) },
    };
  });

  const summaryText = $derived.by(() => {
    if (!epm) return 'The EPM calculation has not returned yet.';
    const data = epm;
    if (!info) {
      return `${data.material}: indirect EPM gap ${data.indirectGapEv.toFixed(
        3,
      )} eV, conduction minimum at ${data.cbmLabel} (k = ${Array.from(data.cbmKFractional)
        .map((value) => value.toFixed(2))
        .join(', ')}), wavelength ${data.wavelengthNm.toFixed(1)} nm.`;
    }
    const visibleText = info.visible
      ? `visible chromaticity x ${info.x.toFixed(3)}, y ${info.y.toFixed(3)}`
      : 'infrared and invisible, shown in false colour only';
    return `${data.material} EPM on ${data.planeWaveCount} plane waves: indirect gap ${data.indirectGapEv.toFixed(
      3,
    )} eV with the conduction minimum at ${data.cbmLabel}. At ${temperature} K the fitted Varshni gap is ${info.gapEv.toFixed(
      3,
    )} eV, emission wavelength ${info.wavelengthNm.toFixed(1)} nm, ${visibleText}. DOS from ${data.dosKPoints} k-points on a ${data.dosGrid}³ mesh (${data.dosPlaneWaveCount} plane waves): integral ${data.dosIntegral.toFixed(
      3,
    )}.`;
  });

  const stageBackend = $derived(
    epmPath === 'precomputed' ? 'precomputed' : epmPath === 'error' ? 'unavailable' : 'wasm',
  );
  const stageCore = $derived(`epm ${epmPath} · ${renderer}`);

  onMount(() => {
    daylight = localStorage.getItem('bgo-theme') === 'daylight';
    applyTheme();
    reducedMotion = prefersReduced();

    void (async () => {
      try {
        const response = await fetch(new URL('../data/gap-models.json', window.location.href));
        if (!response.ok) throw new Error(`gap model comparison fetch failed: ${response.status}`);
        const value = (await response.json()) as GapModelDoc;
        if (value.synthetic !== true) throw new Error('gap model comparison is not synthetic');
        gapModels = value;
      } catch {
        gapModelsFailed = true;
      }
    })();

    pool = new EnginePool(1, wasmBase());
    void selectMaterial(material);

    return () => {
      pool?.dispose();
      pool = null;
    };
  });
</script>

<svelte:head>
  <title>Crystal to Colour — Band-Gap Observatory</title>
  <meta
    name="description"
    content="S7 Crystal to Colour: empirical pseudopotential bands and DOS for Si and Ge, an infrared LED badge, the CIE chromaticity locus and the Varshni versus Bose–Einstein comparison."
  />
</svelte:head>

<div class="shell">
  <header class="top">
    <a class="mark" href="../" aria-label="Band-Gap Observatory home">
      <span class="aperture" aria-hidden="true"></span>
      <span>Band-Gap Observatory</span>
    </a>
    <nav aria-label="Sections">
      <a href="../">Observatory</a>
      <a href="../infer/">Infer</a>
      <a href="../evidence/">Evidence</a>
      <a href="../thermal/">Thermal</a>
      <a href="../colour/" aria-current="page">Colour</a>
      <button class="theme" type="button" onclick={toggleTheme} aria-pressed={daylight}>
        {daylight ? 'Darkroom' : 'Daylight'}
      </button>
    </nav>
  </header>

  <main>
    <section class="hero" aria-labelledby="colour-title">
      <p class="eyebrow">S7 · Crystal to Colour · Phase 6</p>
      <h1 id="colour-title">From the crystal<br />to its colour.</h1>
      <p class="lede">
        An empirical pseudopotential calculation for Si and Ge produces the band ribbons and DOS.
        Both gaps are infrared, so the lamp is drawn in false colour with an explicit badge. This is
        not a visible silicon LED.
      </p>
      <div class="chips" aria-label="Provenance labels">
        <span class="chip">EPM · 113 plane waves</span>
        <span class="chip">Fixed-lattice model gap</span>
        <span class="chip">Infrared, invisible</span>
        <span class="chip" data-testid="epm-path">path {epmPath}</span>
        <span class="chip" data-testid="renderer-chip">renderer {renderer}</span>
      </div>
    </section>

    <section class="panel controls" aria-labelledby="controls-title">
      <h2 id="controls-title">Material and temperature</h2>
      <div class="control-row">
        <div class="toggle" role="group" aria-label="Material">
          <button
            type="button"
            class:active={material === 'Si'}
            aria-pressed={material === 'Si'}
            onclick={() => void selectMaterial('Si')}
            data-testid="material-si"
          >
            Silicon (Si)
          </button>
          <button
            type="button"
            class:active={material === 'Ge'}
            aria-pressed={material === 'Ge'}
            onclick={() => void selectMaterial('Ge')}
            data-testid="material-ge"
          >
            Germanium (Ge)
          </button>
        </div>
        <label class="slider-label" for="colour-temperature">
          Fitted gap temperature
          <strong class="tabular">{temperature} K</strong>
        </label>
        <input
          id="colour-temperature"
          type="range"
          min="220"
          max="400"
          step="10"
          value={temperature}
          oninput={(event) =>
            void setTemperature(Number((event.currentTarget as HTMLInputElement).value))}
          data-testid="temperature-slider"
        />
      </div>
      <p class="caveat">
        The EPM bands are at a fixed lattice (the model gap, not a room-temperature measurement).
        The temperature slider uses the literature Si and Ge Varshni parameters for the illustrative
        gap and emission colour; it does not recompute the bands. {#if epmPath === 'precomputed'}This
          run uses the <strong>precomputed</strong> EPM table because the WASM core could not load; the
          temperature sweep reads the recorded table at the same 10 K steps.{/if}
        {#if epmPath === 'wasm reduced'}This device or the reduced path uses fewer k-points: {epm?.pointCount}{' '}
          path points and a {epm?.dosGrid}³ DOS mesh.{/if}
      </p>
      {#if error}
        <p class="error" role="alert">{error}</p>
      {/if}
      {#if epmPath === 'detecting'}
        <p class="loading" role="status">Running the EPM calculation in a worker…</p>
      {/if}
    </section>

    {#if epm}
      <section class="grid" aria-label="Band structure and lattice">
        <article class="panel chart-panel">
          <h2>Band ribbons along Γ–X–W–L–Γ–K</h2>
          {#if bandChart}
            <figure>
              <svg
                viewBox="0 0 {bandChart.width} {bandChart.height}"
                role="img"
                aria-label="Band energies of {epm.material} along Γ–X–W–L–Γ–K relative to the valence-band maximum, with the indirect gap marked."
                data-testid="band-ribbons"
              >
                <defs>
                  <clipPath id="band-clip">
                    <rect
                      x={bandChart.left}
                      y={bandChart.top}
                      width={bandChart.plotWidth}
                      height={bandChart.plotHeight}
                    />
                  </clipPath>
                </defs>
                {#each bandChart.energies as energy}
                  <line
                    class="gridline"
                    x1={bandChart.left}
                    y1={bandChart.top +
                      bandChart.plotHeight *
                        (1 - (energy - bandChart.low) / (bandChart.high - bandChart.low))}
                    x2={bandChart.left + bandChart.plotWidth}
                    y2={bandChart.top +
                      bandChart.plotHeight *
                        (1 - (energy - bandChart.low) / (bandChart.high - bandChart.low))}
                  />
                  <text
                    class="tick"
                    x={bandChart.left - 8}
                    y={bandChart.top +
                      bandChart.plotHeight *
                        (1 - (energy - bandChart.low) / (bandChart.high - bandChart.low)) +
                      4}
                    text-anchor="end"
                  >
                    {energy}
                  </text>
                {/each}
                <g clip-path="url(#band-clip)">
                  {#each bandChart.paths as path}
                    <path
                      class:valence={path.valence}
                      class:conduction={!path.valence}
                      d={path.path}
                      fill="none"
                      stroke-width={path.valence ? 1.8 : 1.4}
                    />
                  {/each}
                  <line
                    class="gap-line"
                    x1={bandChart.vbmX}
                    y1={bandChart.vbmY}
                    x2={bandChart.cbmX}
                    y2={bandChart.cbmY}
                  />
                  <circle class="vbm" cx={bandChart.vbmX} cy={bandChart.vbmY} r="4" />
                  <circle class="cbm" cx={bandChart.cbmX} cy={bandChart.cbmY} r="4" />
                </g>
                <text class="gap-label" x={bandChart.cbmX + 8} y={bandChart.gapLabelY}>
                  indirect gap {epm.indirectGapEv.toFixed(3)} eV ({epm.cbmLabel})
                </text>
                {#each bandChart.labels as label}
                  <line
                    class="axis"
                    x1={label.x}
                    y1={bandChart.top + bandChart.plotHeight}
                    x2={label.x}
                    y2={bandChart.top + bandChart.plotHeight + 4}
                  />
                  <text class="tick" x={label.x} y={bandChart.height - 12} text-anchor="middle">
                    {label.name}
                  </text>
                {/each}
              </svg>
              <figcaption>
                Energy relative to the valence-band maximum, in eV. Valence bands are warm,
                conduction bands cool. The dashed line joins the Γ valence maximum to the conduction
                minimum ({epm.cbmLabel} valley). The full point table is below.
              </figcaption>
            </figure>
          {/if}
        </article>

        <article class="panel chart-panel">
          <h2>Diamond lattice</h2>
          <CrystalLattice {material} bind:renderer />
          <p class="caveat">
            {material} diamond structure, lattice constant
            {epm.latticeConstantAngstrom.toFixed(2)} Å. Active renderer:
            <strong data-testid="lattice-path">{renderer}</strong>. The chain is WebGPU → WebGL2 →
            SVG; the lowest path still shows the lattice and all numbers remain in the tables.
          </p>
        </article>
      </section>

      <section class="grid" aria-label="Density of states and colour">
        <article class="panel chart-panel">
          <h2>Density of states</h2>
          {#if dosChart}
            <figure>
              <svg
                viewBox="0 0 {dosChart.width} {dosChart.height}"
                role="img"
                aria-label="Normalised density of states of {epm.material} against energy relative to the valence-band maximum."
                data-testid="dos-plot"
              >
                <rect
                  class="gap-band"
                  x={dosChart.zeroX}
                  y={dosChart.top}
                  width={Math.max(1, dosChart.gapX - dosChart.zeroX)}
                  height={dosChart.plotHeight}
                />
                <line
                  class="axis"
                  x1={dosChart.left}
                  y1={dosChart.baseline}
                  x2={dosChart.left + dosChart.plotWidth}
                  y2={dosChart.baseline}
                />
                <line
                  class="axis"
                  x1={dosChart.left}
                  y1={dosChart.top}
                  x2={dosChart.left}
                  y2={dosChart.baseline}
                />
                <path class="dos-line" d={dosChart.path} fill="none" stroke-width="2" />
                <text class="tick" x={dosChart.left} y={dosChart.height - 12}>
                  {dosChart.low.toFixed(1)} eV
                </text>
                <text
                  class="tick"
                  x={dosChart.left + dosChart.plotWidth}
                  y={dosChart.height - 12}
                  text-anchor="end"
                >
                  {dosChart.high.toFixed(1)} eV
                </text>
                <text class="tick" x={dosChart.left - 8} y={dosChart.top + 4} text-anchor="end">
                  {dosChart.maxDensity.toFixed(2)}
                </text>
                <text class="tick" x={dosChart.left - 8} y={dosChart.baseline} text-anchor="end">
                  0
                </text>
              </svg>
              <figcaption>
                Normalised Gaussian-broadened DOS from {epm.dosKPoints} k-points on a {epm.dosGrid}³
                mesh ({epm.dosPlaneWaveCount} plane waves, {epm.dosBroadeningEv.toFixed(2)} eV broadening).
                Shaded region: 0 to the indirect gap. Integral
                {epm.dosIntegral.toFixed(3)}; mean energy {epm.dosMeanEnergyEv.toFixed(3)} eV.
              </figcaption>
            </figure>
          {/if}
        </article>

        <article class="panel colour-panel" aria-labelledby="colour-heading">
          <h2 id="colour-heading">LED lamp, badge and CIE 1931 diagram</h2>
          <div class="lamp-row">
            <div
              class="lamp"
              class:pulse={!reducedMotion}
              data-testid="led-lamp"
              data-visible={info?.visible ?? false}
              aria-hidden="true"
            >
              <svg viewBox="0 0 120 120">
                <path
                  class="lamp-glow"
                  d="M60 10 A38 38 0 0 0 22 48 C22 70 36 82 40 102 L80 102 C84 82 98 70 98 48 A38 38 0 0 0 60 10 Z"
                  style:fill={lampColour}
                />
                <rect class="lamp-base" x="40" y="102" width="40" height="10" rx="3" />
              </svg>
            </div>
            <div>
              {#if infrared}
                <p class="badge" data-testid="infrared-badge">
                  Infrared, invisible — shown in false colour
                </p>
              {:else}
                <p class="badge visible" data-testid="visible-badge">Visible emission</p>
              {/if}
              <p class="caveat">
                {#if info}
                  Fitted gap {info.gapEv.toFixed(3)} eV · λ {info.wavelengthNm.toFixed(1)} nm ·{' '}
                  {info.visible
                    ? `x ${info.x.toFixed(3)}, y ${info.y.toFixed(3)}`
                    : 'outside the visible spectral locus'} · sRGB ({rgbLabel(info)}).
                {/if}
                The EPM gap itself is {epm.indirectGapEv.toFixed(3)} eV (λ
                {epm.wavelengthNm.toFixed(1)} nm), also in the infrared.
              </p>
            </div>
          </div>

          {#if cieChart}
            <figure>
              <svg
                viewBox="0 0 {cieChart.width} {cieChart.height}"
                role="img"
                aria-label="CIE 1931 chromaticity diagram with the spectral locus, the infrared material marker and the illustrative visible reference point."
                data-testid="cie-diagram"
              >
                <line
                  class="axis"
                  x1={cieChart.left}
                  y1={cieChart.top + cieChart.plotHeight}
                  x2={cieChart.left + cieChart.plotWidth}
                  y2={cieChart.top + cieChart.plotHeight}
                />
                <line
                  class="axis"
                  x1={cieChart.left}
                  y1={cieChart.top}
                  x2={cieChart.left}
                  y2={cieChart.top + cieChart.plotHeight}
                />
                <path class="locus" d={cieChart.path} fill="none" />
                {#if cieChart.materialPoint}
                  <circle
                    class="material-point"
                    cx={cieChart.materialPoint.x}
                    cy={cieChart.materialPoint.y}
                    r="6"
                    data-testid="cie-material-point"
                  />
                {:else}
                  <g data-testid="cie-infrared-marker">
                    <line
                      class="false-cross"
                      x1={cieChart.redEnd.x - 6}
                      y1={cieChart.redEnd.y - 6}
                      x2={cieChart.redEnd.x + 6}
                      y2={cieChart.redEnd.y + 6}
                    />
                    <line
                      class="false-cross"
                      x1={cieChart.redEnd.x - 6}
                      y1={cieChart.redEnd.y + 6}
                      x2={cieChart.redEnd.x + 6}
                      y2={cieChart.redEnd.y - 6}
                    />
                  </g>
                {/if}
                {#if cieChart.referencePoint}
                  <circle
                    class="reference-point"
                    cx={cieChart.referencePoint.x}
                    cy={cieChart.referencePoint.y}
                    r="5"
                    data-testid="cie-reference-point"
                  />
                {/if}
                <text class="tick" x={cieChart.left} y={cieChart.height - 10}>x</text>
                <text class="tick" x={cieChart.left - 6} y={cieChart.top + 4} text-anchor="end">
                  y
                </text>
              </svg>
              <figcaption>
                Spectral locus from the analytic CIE 1931 fit. The cross marks the infrared
                material: it has no visible chromaticity, so it is drawn in false colour at the red
                end. The hollow ring is an <strong>illustrative</strong> visible direct-gap
                reference (E_g(300 K) ≈ 2.0 eV, Si-like temperature coefficients, not Si or Ge); it
                moves as the temperature changes.
                {#if referenceInfo}
                  Reference point: {referenceInfo.wavelengthNm.toFixed(1)} nm, x
                  {referenceInfo.x.toFixed(3)}, y {referenceInfo.y.toFixed(3)}.
                {/if}
              </figcaption>
            </figure>
          {/if}
        </article>
      </section>

      <section class="panel" aria-labelledby="tables-heading">
        <h2 id="tables-heading">Accessible equivalent</h2>
        <p class="summary" data-testid="colour-summary">{summaryText}</p>
        <div class="table-wrap">
          <table data-testid="band-edge-table">
            <caption>
              EPM band edges and emission wavelength for {epm.material} (fixed lattice, relative to the
              Γ valence-band maximum)
            </caption>
            <thead>
              <tr>
                <th scope="col">Quantity</th>
                <th scope="col">Value</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Indirect gap</th>
                <td class="tabular">{epm.indirectGapEv.toFixed(4)} eV</td>
              </tr>
              <tr>
                <th scope="row">Conduction minimum</th>
                <td>
                  {epm.cbmLabel} valley, k = ({Array.from(epm.cbmKFractional)
                    .map((value) => value.toFixed(3))
                    .join(', ')})
                </td>
              </tr>
              <tr>
                <th scope="row">Direct Γ gap</th>
                <td class="tabular">{epm.directGapGammaEv.toFixed(4)} eV</td>
              </tr>
              <tr>
                <th scope="row">Γ–L gap</th>
                <td class="tabular">{epm.gammaLGapEv.toFixed(4)} eV</td>
              </tr>
              <tr>
                <th scope="row">Γ–X gap</th>
                <td class="tabular">{epm.gammaXGapEv.toFixed(4)} eV</td>
              </tr>
              <tr>
                <th scope="row">L − Δ</th>
                <td class="tabular">{epm.lMinusDeltaEv.toFixed(4)} eV</td>
              </tr>
              <tr>
                <th scope="row">Emission at EPM gap</th>
                <td class="tabular">
                  {epm.wavelengthNm.toFixed(1)} nm · infrared {epm.infrared ? 'yes' : 'no'}
                </td>
              </tr>
              <tr>
                <th scope="row">Basis and lattice constant</th>
                <td class="tabular">
                  {epm.planeWaveCount} plane waves · {epm.latticeConstantAngstrom.toFixed(3)} Å
                </td>
              </tr>
            </tbody>
          </table>

          <table data-testid="colour-table">
            <caption>Temperature readout at {temperature} K ({epmPath})</caption>
            <thead>
              <tr>
                <th scope="col">Diode</th>
                <th scope="col">Gap (eV)</th>
                <th scope="col">Wavelength (nm)</th>
                <th scope="col">Visible</th>
                <th scope="col">x</th>
                <th scope="col">y</th>
                <th scope="col">sRGB</th>
              </tr>
            </thead>
            <tbody>
              {#if info}
                <tr>
                  <th scope="row">{material} (selected)</th>
                  <td class="tabular">{info.gapEv.toFixed(4)}</td>
                  <td class="tabular">{info.wavelengthNm.toFixed(1)}</td>
                  <td>{info.visible ? 'yes' : 'no — infrared, false colour'}</td>
                  <td class="tabular">{info.visible ? info.x.toFixed(4) : '—'}</td>
                  <td class="tabular">{info.visible ? info.y.toFixed(4) : '—'}</td>
                  <td class="tabular">{rgbLabel(info)}</td>
                </tr>
              {/if}
              {#if referenceInfo}
                <tr>
                  <th scope="row">Visible reference (illustrative)</th>
                  <td class="tabular">{referenceInfo.gapEv.toFixed(4)}</td>
                  <td class="tabular">{referenceInfo.wavelengthNm.toFixed(1)}</td>
                  <td>{referenceInfo.visible ? 'yes' : 'no'}</td>
                  <td class="tabular">{referenceInfo.x.toFixed(4)}</td>
                  <td class="tabular">{referenceInfo.y.toFixed(4)}</td>
                  <td class="tabular">{rgbLabel(referenceInfo)}</td>
                </tr>
              {/if}
            </tbody>
          </table>

          <table data-testid="dos-summary-table">
            <caption>Density of states summary</caption>
            <thead>
              <tr>
                <th scope="col">Quantity</th>
                <th scope="col">Value</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Plane waves</th><td class="tabular">{epm.dosPlaneWaveCount}</td>
              </tr>
              <tr>
                <th scope="row">k-mesh</th><td class="tabular">
                  {epm.dosGrid}³ ({epm.dosKPoints} points)
                </td>
              </tr>
              <tr>
                <th scope="row">Broadening</th><td class="tabular">
                  {epm.dosBroadeningEv.toFixed(3)} eV
                </td>
              </tr>
              <tr>
                <th scope="row">Integral</th><td class="tabular">{epm.dosIntegral.toFixed(6)}</td>
              </tr>
              <tr>
                <th scope="row">Mean energy</th><td class="tabular">
                  {epm.dosMeanEnergyEv.toFixed(4)} eV
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <details>
          <summary>
            Full band-ribbon point table ({epm.pointCount} k-points × {epm.bandCount} bands)
          </summary>
          <div class="table-wrap">
            <table data-testid="band-point-table">
              <caption>
                Every plotted band-ribbon value, point-major, in eV relative to the Γ VBM
              </caption>
              <thead>
                <tr>
                  <th scope="col">Point</th>
                  <th scope="col">Distance</th>
                  {#each Array.from({ length: epm.bandCount }, (_, band) => band) as band}
                    <th scope="col">B{band + 1}</th>
                  {/each}
                </tr>
              </thead>
              <tbody>
                {#each Array.from({ length: epm.pointCount }, (_, index) => index) as index}
                  <tr>
                    <th scope="row">{index + 1}</th>
                    <td class="tabular">{epm.pathDistance[index].toFixed(3)}</td>
                    {#each Array.from({ length: epm.bandCount }, (_, band) => band) as band}
                      <td class="tabular">
                        {epm.bandsEv[index * epm.bandCount + band].toFixed(3)}
                      </td>
                    {/each}
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        </details>

        <details>
          <summary>Full DOS table ({epm.dosEnergiesEv.length} energy bins)</summary>
          <div class="table-wrap">
            <table data-testid="dos-point-table">
              <caption>Every plotted DOS value, normalised to unit integral</caption>
              <thead>
                <tr>
                  <th scope="col">Energy (eV)</th>
                  <th scope="col">Density (per eV)</th>
                </tr>
              </thead>
              <tbody>
                {#each Array.from(epm.dosEnergiesEv, (_, index) => index) as index}
                  <tr>
                    <td class="tabular">{epm.dosEnergiesEv[index].toFixed(3)}</td>
                    <td class="tabular">{epm.dosDensityPerEv[index].toFixed(6)}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        </details>
      </section>
    {/if}

    <section
      class="panel comparison"
      data-testid="gap-comparison"
      aria-labelledby="comparison-heading"
    >
      <h2 id="comparison-heading">Varshni (M2) versus Bose–Einstein (M2b)</h2>
      {#if gapModels}
        <p class="caveat">
          {gapModels.note} Both models use PSIS-LOO with NUTS draws; ln Z is not estimated here.
          {gapModels.comparison.ln_evidence_note}
        </p>
        <div class="table-wrap">
          <table>
            <caption>Posterior predictive comparison on the synthetic M2 window</caption>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Gap family</th>
                <th scope="col">ELPD<sub>LOO</sub></th>
                <th scope="col">SE</th>
                <th scope="col">p<sub>LOO</sub></th>
                <th scope="col">max Pareto-k</th>
                <th scope="col">LOO reliable</th>
              </tr>
            </thead>
            <tbody>
              {#each gapModels.models as model (model.id)}
                <tr>
                  <th scope="row">{model.id}</th>
                  <td>{model.family}</td>
                  <td class="tabular">{model.elpd_loo.toFixed(2)}</td>
                  <td class="tabular">{model.elpd_loo_se.toFixed(2)}</td>
                  <td class="tabular">{model.p_loo.toFixed(2)}</td>
                  <td class="tabular">{model.pareto_k_max.toFixed(2)}</td>
                  <td>{model.loo_reliable ? 'yes' : 'no'}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
        <p class="verdict" data-testid="gap-comparison-verdict">{gapModels.verdict}</p>
        <p class="caveat">
          Δ ELPD<sub>LOO</sub> (M2 − M2b) =
          <span class="tabular">{gapModels.comparison.elpd_difference.toFixed(2)}</span> ±
          <span class="tabular">{gapModels.comparison.elpd_difference_se.toFixed(2)}</span>
          ({Math.abs(gapModels.comparison.z_score).toFixed(2)} standard errors). Over {gapModels
            .curves.window_k[0]}–{gapModels.curves.window_k[1]}
          K the maximum gap difference between the posterior means is
          <span class="tabular">{(gapModels.curves.max_gap_difference_ev * 1e3).toFixed(2)}</span>
          meV (maximum voltage difference
          <span class="tabular">
            {(gapModels.curves.max_voltage_difference_v * 1e3).toFixed(3)}
          </span>
          mV). At 300 K: Varshni
          <span class="tabular">{gapModels.curves.reference_300k_ev.M2.toFixed(4)}</span>
          eV, Bose–Einstein
          <span class="tabular">{gapModels.curves.reference_300k_ev.M2b.toFixed(4)}</span> eV.
        </p>
        <p class="illustrative" data-testid="ni-link-label">
          <strong>n<sub>i</sub>(T) link: {gapModels.n_i_link.label}.</strong>
          {gapModels.n_i_link.note}
        </p>
      {:else if gapModelsFailed}
        <p class="caveat">
          The committed gap-model comparison artifact is not available in this build.
        </p>
      {:else}
        <p class="loading" role="status">Loading the committed gap-model comparison…</p>
      {/if}
    </section>

    <p class="method">
      Fixed-lattice EPM model gaps (Si 0.82 eV, Ge 0.96 eV), not room-temperature measurements. Keep
      the infrared badge: Si and Ge do not emit visible light. The CIE locus is the analytic
      Wyman–Sloan–Shirley fit; the visible reference point is illustrative.
    </p>
  </main>

  <StatusBar backend={stageBackend} core={stageCore} phase="Phase 6" {commit} />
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
    align-items: center;
    font-size: 0.82rem;
  }
  nav a {
    color: var(--ink-dim);
    text-decoration: none;
  }
  nav a:hover,
  nav a[aria-current='page'] {
    color: var(--ink);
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
    width: var(--page);
    margin: 0 auto;
    padding: 2rem 0 3rem;
    display: grid;
    gap: 1.5rem;
  }
  .hero h1 {
    font-size: clamp(2rem, 5vw, 3.6rem);
    line-height: 1.04;
    margin: 0.2rem 0 0.9rem;
  }
  .eyebrow {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin: 0;
  }
  .lede {
    max-width: 60ch;
    color: var(--ink-dim);
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1rem;
  }
  .chip,
  .badge {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border: var(--hairline);
    border-radius: 999px;
    padding: 0.28rem 0.6rem;
    color: var(--ink-dim);
  }
  .badge {
    display: inline-block;
    border-color: var(--ir);
    color: var(--ink);
    background: color-mix(in oklch, var(--ir) 18%, transparent);
  }
  .badge.visible {
    border-color: var(--accent);
    color: var(--ink);
    background: transparent;
  }
  .panel {
    border: var(--hairline);
    border-radius: 14px;
    padding: 1.1rem;
    background: color-mix(in oklch, var(--bg), white 3%);
  }
  .panel h2 {
    font-size: 1.05rem;
    margin: 0 0 0.8rem;
  }
  .grid {
    display: grid;
    gap: 1.2rem;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr));
  }
  .controls .control-row {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    align-items: center;
  }
  .toggle {
    display: inline-flex;
    gap: 0.4rem;
  }
  button,
  input[type='range'] {
    min-height: 44px;
  }
  .toggle button {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 0.5rem 0.8rem;
    color: var(--ink-dim);
    background: transparent;
    border: var(--hairline);
    border-radius: 999px;
    cursor: pointer;
  }
  .toggle button.active {
    color: var(--bg);
    background: var(--accent);
    border-color: var(--accent);
  }
  .slider-label {
    display: inline-flex;
    gap: 0.5rem;
    align-items: center;
    font-size: 0.82rem;
  }
  input[type='range'] {
    accent-color: var(--accent);
    width: min(100%, 260px);
  }
  figure {
    margin: 0;
  }
  svg {
    width: 100%;
    height: auto;
    display: block;
    background: var(--bg);
    border-radius: 10px;
  }
  .axis {
    stroke: var(--ink-dim);
    stroke-width: 1;
  }
  .gridline {
    stroke: color-mix(in oklch, var(--ink-dim) 25%, transparent);
    stroke-width: 1;
  }
  .tick {
    fill: var(--ink-dim);
    font-family: var(--font-mono);
    font-size: 10px;
  }
  .valence {
    stroke: var(--accent);
  }
  .conduction {
    stroke: var(--ink-dim);
  }
  .gap-line {
    stroke: var(--ink);
    stroke-width: 1.4;
    stroke-dasharray: 5 4;
  }
  .vbm {
    fill: var(--accent);
  }
  .cbm {
    fill: var(--ink-dim);
  }
  .gap-label {
    fill: var(--ink);
    font-family: var(--font-mono);
    font-size: 10px;
  }
  .dos-line {
    stroke: var(--accent);
  }
  .gap-band {
    fill: color-mix(in oklch, var(--accent) 10%, transparent);
  }
  .locus {
    stroke: var(--ink-dim);
    stroke-width: 1.5;
  }
  .material-point {
    fill: var(--ir);
  }
  .reference-point {
    fill: none;
    stroke: var(--accent);
    stroke-width: 2.2;
  }
  .false-cross {
    stroke: var(--ir);
    stroke-width: 2.6;
  }
  .lamp-row {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    align-items: center;
  }
  .lamp {
    width: 110px;
    flex: 0 0 auto;
  }
  .lamp svg {
    background: transparent;
  }
  .lamp-base {
    fill: var(--ink-dim);
  }
  .lamp-glow {
    filter: drop-shadow(0 0 12px currentColor);
  }
  .lamp.pulse .lamp-base {
    fill: var(--ink-dim);
  }
  .lamp-glow {
    animation: pulse 3.2s ease-in-out infinite;
  }
  @keyframes pulse {
    0%,
    100% {
      opacity: 0.82;
    }
    50% {
      opacity: 1;
    }
  }
  .caveat {
    color: var(--ink-dim);
    font-size: 0.86rem;
    line-height: 1.55;
  }
  figcaption {
    margin-top: 0.5rem;
    color: var(--ink-dim);
    font-size: 0.8rem;
    line-height: 1.5;
  }
  .summary {
    line-height: 1.6;
  }
  .table-wrap {
    overflow-x: auto;
    margin: 0.8rem 0;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8rem;
  }
  caption {
    text-align: left;
    color: var(--ink-dim);
    padding-bottom: 0.4rem;
  }
  th,
  td {
    border-bottom: 1px solid color-mix(in oklch, var(--ink-dim) 22%, transparent);
    padding: 0.38rem 0.5rem;
    text-align: left;
    vertical-align: top;
  }
  thead th {
    color: var(--ink-dim);
    font-weight: 500;
  }
  .tabular {
    font-variant-numeric: tabular-nums;
    font-family: var(--font-mono);
    font-size: 0.78rem;
  }
  details {
    margin: 0.8rem 0;
  }
  summary {
    cursor: pointer;
    color: var(--accent);
    min-height: 32px;
  }
  .verdict {
    border-left: 2px solid var(--accent);
    padding-left: 0.8rem;
    line-height: 1.55;
  }
  .illustrative {
    border: 1px dashed var(--ink-dim);
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    font-size: 0.85rem;
    line-height: 1.55;
  }
  .error {
    color: var(--ink);
  }
  .loading {
    color: var(--ink-dim);
  }
  .method {
    color: var(--ink-dim);
    font-size: 0.88rem;
    line-height: 1.6;
  }
  @media (prefers-reduced-motion: reduce) {
    .lamp.pulse .lamp-base {
      fill: var(--ink-dim);
    }
    .lamp-glow {
      animation: none;
    }
  }
</style>
