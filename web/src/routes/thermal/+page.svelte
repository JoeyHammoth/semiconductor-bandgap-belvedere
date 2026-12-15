<script lang="ts">
  import { onMount } from 'svelte';
  import { EnginePool, defaultPoolSize } from '../../lib/engine/pool';
  import type { ThermalTwinResult } from '../../lib/engine/protocol';
  import { wasmBase } from '../../lib/infer/case';
  import StatusBar from '../../lib/ui/StatusBar.svelte';

  let pool: EnginePool | null = null;
  let result = $state<ThermalTwinResult | null>(null);
  let error = $state<string | null>(null);
  let running = $state(false);
  let canvas = $state<HTMLCanvasElement | null>(null);
  let daylight = $state(false);

  const commit = typeof __COMMIT_HASH__ === 'string' ? __COMMIT_HASH__ : 'dev';
  const rows = $derived(
    result
      ? Array.from({ length: Math.ceil(result.sampleCount / 20) }, (_, index) => {
          const point = Math.min(result!.sampleCount - 1, index * 20);
          return {
            time: result!.timeS[point],
            plate: result!.plateK[point],
            junction: result!.junctionK[point],
            sensor: result!.sensorK[point],
            observed: result!.observedK[point],
            rts: result!.rtsJunctionK[point],
            rtsSd: result!.rtsSdK[point],
            gp: result!.gpMeanK[point],
            matern: result!.maternMeanK[point],
            maternSd: result!.maternSdK[point],
          };
        })
      : [],
  );
  const dmdModes = $derived(
    result
      ? Array.from(result.dmdTauS, (tau, index) => {
          const low = result!.dmdTauLowS[index];
          const high = result!.dmdTauHighS[index];
          const band =
            Number.isFinite(low) && Number.isFinite(high)
              ? ` (${low.toFixed(0)}–${high.toFixed(0)})`
              : '';
          return `${tau.toFixed(0)}${band}`;
        }).join(' · ')
      : '',
  );
  const greyBoxModes = $derived(
    result
      ? Array.from(result.greyboxTauS, (tau, index) => {
          const low = result!.greyboxTauLowS[index];
          const high = result!.greyboxTauHighS[index];
          const band =
            Number.isFinite(low) && Number.isFinite(high)
              ? ` (${low.toFixed(0)}–${high.toFixed(0)})`
              : '';
          return `${tau.toFixed(1)}${band}`;
        }).join(' · ')
      : '',
  );
  const lagError = $derived(
    result ? Math.abs(result.lagTauS - result.trueTauS) / Math.max(1e-9, result.trueTauS) : null,
  );
  const rcModes = $derived(
    result ? Array.from(result.rcTauS, (tau) => tau.toFixed(0)).join(' · ') : '',
  );
  const modeRows = $derived(
    result
      ? Array.from(
          { length: Math.min(result.rcTauS.length, result.dmdTauS.length) },
          (_, index) => ({
            mode: index + 1,
            rc: result!.rcTauS[index].toFixed(1),
            dmd: `${result!.dmdTauS[index].toFixed(1)} (${result!.dmdTauLowS[index].toFixed(0)}–${result!.dmdTauHighS[index].toFixed(0)})`,
            greybox: `${result!.greyboxTauS[index].toFixed(1)} (${result!.greyboxTauLowS[index].toFixed(0)}–${result!.greyboxTauHighS[index].toFixed(0)})`,
            dmdError: (result!.rcDmdRelativeError[index] * 100).toFixed(1),
            greyboxError: (result!.rcGreyboxRelativeError[index] * 100).toFixed(1),
            flagged: result!.rcDisagreementModes.includes(index),
          }),
        )
      : [],
  );
  const gapRows = $derived(
    result
      ? [
          { label: 'Raw (sensor label)', offset: result.gapRawOffsetEv, sd: result.gapRawSdEv },
          {
            label: 'RTS-corrected (junction label)',
            offset: result.gapCorrectedOffsetEv,
            sd: result.gapCorrectedSdEv,
          },
          { label: 'Shift (raw − corrected)', offset: result.gapShiftEv, sd: result.gapShiftSdEv },
        ]
      : [],
  );
  const flaggedModes = $derived(
    result ? Array.from(result.rcDisagreementModes, (index) => `m${index + 1}`).join(', ') : '',
  );

  function microEv(value: number): string {
    return (value * 1e6).toFixed(1);
  }

  const raceMetrics = $derived(
    result
      ? [
          {
            label: 'PID',
            settling: result.controlPidSettlingS,
            overshoot: result.controlPidOvershootPercent,
            steady: result.controlPidSteadyStateK,
          },
          {
            label: 'MPC',
            settling: result.controlMpcSettlingS,
            overshoot: result.controlMpcOvershootPercent,
            steady: result.controlMpcSteadyStateK,
          },
        ]
      : [],
  );
  const raceRows = $derived(
    result
      ? Array.from({ length: Math.ceil(result.controlTimeS.length / 10) }, (_, index) => {
          const point = Math.min(result!.controlTimeS.length - 1, index * 10);
          return {
            time: result!.controlTimeS[point],
            setpoint: result!.controlSetpointK[point],
            pid: result!.controlPidK[point],
            mpc: result!.controlMpcK[point],
          };
        })
      : [],
  );
  // A static SVG rather than a canvas: the race has nothing to animate, so the
  // reduced-motion equivalent is the table below and the chart itself.
  const raceChart = $derived.by(() => {
    if (!result) return null;
    const times = result.controlTimeS;
    let low = Infinity;
    let high = -Infinity;
    for (const values of [result.controlSetpointK, result.controlPidK, result.controlMpcK]) {
      for (const value of values) {
        low = Math.min(low, value);
        high = Math.max(high, value);
      }
    }
    low = Math.max(0, low - 1);
    high = high + 1;
    const width = 880;
    const height = 300;
    const left = 56;
    const right = 16;
    const top = 16;
    const bottom = 36;
    const span = Math.max(1e-9, times[times.length - 1] - times[0]);
    const x = (index: number) => left + ((width - left - right) * (times[index] - times[0])) / span;
    const y = (value: number) =>
      top + (height - top - bottom) * (1 - (value - low) / Math.max(1e-9, high - low));
    const path = (values: Float64Array) =>
      Array.from(
        values,
        (value, index) => `${index === 0 ? 'M' : 'L'}${x(index).toFixed(1)},${y(value).toFixed(1)}`,
      ).join(' ');
    return {
      setpoint: path(result.controlSetpointK),
      pid: path(result.controlPidK),
      mpc: path(result.controlMpcK),
      low,
      high,
      lastTime: times[times.length - 1],
      left,
      top,
      right: width - right,
      baseline: top + (height - top - bottom),
      height,
    };
  });

  function applyTheme() {
    document.documentElement.dataset.theme = daylight ? 'daylight' : 'darkroom';
    localStorage.setItem('bgo-theme', daylight ? 'daylight' : 'darkroom');
  }

  function toggleTheme() {
    daylight = !daylight;
    applyTheme();
    draw();
  }

  async function run() {
    if (running) return;
    running = true;
    error = null;
    try {
      pool ??= new EnginePool(defaultPoolSize(), wasmBase());
      const response = await pool.thermalTwin(0x5eed_7e11);
      if (!response.ok) throw new Error(response.error);
      const value = response.value;
      if (typeof value !== 'object' || value === null || !('timeS' in value)) {
        throw new Error('thermal worker returned no trace');
      }
      result = value as ThermalTwinResult;
      requestAnimationFrame(draw);
    } catch (cause) {
      error = cause instanceof Error ? cause.message : String(cause);
    } finally {
      running = false;
    }
  }

  async function draw() {
    const element = canvas;
    const trace = result;
    if (!element || !trace) return;
    // The plot is the largest part of this route's own chunk and cannot be
    // used before a trace exists, so it loads after the run instead of with
    // the page. Vite emits it as a separate chunk and does not preload it.
    const { drawThermalPlot } = await import('../../lib/thermal/plot');
    drawThermalPlot(element, trace);
  }
  onMount(() => {
    daylight = localStorage.getItem('bgo-theme') === 'daylight';
    applyTheme();
    void run();
    const resize = () => draw();
    window.addEventListener('resize', resize);
    return () => {
      window.removeEventListener('resize', resize);
      pool?.dispose();
      pool = null;
    };
  });
</script>

<svelte:head>
  <title>Thermal twin — Band-Gap Observatory</title>
  <meta
    name="description"
    content="A synthetic first-order thermal twin showing plate, junction and lagging sensor temperature, with a recovered sensor time constant."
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
      <a href="../thermal/" aria-current="page">Thermal</a>
      <a href="../colour/">Colour</a>
      <a href="../design/">Design</a>
      <a href="../explore/">Morph</a>
      <a href="../story/">Story</a>
      <button class="theme" type="button" onclick={toggleTheme} aria-pressed={daylight}>
        {daylight ? 'Darkroom' : 'Daylight'}
      </button>
    </nav>
  </header>

  <main>
    <p class="eyebrow">Phase 4 · S6 · synthetic thermal twin</p>
    <h1>Where the sensor lags the junction</h1>
    <p class="lede">
      The plate heats, the diode junction follows, and the sensor follows more slowly. The first
      slice of the M5 thermal model is a deterministic three-state chain driven by a three-pulse
      heater schedule, followed by a UKF/RTS state estimate of the hidden junction, a GP residual
      diagnostic and a Matérn-3/2 latent discrepancy.
    </p>

    <section class="run panel" aria-labelledby="run-title">
      <div>
        <h2 id="run-title">Run the thermal twin</h2>
        <p class="caveat">
          Synthetic only. This is not the lost lab trace; the GP uses fixed RBF hyperparameters and
          the Matérn discrepancy a grid-fitted length and signal scale, both as diagnostics rather
          than calibrated physical models.
        </p>
      </div>
      <button type="button" onclick={run} disabled={running} data-testid="thermal-run">
        {running ? 'Running…' : 'Run twin'}
      </button>
      {#if error}<p class="error" role="status">{error}</p>{/if}
    </section>

    {#if result}
      <section class="result" data-testid="thermal" aria-labelledby="result-title">
        <div class="section-head">
          <h2 id="result-title">Plate → junction → sensor</h2>
          <span class="badge" data-testid="thermal-lag">
            τ sensor {result.lagTauS.toFixed(1)} s · true {result.trueTauS.toFixed(1)} s
          </span>
        </div>
        <figure class="plot">
          <canvas bind:this={canvas} data-testid="thermal-plot" aria-hidden="true"></canvas>
          <figcaption>
            Thin dim line: plate. Accent line: latent junction. Orange line: sensor. Dots: noisy
            synthetic observations. Dashed blue: RTS-smoothed junction. Bands: RTS 1σ around the
            junction and the GP residual 1σ around the sensor. Bottom strip: the post-smoother
            sensor residual as dots, with the smoothed Matérn-3/2 discrepancy (green line) and its
            1σ band on a scale magnified to the residual. Bottom ladder: fitted time constants on a
            log scale — filled bars and dots are DMDc with its 5–95% band, thin bars and open
            squares are the grey-box fit with its residual-bootstrap band.
          </figcaption>
        </figure>
        <div class="metrics">
          <p>
            <span class="label">Recovered lag</span>
            <strong class="tabular">{result.lagTauS.toFixed(2)} s</strong>
          </p>
          <p>
            <span class="label">True lag</span>
            <strong class="tabular">{result.trueTauS.toFixed(2)} s</strong>
          </p>
          <p>
            <span class="label">Relative error</span>
            <strong class="tabular">
              {lagError === null ? '—' : `${(lagError * 100).toFixed(2)}%`}
            </strong>
          </p>
          <p>
            <span class="label">Peak junction−sensor</span>
            <strong class="tabular">{result.maxLagK.toFixed(2)} K</strong>
          </p>
          <p data-testid="thermal-smoother">
            <span class="label">RTS junction RMSE</span>
            <strong class="tabular">{result.junctionRmseK.toFixed(3)} K</strong>
          </p>
          <p data-testid="thermal-gp">
            <span class="label">GP residual RMS</span>
            <strong class="tabular">{result.gpRmsK.toFixed(3)} K</strong>
          </p>
          <p data-testid="thermal-matern">
            <span class="label">Matérn σ (fitted)</span>
            <strong class="tabular">{result.maternSignalSdK.toFixed(4)} K</strong>
          </p>
          <p data-testid="thermal-matern-fit">
            <span class="label">Matérn ℓ · 95% coverage</span>
            <strong class="tabular">
              {result.maternLengthScaleS.toFixed(0)} s · {(result.maternCoverage95 * 100).toFixed(
                0,
              )}%
            </strong>
          </p>
          <p data-testid="thermal-likelihood">
            <span class="label">Kalman log-likelihood</span>
            <strong class="tabular">{result.kalmanLogLikelihood.toFixed(1)}</strong>
          </p>
          <p data-testid="thermal-modes">
            <span class="label">DMDc τ (5–95% band)</span>
            <strong class="tabular">
              {dmdModes} s
            </strong>
          </p>
          <p data-testid="thermal-greybox">
            <span class="label">Grey-box τ (5–95% band)</span>
            <strong class="tabular">{greyBoxModes} s</strong>
          </p>
          <p data-testid="thermal-rc">
            <span class="label">RC τ (exact)</span>
            <strong class="tabular">{rcModes} s</strong>
          </p>
          <p data-testid="thermal-gap">
            <span class="label">E_g shift · {result.gapReferenceTemperatureK.toFixed(0)} K</span>
            <strong class="tabular">
              {microEv(result.gapShiftEv)} µeV ({microEv(result.gapShiftLowEv)} to {microEv(
                result.gapShiftHighEv,
              )})
            </strong>
          </p>
        </div>
        <table class="trace-table" data-testid="thermal-table">
          <caption>
            S6 accessible equivalent: synthetic thermal state every 200 s, with the RTS and Matérn
            1σ bands drawn on the plot
          </caption>
          <thead>
            <tr>
              <th scope="col">Time (s)</th>
              <th scope="col">Plate (K)</th>
              <th scope="col">Junction (K)</th>
              <th scope="col">Sensor (K)</th>
              <th scope="col">Observed (K)</th>
              <th scope="col">RTS junction (K)</th>
              <th scope="col">RTS 1σ (K)</th>
              <th scope="col">GP mean (K)</th>
              <th scope="col">Matérn mean (mK)</th>
              <th scope="col">Matérn 1σ (mK)</th>
            </tr>
          </thead>
          <tbody>
            {#each rows as row}
              <tr>
                <td class="tabular">{row.time.toFixed(0)}</td>
                <td class="tabular">{row.plate.toFixed(2)}</td>
                <td class="tabular">{row.junction.toFixed(2)}</td>
                <td class="tabular">{row.sensor.toFixed(2)}</td>
                <td class="tabular">{row.observed.toFixed(2)}</td>
                <td class="tabular">{row.rts.toFixed(2)}</td>
                <td class="tabular">{row.rtsSd.toFixed(3)}</td>
                <td class="tabular">{row.gp.toFixed(3)}</td>
                <td class="tabular">{(row.matern * 1000).toFixed(1)}</td>
                <td class="tabular">{(row.maternSd * 1000).toFixed(1)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
        <h3 class="subhead">Exact RC constants beside the fitted estimators</h3>
        <table class="trace-table" data-testid="thermal-mode-table">
          <caption>
            RC constants are the analytic eigenmodes of the configured three-stage chain, so they
            are exact rather than uncertain. A mode is flagged when either fit is outside the
            {' '}{(result.rcTolerance * 100).toFixed(0)}% relative tolerance; flagged modes are
            {flaggedModes || 'none'}.
          </caption>
          <thead>
            <tr>
              <th scope="col">Mode</th>
              <th scope="col">RC τ (s, exact)</th>
              <th scope="col">DMDc τ (s, 5–95%)</th>
              <th scope="col">Grey-box τ (s, 5–95%)</th>
              <th scope="col">DMDc error</th>
              <th scope="col">Grey-box error</th>
              <th scope="col">Disagreement</th>
            </tr>
          </thead>
          <tbody>
            {#each modeRows as row}
              <tr>
                <th scope="row">m{row.mode}</th>
                <td class="tabular">{row.rc}</td>
                <td class="tabular">{row.dmd}</td>
                <td class="tabular">{row.greybox}</td>
                <td class="tabular">{row.dmdError}%</td>
                <td class="tabular">{row.greyboxError}%</td>
                <td class="tabular">{row.flagged ? 'flagged' : 'within tolerance'}</td>
              </tr>
            {/each}
          </tbody>
        </table>

        <h3 class="subhead">Where the sensor lag lands in E_g</h3>
        <p class="caveat">
          Both fits read the same {result.gapPoints} synthetic gap readings, generated at the junction
          temperature with a stated {(result.gapReadoutNoiseEv * 1e3).toFixed(2)} meV readout noise. The
          raw fit labels each reading with the sensor temperature; the corrected fit uses the RTS-smoothed
          junction. Because the campaign sits on the heating ramp, the junction leads the sensor by
          <span class="tabular">{result.gapMeanLagK.toFixed(3)} K</span>
          on average, so the raw fit sits below the corrected one. The shift interval is the Gaussian
          posterior of the difference, which keeps the shared readings rather than adding two independent
          variances.
        </p>
        <table class="trace-table" data-testid="thermal-gap-table">
          <caption>
            Static equivalent of the S6 gap card: local linear gap readout at
            {' '}{result.gapReferenceTemperatureK.toFixed(0)} K, in micro-electronvolts.
          </caption>
          <thead>
            <tr>
              <th scope="col">Fit</th>
              <th scope="col">E_g at reference (µeV)</th>
              <th scope="col">Posterior sd (µeV)</th>
            </tr>
          </thead>
          <tbody>
            {#each gapRows as row}
              <tr>
                <th scope="row">{row.label}</th>
                <td class="tabular">{microEv(row.offset)}</td>
                <td class="tabular">{microEv(row.sd)}</td>
              </tr>
            {/each}
            <tr>
              <th scope="row">95% interval of the shift (µeV)</th>
              <td class="tabular" colspan="2">
                {microEv(result.gapShiftLowEv)} to {microEv(result.gapShiftHighEv)}
              </td>
            </tr>
          </tbody>
        </table>

        <section data-testid="thermal-race" aria-labelledby="race-heading">
          <h3 class="subhead" id="race-heading">Two controllers, one chain</h3>
          <p class="caveat">
            Simulation only: nothing here commands a Peltier. Both traces are the same synthetic
            three-stage chain, started at ambient with the same
            <span class="tabular">{result.controlStepK.toFixed(0)} K</span> setpoint step and the
            same sensor-noise sequence, so they differ only in the controller. The heater target is
            limited to
            <span class="tabular">+{result.controlMaxCommandK.toFixed(0)} K</span>. The PID runs on
            the raw sensor with P =
            <span class="tabular">{result.controlPidGains[0].toFixed(1)}</span>, I =
            <span class="tabular">{result.controlPidGains[1].toExponential(0)}</span> s⁻¹ and D =
            <span class="tabular">{result.controlPidGains[2].toFixed(0)}</span> s through a 20 s
            derivative filter, with conditional integration. The MPC minimises the squared error
            plus
            <span class="tabular">{result.controlMoveWeight.toFixed(2)}</span> times the squared
            command change over <span class="tabular">{result.controlHorizonS.toFixed(0)} s</span>
            ({result.controlHorizonSteps} moves), solved by projected coordinate descent, and predicts
            from its own model state — which is exact here, and which a real loop would have to replace
            with the RTS estimate above.
          </p>
          {#if raceChart}
            <figure class="race">
              <svg
                class="race-plot"
                viewBox="0 0 880 300"
                aria-hidden="true"
                data-testid="thermal-race-plot"
              >
                <line
                  class="axis"
                  x1={raceChart.left}
                  y1={raceChart.baseline}
                  x2={raceChart.right}
                  y2={raceChart.baseline}
                />
                <line
                  class="axis"
                  x1={raceChart.left}
                  y1={raceChart.top}
                  x2={raceChart.left}
                  y2={raceChart.baseline}
                />
                <path class="setpoint" d={raceChart.setpoint} />
                <path class="pid" d={raceChart.pid} />
                <path class="mpc" d={raceChart.mpc} />
                <text x={raceChart.left - 8} y={raceChart.top + 4} text-anchor="end">
                  {raceChart.high.toFixed(1)}
                </text>
                <text x={raceChart.left - 8} y={raceChart.baseline} text-anchor="end">
                  {raceChart.low.toFixed(1)}
                </text>
                <text x={raceChart.left} y={raceChart.height - 12}>0 s</text>
                <text x={raceChart.right} y={raceChart.height - 12} text-anchor="end">
                  {raceChart.lastTime.toFixed(0)} s
                </text>
              </svg>
              <figcaption>
                Static chart, no animation, so reduced motion needs nothing extra. Sensor
                temperature in kelvin above ambient against time; dashed grey is the setpoint, blue
                the PID, accent the MPC. The tables below are its accessible equivalent.
              </figcaption>
            </figure>
            <p class="legend">
              <span><i class="swatch setpoint"></i>Setpoint</span>
              <span><i class="swatch pid"></i>PID</span>
              <span><i class="swatch mpc"></i>MPC</span>
            </p>
          {/if}
          <table class="trace-table" data-testid="thermal-race-table">
            <caption>
              Controller comparison. A trace has settled once it stays inside ±{result.controlBandK.toFixed(
                1,
              )} K of the setpoint for the rest of the run; overshoot is the peak above the setpoint as
              a percentage of the {result.controlStepK.toFixed(0)} K step; steady-state error is the mean
              absolute error over the last fifth of the run.
            </caption>
            <thead>
              <tr>
                <th scope="col">Controller</th>
                <th scope="col">Settling time (s)</th>
                <th scope="col">Overshoot (%)</th>
                <th scope="col">Steady-state error (K)</th>
              </tr>
            </thead>
            <tbody>
              {#each raceMetrics as row}
                <tr>
                  <th scope="row">{row.label}</th>
                  <td class="tabular">{row.settling.toFixed(0)}</td>
                  <td class="tabular">{row.overshoot.toFixed(1)}</td>
                  <td class="tabular">{row.steady.toFixed(3)}</td>
                </tr>
              {/each}
            </tbody>
          </table>
          <table class="trace-table" data-testid="thermal-race-trace-table">
            <caption>
              Static equivalent of the race chart: sensor temperature every 100 s, in kelvin above
              ambient.
            </caption>
            <thead>
              <tr>
                <th scope="col">Time (s)</th>
                <th scope="col">Setpoint (K)</th>
                <th scope="col">PID (K)</th>
                <th scope="col">MPC (K)</th>
              </tr>
            </thead>
            <tbody>
              {#each raceRows as row}
                <tr>
                  <td class="tabular">{row.time.toFixed(0)}</td>
                  <td class="tabular">{row.setpoint.toFixed(2)}</td>
                  <td class="tabular">{row.pid.toFixed(2)}</td>
                  <td class="tabular">{row.mpc.toFixed(2)}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </section>

        <p class="receipt">
          Ambient <span class="tabular">{result.ambientK.toFixed(2)} K</span>, heater
          <span class="tabular">+{result.heaterK.toFixed(1)} K</span>. The lag estimate uses the
          first-order relation between the latent junction and sensor series. The UKF runs on the
          noisy sensor only; RTS smoothing uses the full trace. Sensor RMSE is
          <span class="tabular">{result.sensorRmseK.toFixed(3)} K</span>. The post-smoother residual
          is carried as a two-state Matérn-3/2 SDE whose length and signal scales come from a grid
          hyperprior: ℓ = <span class="tabular">{result.maternLengthScaleS.toFixed(0)} s</span>, σ =
          <span class="tabular">{result.maternSignalSdK.toFixed(4)} K</span>{result.maternAtGridEdge
            ? ' (at the grid floor, so the residual needs no smooth discrepancy beyond sensor noise)'
            : ''}, with <span class="tabular">{(result.maternCoverage95 * 100).toFixed(1)}%</span>
          of residuals inside the 95% predictive band. Hankel-DMDc on the observed series fits a fourth-order
          companion model to the three-pulse schedule and reports the three distinct modes within
          <span class="tabular">{(result.dmdMaxRelativeError * 100).toFixed(1)}%</span> of the chain
          constants (fit residual
          <span class="tabular">{(result.dmdRelativeResidual * 100).toFixed(1)}%</span>). The bands
          come from
          <span class="tabular">{result.dmdBootstrapReplicates}</span> parametric-bootstrap refits
          of the fitted model over the trace; the middle and fastest poles are the least certain, so
          this is a diagnostic, not an identification claim. A grey-box output-error fit of the same
          chain, which assumes the three-state structure and the known heater schedule instead of
          identifying it, returns
          <span class="tabular">{greyBoxModes} s</span> (worst modal error
          <span class="tabular">{(result.greyboxMaxRelativeError * 100).toFixed(1)}%</span>,
          output-error RMS <span class="tabular">{result.greyboxOutputRmsK.toFixed(3)} K</span>,
          bands from <span class="tabular">{result.greyboxBootstrapReplicates}</span>
          residual-bootstrap refits). It recovers the sensor pole that the blind ARX fit biases; it is
          shown beside DMDc rather than replacing it, because it only validates the chain it already assumes.
          The exact RC eigenmodes of the same chain are
          <span class="tabular">{rcModes} s</span>; against them DMDc is off by
          <span class="tabular">
            {(Math.max(...Array.from(result.rcDmdRelativeError)) * 100).toFixed(1)}%
          </span>
          at worst and the grey-box fit by
          <span class="tabular">
            {(Math.max(...Array.from(result.rcGreyboxRelativeError)) * 100).toFixed(1)}%
          </span>, so the disagreement is named on the page rather than left implicit.
        </p>
      </section>
    {/if}

    <section class="method" aria-labelledby="method-title">
      <p class="eyebrow">Estimator boundary</p>
      <h2 id="method-title">A reference chain, not a calibrated device model</h2>
      <p>
        The UKF sees only the noisy sensor and uses the synthetic first-order dynamics; RTS uses the
        full trace. The GP is fitted to the post-smoother residual with fixed RBF hyperparameters.
        The Kalman marginal likelihood is the filter's own predictive log-density, not a
        model-evidence estimate. Hankel-DMDc reports damping constants from a delay embedding. The
        Matérn-3/2 discrepancy is carried as a two-state latent SDE whose length and signal scales
        are fitted on a grid hyperprior, so the discrepancy is a state of the model rather than a
        kernel fit. The grey-box fit is the opposite trade: it assumes the chain structure to remove
        the errors-in-variables bias, so it cannot discover a structure the chain does not have.
      </p>
    </section>
  </main>
  <StatusBar backend="wasm" core="thermal" phase="Phase 4" {commit} />
</div>

<style>
  .shell {
    min-height: 100dvh;
    display: flex;
    flex-direction: column;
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
    max-width: 18ch;
  }
  h2 {
    font-size: var(--step-2);
    margin: 0;
  }
  .lede {
    max-width: 70ch;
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
  .receipt {
    font-size: 0.8rem;
    color: var(--ink-dim);
    max-width: 72ch;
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
    margin: 1rem 0 1.5rem;
  }
  canvas {
    width: 100%;
    height: 520px;
    background: var(--surface);
    border: var(--hairline);
    border-radius: var(--radius);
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
    margin: 1rem 0 1.5rem;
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
  .metrics strong {
    display: block;
    margin-top: 0.2rem;
  }
  .trace-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-mono);
    font-size: 0.78rem;
  }
  .trace-table caption {
    text-align: left;
    color: var(--ink-dim);
    font-size: 0.75rem;
    padding-bottom: 0.5rem;
  }
  .subhead {
    font-size: var(--step-1);
    margin: 2rem 0 0.8rem;
  }
  .trace-table th,
  .trace-table td {
    text-align: left;
    padding: 0.45rem 0.5rem;
    border-bottom: var(--hairline);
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
  .race-plot text {
    fill: var(--ink-dim);
    font-family: var(--font-mono);
    font-size: 11px;
  }
  .race-plot .setpoint {
    fill: none;
    stroke: var(--ink-dim);
    stroke-width: 1.5;
    stroke-dasharray: 6 6;
  }
  .race-plot .pid {
    fill: none;
    stroke: oklch(0.72 0.12 250);
    stroke-width: 2;
  }
  .race-plot .mpc {
    fill: none;
    stroke: var(--accent);
    stroke-width: 2;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    margin: 0.4rem 0 1rem;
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
  .swatch.setpoint {
    background: var(--ink-dim);
  }
  .swatch.pid {
    background: oklch(0.72 0.12 250);
  }
  .swatch.mpc {
    background: var(--accent);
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
  @media (max-width: 760px) {
    .metrics {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
</style>
