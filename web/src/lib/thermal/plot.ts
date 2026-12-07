import type { ThermalTwinResult } from '../engine/protocol';

/**
 * Draw the S6 thermal trace, residual strip and mode ladder.
 *
 * Kept out of the route component and imported on demand: it is the largest
 * part of `/thermal/`'s own chunk, and it is only useful once a trace exists,
 * so loading it with the page would put code on the first-paint path that the
 * page cannot use until the run has finished.
 */
export function drawThermalPlot(element: HTMLCanvasElement, result: ThermalTwinResult): void {
  const width = Math.max(320, Math.floor(element.clientWidth));
  const height = Math.max(300, Math.floor(element.clientHeight));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  element.width = width * dpr;
  element.height = height * dpr;
  const context = element.getContext('2d');
  if (!context) return;
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, width, height);
  const styles = getComputedStyle(document.documentElement);
  const ink = styles.getPropertyValue('--ink').trim() || 'CanvasText';
  const dim = styles.getPropertyValue('--ink-dim').trim() || 'CanvasText';
  const accent = styles.getPropertyValue('--accent').trim() || 'CanvasText';
  const hair = styles.getPropertyValue('--hair').trim() || 'CanvasText';
  const sensorColour = 'oklch(0.82 0.15 40)';
  const smootherColour = 'oklch(0.72 0.12 260)';
  const discrepancyColour = 'oklch(0.78 0.11 160)';
  const greyboxColour = 'oklch(0.86 0.1 90)';

  const margin = { left: 58, right: 18, top: 24, bottom: 48 };
  const plotWidth = width - margin.left - margin.right;
  const available = height - margin.top - margin.bottom;
  const stripGap = 26;
  const ladderGap = 22;
  const ladderHeight = 72;
  const stripHeight = Math.max(52, Math.round(available * 0.2));
  const plotHeight = available - stripHeight - stripGap - ladderHeight - ladderGap;
  const values = [
    ...result.plateK,
    ...result.junctionK,
    ...result.sensorK,
    ...result.observedK,
    ...result.rtsJunctionK,
  ];
  const low = Math.min(...values) - 0.5;
  const high = Math.max(...values) + 0.5;
  const xMax = result.timeS[result.sampleCount - 1] || 1;
  const px = (time: number) => margin.left + (time / xMax) * plotWidth;
  const py = (temperature: number) =>
    margin.top + (1 - (temperature - low) / (high - low)) * plotHeight;

  context.strokeStyle = hair;
  context.lineWidth = 1;
  context.strokeRect(margin.left, margin.top, plotWidth, plotHeight);
  context.font = '11px ui-monospace, monospace';
  context.fillStyle = dim;
  for (let tick = 0; tick <= 3; tick += 1) {
    const temperature = low + ((high - low) * tick) / 3;
    const y = py(temperature);
    context.beginPath();
    context.moveTo(margin.left, y);
    context.lineTo(margin.left + plotWidth, y);
    context.stroke();
    context.fillText(`${temperature.toFixed(1)} K`, 6, y + 4);
  }
  for (let tick = 0; tick <= 3; tick += 1) {
    const time = (xMax * tick) / 3;
    context.fillText(`${Math.round(time)} s`, px(time) - 14, height - 24);
  }

  const line = (series: Float64Array, colour: string, widthPx: number, alpha = 1) => {
    context.globalAlpha = alpha;
    context.strokeStyle = colour;
    context.lineWidth = widthPx;
    context.beginPath();
    for (let index = 0; index < result.sampleCount; index += 1) {
      const x = px(result.timeS[index]);
      const y = py(series[index]);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }
    context.stroke();
    context.globalAlpha = 1;
  };
  const band = (centre: Float64Array, spread: Float64Array, colour: string, alpha: number) => {
    context.beginPath();
    for (let index = 0; index < result.sampleCount; index += 1) {
      const x = px(result.timeS[index]);
      const y = py(centre[index] + spread[index]);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }
    for (let index = result.sampleCount - 1; index >= 0; index -= 1) {
      context.lineTo(px(result.timeS[index]), py(centre[index] - spread[index]));
    }
    context.closePath();
    context.fillStyle = colour;
    context.globalAlpha = alpha;
    context.fill();
    context.globalAlpha = 1;
  };
  const gpCentre = result.sensorK.map((value, index) => value + result.gpMeanK[index]);
  band(result.rtsJunctionK, result.rtsSdK, smootherColour, 0.12);
  band(gpCentre, result.gpSdK, sensorColour, 0.08);
  line(result.plateK, dim, 1.25, 0.75);
  line(result.junctionK, accent, 2);
  line(result.sensorK, sensorColour, 1.5);
  context.save();
  context.setLineDash([6, 4]);
  line(result.rtsJunctionK, smootherColour, 1.6, 0.95);
  context.restore();

  context.fillStyle = sensorColour;
  for (let index = 0; index < result.sampleCount; index += 4) {
    context.beginPath();
    context.arc(px(result.timeS[index]), py(result.observedK[index]), 1.4, 0, Math.PI * 2);
    context.fill();
  }

  // Residual strip: the post-smoother sensor residual with the fitted
  // Matérn-3/2 1σ band drawn around its smoothed mean.
  const stripTop = margin.top + plotHeight + stripGap;
  const residual = result.observedK.map((value, index) => value - result.rtsSensorK[index]);
  let extent = 0;
  for (let index = 0; index < result.sampleCount; index += 1) {
    extent = Math.max(
      extent,
      Math.abs(residual[index]),
      Math.abs(result.maternMeanK[index]) + result.maternSdK[index],
    );
  }
  extent = extent > 0 ? extent * 1.25 : 0.1;
  const ry = (value: number) => stripTop + (1 - (value + extent) / (2 * extent)) * stripHeight;

  context.globalAlpha = 1;
  context.strokeStyle = hair;
  context.lineWidth = 1;
  context.strokeRect(margin.left, stripTop, plotWidth, stripHeight);
  context.beginPath();
  context.moveTo(margin.left, ry(0));
  context.lineTo(margin.left + plotWidth, ry(0));
  context.stroke();

  context.beginPath();
  for (let index = 0; index < result.sampleCount; index += 1) {
    const x = px(result.timeS[index]);
    const y = ry(result.maternMeanK[index] + result.maternSdK[index]);
    if (index === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  }
  for (let index = result.sampleCount - 1; index >= 0; index -= 1) {
    context.lineTo(
      px(result.timeS[index]),
      ry(result.maternMeanK[index] - result.maternSdK[index]),
    );
  }
  context.closePath();
  context.fillStyle = discrepancyColour;
  context.globalAlpha = 0.2;
  context.fill();
  context.globalAlpha = 1;

  context.fillStyle = dim;
  for (let index = 0; index < result.sampleCount; index += 1) {
    context.beginPath();
    context.arc(px(result.timeS[index]), ry(residual[index]), 1.1, 0, Math.PI * 2);
    context.fill();
  }
  context.strokeStyle = discrepancyColour;
  context.lineWidth = 1.4;
  context.beginPath();
  for (let index = 0; index < result.sampleCount; index += 1) {
    const x = px(result.timeS[index]);
    const y = ry(result.maternMeanK[index]);
    if (index === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  }
  context.stroke();
  context.fillStyle = dim;
  context.fillText(`residual ±${extent.toFixed(2)} K`, 6, stripTop + 12);

  // Mode ladder: both estimators' time constants and their 5–95% bands on a
  // log axis, so the modal comparison lives on the plot and not only in cards.
  const ladderTop = stripTop + stripHeight + ladderGap;
  const ladderTaus = [
    ...result.dmdTauS,
    ...result.dmdTauLowS,
    ...result.dmdTauHighS,
    ...result.greyboxTauS,
    ...result.greyboxTauLowS,
    ...result.greyboxTauHighS,
  ].filter((value) => Number.isFinite(value) && value > 0);
  const domainLow = ladderTaus.length ? Math.min(...ladderTaus) * 0.8 : 10;
  const domainHigh = ladderTaus.length ? Math.max(...ladderTaus) * 1.25 : 1000;
  const mx = (tau: number) =>
    margin.left + (Math.log(tau / domainLow) / Math.log(domainHigh / domainLow)) * plotWidth;
  const rowCount = Math.min(result.dmdTauS.length, result.greyboxTauS.length);
  context.strokeStyle = hair;
  context.lineWidth = 1;
  context.strokeRect(margin.left, ladderTop, plotWidth, ladderHeight);
  context.fillStyle = dim;
  context.fillText('τ (s, log)', 6, ladderTop + 11);
  for (let index = 0; index < rowCount; index += 1) {
    const y = ladderTop + 18 + index * 16;
    context.globalAlpha = 0.18;
    context.strokeStyle = hair;
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(mx(domainLow), y);
    context.lineTo(mx(domainHigh), y);
    context.stroke();
    context.globalAlpha = 1;
    const dmdLow = result.dmdTauLowS[index];
    const dmdHigh = result.dmdTauHighS[index];
    if (Number.isFinite(dmdLow) && Number.isFinite(dmdHigh)) {
      context.strokeStyle = accent;
      context.lineWidth = 5;
      context.beginPath();
      context.moveTo(mx(dmdLow), y);
      context.lineTo(mx(dmdHigh), y);
      context.stroke();
    }
    const greyLow = result.greyboxTauLowS[index];
    const greyHigh = result.greyboxTauHighS[index];
    if (Number.isFinite(greyLow) && Number.isFinite(greyHigh)) {
      context.strokeStyle = greyboxColour;
      context.lineWidth = 3;
      context.beginPath();
      context.moveTo(mx(greyLow), y);
      context.lineTo(mx(greyHigh), y);
      context.stroke();
    }
    context.fillStyle = accent;
    context.beginPath();
    context.arc(mx(result.dmdTauS[index]), y, 3, 0, Math.PI * 2);
    context.fill();
    context.strokeStyle = greyboxColour;
    context.lineWidth = 1.5;
    context.strokeRect(mx(result.greyboxTauS[index]) - 2.5, y - 2.5, 5, 5);
    context.fillStyle = dim;
    context.fillText(`m${index + 1}`, 8, y + 3);
  }
  for (const tick of [20, 50, 100, 200, 400, 800]) {
    if (tick < domainLow || tick > domainHigh) continue;
    const x = mx(tick);
    context.strokeStyle = hair;
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(x, ladderTop + ladderHeight - 20);
    context.lineTo(x, ladderTop + ladderHeight - 16);
    context.stroke();
    context.fillText(`${tick}`, x - 8, ladderTop + ladderHeight - 5);
  }

  context.fillStyle = ink;
  context.fillText('time (s)', margin.left + plotWidth / 2 - 24, height - 6);
  context.save();
  context.translate(15, margin.top + plotHeight / 2 + 34);
  context.rotate(-Math.PI / 2);
  context.fillText('temperature (K)', 0, 0);
  context.restore();
}
