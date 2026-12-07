/**
 * Share card: a 1200x630 PNG composed on a fresh 2D canvas, with a QR for the
 * current view's permalink. Everything happens in the browser; the export makes
 * no network request and needs no WebGPU.
 */

import { encodeState } from '../state/permalink';
import { qrMatrix } from './qr';

export const CARD_WIDTH = 1200;
export const CARD_HEIGHT = 630;

const DISPLAY = "'Instrument Serif', ui-serif, Georgia, serif";
const UI = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif";
const MONO =
  "ui-monospace, 'SFMono-Regular', 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace";

export function shareFilename(temperature: number, gap: number, commit: string): string {
  const short = (commit.trim() || 'dev').slice(0, 7);
  return `bgo-${Math.round(temperature)}K-${gap.toFixed(3)}eV-${short}.png`;
}

/** The view this card points at: the current temperature, default model and seed. */
export function permalinkFor(temperature: number): string {
  const path = window.location.pathname.replace(/index\.html$/, '');
  const hash = encodeState({
    model: 'M0',
    dataset: null,
    temperature: Math.round(temperature),
    seed: 1,
  });
  return `${window.location.origin}${path}#${hash}`;
}

interface Tokens {
  bg: string;
  surface: string;
  ink: string;
  dim: string;
  accent: string;
}

/** Resolve the theme custom properties through a probe, so `var()` chains work. */
function readTokens(): Tokens {
  const probe = document.createElement('div');
  probe.style.cssText = 'position:fixed;left:-9999px;top:0;width:1px;height:1px';
  document.body.append(probe);
  const read = (declaration: string): string => {
    probe.style.cssText = `position:fixed;left:-9999px;top:0;width:1px;height:1px;${declaration}`;
    const style = getComputedStyle(probe);
    return declaration.startsWith('background') ? style.backgroundColor : style.color;
  };
  const tokens: Tokens = {
    bg: read('background: var(--bg)'),
    surface: read('background: var(--surface)'),
    ink: read('color: var(--ink)'),
    dim: read('color: var(--ink-dim)'),
    accent: read('color: var(--accent)'),
  };
  probe.remove();
  return tokens;
}

export interface ShareCardOptions {
  temperature: number;
  gap: number;
  model?: string;
  commit?: string;
}

/**
 * The whole card is composed and encoded locally; nothing is fetched.
 */
export async function renderShareCard(options: ShareCardOptions): Promise<Blob> {
  const { temperature, gap, model = 'Si · Varshni (1967)', commit = 'dev' } = options;
  await document.fonts.ready;

  const canvas = document.createElement('canvas');
  canvas.width = CARD_WIDTH;
  canvas.height = CARD_HEIGHT;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas unavailable');

  const tokens = readTokens();
  const url = permalinkFor(temperature);
  const short = (commit.trim() || 'dev').slice(0, 7);

  // Background: darkroom fill with a warm glow and a faint instrument grid.
  ctx.fillStyle = tokens.bg;
  ctx.fillRect(0, 0, CARD_WIDTH, CARD_HEIGHT);

  const glow = ctx.createRadialGradient(980, 120, 10, 980, 120, 760);
  glow.addColorStop(0, tokens.accent);
  glow.addColorStop(1, tokens.bg);
  ctx.globalAlpha = 0.16;
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, CARD_WIDTH, CARD_HEIGHT);
  ctx.globalAlpha = 1;

  ctx.strokeStyle = tokens.ink;
  ctx.globalAlpha = 0.06;
  ctx.lineWidth = 1;
  for (let x = 0; x < CARD_WIDTH; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, CARD_HEIGHT);
    ctx.stroke();
  }
  for (let y = 0; y < CARD_HEIGHT; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(CARD_WIDTH, y + 0.5);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  const mono = (size: number, color: string, text: string, x: number, y: number) => {
    ctx.font = `400 ${size}px ${MONO}`;
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  };

  // Aperture mark and masthead.
  ctx.fillStyle = tokens.accent;
  ctx.beginPath();
  ctx.arc(72, 72, 6, 0, Math.PI * 2);
  ctx.fill();
  mono(16, tokens.dim, 'BAND-GAP OBSERVATORY', 92, 78);

  ctx.fillStyle = tokens.ink;
  ctx.font = `400 62px ${DISPLAY}`;
  ctx.fillText('How wide is the gap,', 64, 176);
  ctx.fillText('and how sure are we?', 64, 244);

  mono(15, tokens.dim, `VARSHNI GAP AT ${Math.round(temperature)} K`, 64, 296);
  ctx.font = `400 118px ${DISPLAY}`;
  ctx.fillStyle = tokens.accent;
  const value = gap.toFixed(3);
  ctx.fillText(value, 64, 408);
  const valueWidth = ctx.measureText(value).width;
  mono(30, tokens.dim, 'eV', 64 + valueWidth + 12, 408);

  ctx.font = `400 22px ${UI}`;
  ctx.fillStyle = tokens.ink;
  ctx.fillText(`${model} parameters`, 64, 458);

  mono(16, tokens.dim, 'Synthetic reference — no measured data', 64, 494);

  ctx.strokeStyle = tokens.ink;
  ctx.globalAlpha = 0.12;
  ctx.beginPath();
  ctx.moveTo(64, 544.5);
  ctx.lineTo(CARD_WIDTH - 64, 544.5);
  ctx.stroke();
  ctx.globalAlpha = 1;

  mono(14, tokens.dim, `commit ${short} · same view, same reading`, 64, 580);

  // QR column: dark modules on a warm white field, four modules of quiet zone.
  const box = { x: 880, y: 96, size: 256 };
  ctx.fillStyle = '#f6f3ea';
  ctx.beginPath();
  ctx.roundRect(box.x, box.y, box.size, box.size, 10);
  ctx.fill();

  const modules = qrMatrix(url);
  const quiet = 4;
  const total = modules.length + quiet * 2;
  // Integer modules keep every cell the same size; fractional cells would
  // round unevenly and could break a scanner.
  const cell = Math.floor(box.size / total);
  const offset = (box.size - cell * total) / 2;
  ctx.fillStyle = '#14161a';
  for (let row = 0; row < modules.length; row += 1) {
    for (let column = 0; column < modules.length; column += 1) {
      if (!modules[row][column]) continue;
      ctx.fillRect(
        box.x + offset + (column + quiet) * cell,
        box.y + offset + (row + quiet) * cell,
        cell,
        cell,
      );
    }
  }

  mono(15, tokens.dim, 'SCAN TO OPEN THIS VIEW', box.x, box.y + box.size + 34);
  mono(13, tokens.dim, 'no server · synthetic only', box.x, box.y + box.size + 58);

  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('Could not encode the card'));
    }, 'image/png');
  });
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
