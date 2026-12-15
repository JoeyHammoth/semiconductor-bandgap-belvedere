/**
 * One registry for the command palette.
 *
 * Routes come from the filesystem through `import.meta.glob`, so adding a new
 * `+page.svelte` adds it to the palette without a second list to maintain.
 * `ROUTE_COPY` only adds a label and hint to known routes; unknown routes fall
 * back to their path.
 */
import { goto } from '$app/navigation';
import { resolve } from '$app/paths';
import { copyPermalink } from '../state/permalink';
import { startTour } from './tour';

// `resolve` is typed against the routes that exist at compile time; the
// palette passes paths discovered at build time from the same route folder.
const resolvePath = resolve as unknown as (path: string) => string;

export type CommandKind = 'route' | 'action';

export interface Command {
  id: string;
  label: string;
  hint: string;
  kind: CommandKind;
  keywords: string;
  run: () => void | Promise<void>;
}

const pages = import.meta.glob('/src/routes/**/+page.svelte');

const ROUTE_COPY: Record<string, { label: string; hint: string }> = {
  '': { label: 'Home — The Gap', hint: 'Landing page and hero readout' },
  infer: { label: 'Infer — The Noisy Line', hint: 'M0 posterior, diagnostics and predictive band' },
  evidence: {
    label: 'Evidence — Shrinking Light, Swarm, Sloppiness',
    hint: 'Nested sampling, SVGD and the Fisher ellipsoid',
  },
  ledger: { label: 'Evidence Ledger', hint: 'Evidence, Bayes factors, LOO and verdict' },
  npe: { label: 'Instant posterior', hint: 'Frozen flow, calibration and coverage dial' },
  thermal: { label: 'Thermal Twin', hint: 'UKF/RTS, Matérn discrepancy, DMDc and control race' },
  colour: { label: 'Crystal to Colour', hint: 'EPM bands, DOS, infrared badge and CIE diagram' },
  design: { label: 'Next Measurement', hint: 'EIG terrain and the designer game' },
  explore: { label: 'Morph', hint: 'Posterior transport from M0 to M1' },
  story: { label: 'Guided story', hint: 'Caption steps through the instrument' },
};

function routePath(file: string): string {
  return file
    .replace(/^\/src\/routes\//, '')
    .replace(/\+page\.svelte$/, '')
    .replace(/\/$/, '');
}

function humanise(path: string): string {
  const segment = path.split('/').pop() ?? path;
  return segment.replace(/[-_]/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function sortRoutes(paths: string[]): string[] {
  return paths.sort((left, right) => {
    if (left === right) return 0;
    if (left === '') return -1;
    if (right === '') return 1;
    return left.localeCompare(right);
  });
}

/** Reuse the landing page's share-card control from anywhere in the app. */
async function exportShareCard(): Promise<void> {
  await goto(resolvePath('/'));
  for (let attempt = 0; attempt < 120; attempt += 1) {
    const button = document.querySelector<HTMLButtonElement>('[data-testid="share-card"]');
    if (button && !button.disabled) {
      button.click();
      return;
    }
    await new Promise((done) => setTimeout(done, 100));
  }
}

export function buildCommands(): Command[] {
  const routes = sortRoutes(Object.keys(pages).map(routePath)).map((path): Command => {
    const copy = ROUTE_COPY[path];
    const label = copy?.label ?? (path === '' ? 'Home' : humanise(path));
    const hint = copy?.hint ?? 'Route';
    return {
      id: `route:${path === '' ? 'home' : path}`,
      label,
      hint,
      kind: 'route',
      keywords: `${path} ${hint}`,
      run: () => {
        void goto(resolvePath(path === '' ? '/' : `/${path}/`));
      },
    };
  });
  const actions: Command[] = [
    {
      id: 'action:tour',
      label: 'Start the guided tour',
      hint: 'About 90 seconds, keyboard operable',
      kind: 'action',
      keywords: 'tour walkthrough story',
      run: () => startTour(),
    },
    {
      id: 'action:share-card',
      label: 'Download the share card',
      hint: 'Opens the home readout and exports its PNG with a QR permalink',
      kind: 'action',
      keywords: 'share card png download export',
      run: exportShareCard,
    },
    {
      id: 'action:permalink',
      label: 'Copy the current permalink',
      hint: 'Copies the address of this view to the clipboard',
      kind: 'action',
      keywords: 'copy link url permalink clipboard',
      run: copyPermalink,
    },
  ];
  return [...routes, ...actions];
}
