/**
 * Shareable S8 game state: the reader's picks, carried in the URL hash.
 *
 * The picks are candidate indices on the engine's design grid, so a link only
 * needs the list. Everything else on the page is a deterministic function of
 * the seed and those picks; no measurement or server is involved.
 */

/** Candidates in the S8 design grid. */
export const DESIGN_CANDIDATES = 12;
/** Rounds in the reader-versus-designer game. */
export const DESIGN_ROUNDS = 5;

const KEY = 'picks';

/** `#picks=0.5.7`, or an empty string when nothing has been picked. */
export function encodeDesignPicks(picks: number[]): string {
  return picks.length ? `#${KEY}=${picks.join('.')}` : '';
}

/**
 * Read picks from a location hash. Anything malformed returns `[]`: a link
 * either restores a whole run or restores nothing, never half of one.
 */
export function decodeDesignPicks(hash: string): number[] {
  const raw = new URLSearchParams(hash.replace(/^#/, '')).get(KEY);
  if (!raw) return [];
  const tokens = raw.split('.');
  if (tokens.length > DESIGN_ROUNDS) return [];
  const picks: number[] = [];
  for (const token of tokens) {
    if (!/^\d+$/.test(token)) return [];
    const index = Number(token);
    if (index >= DESIGN_CANDIDATES || picks.includes(index)) return [];
    picks.push(index);
  }
  return picks;
}
