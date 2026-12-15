/** Fuzzy matching for the command palette. Pure, so it is unit-tested. */

export interface Filterable {
  label: string;
  keywords?: string;
}

/**
 * Subsequence score: every character of the query must appear in order in the
 * text. Consecutive matches score higher than scattered ones, and earlier
 * matches score slightly higher than late ones. Returns `null` for no match.
 */
export function fuzzyScore(query: string, text: string): number | null {
  const needle = query.trim().toLowerCase();
  if (needle.length === 0) return 0;
  const haystack = text.toLowerCase();
  let score = 0;
  let position = 0;
  let previous = -2;
  for (const character of needle) {
    const found = haystack.indexOf(character, position);
    if (found === -1) return null;
    score += 10;
    if (found === previous + 1) score += 6;
    score -= Math.min(found - position, 8);
    score -= Math.min(found, 24) * 0.2;
    previous = found;
    position = found + 1;
  }
  return score;
}

/** Filter and rank commands; an empty query returns the registry unchanged. */
export function filterCommands<T extends Filterable>(commands: T[], query: string): T[] {
  if (query.trim().length === 0) return commands.slice();
  return commands
    .map((item, index) => {
      const onLabel = fuzzyScore(query, item.label);
      const onAll = fuzzyScore(query, `${item.label} ${item.keywords ?? ''}`);
      const candidates = [onLabel, onAll].filter((value): value is number => value !== null);
      const score = candidates.length === 0 ? null : Math.max(...candidates);
      return { item, index, score };
    })
    .filter((entry): entry is { item: T; index: number; score: number } => entry.score !== null)
    .sort((left, right) => right.score - left.score || left.index - right.index)
    .map((entry) => entry.item);
}
