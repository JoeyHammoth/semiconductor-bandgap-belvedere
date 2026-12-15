import { describe, expect, it } from 'vitest';
import { filterCommands, fuzzyScore } from './command-filter';

const commands = [
  { label: 'Thermal Twin', keywords: 'sensor lag S6' },
  { label: 'Infer — The Noisy Line', keywords: 'posterior S1' },
  { label: 'Instant posterior', keywords: 'npe flow coverage' },
  { label: 'Start the guided tour', keywords: 'tour walkthrough' },
];

describe('fuzzyScore', () => {
  it('matches a subsequence and rejects a missing character', () => {
    expect(fuzzyScore('thm', 'Thermal Twin')).not.toBeNull();
    expect(fuzzyScore('zzz', 'Thermal Twin')).toBeNull();
    expect(fuzzyScore('', 'anything')).toBe(0);
  });

  it('prefers a contiguous match to a scattered one', () => {
    const contiguous = fuzzyScore('ther', 'Thermal Twin') ?? -Infinity;
    const scattered = fuzzyScore('ther', 'The error is here') ?? -Infinity;
    expect(contiguous).toBeGreaterThan(scattered);
  });
});

describe('filterCommands', () => {
  it('returns the registry unchanged for an empty query', () => {
    expect(filterCommands(commands, '')).toEqual(commands);
    expect(filterCommands(commands, '   ')).toEqual(commands);
  });

  it('finds routes by label and by keyword', () => {
    expect(filterCommands(commands, 'thermal')[0].label).toBe('Thermal Twin');
    expect(filterCommands(commands, 's1')[0].label).toBe('Infer — The Noisy Line');
    expect(filterCommands(commands, 'npe')[0].label).toBe('Instant posterior');
  });

  it('ranks a label prefix above an interior match and drops non-matches', () => {
    const result = filterCommands(commands, 'in');
    expect(result[0].label).toBe('Infer — The Noisy Line');
    expect(result.map((entry) => entry.label)).not.toContain('Start the guided tour');
    expect(filterCommands(commands, 'zzzz')).toEqual([]);
  });
});
