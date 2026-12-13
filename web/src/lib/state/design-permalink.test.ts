import { describe, expect, it } from 'vitest';
import { decodeDesignPicks, encodeDesignPicks } from './design-permalink';

describe('S8 design permalink', () => {
  it('round-trips a run', () => {
    expect(decodeDesignPicks(encodeDesignPicks([0, 5, 11]))).toEqual([0, 5, 11]);
  });

  it('leaves an empty run out of the URL', () => {
    expect(encodeDesignPicks([])).toBe('');
    expect(decodeDesignPicks('')).toEqual([]);
  });

  it('refuses a hash that is not a whole valid run', () => {
    expect(decodeDesignPicks('#picks=0.0')).toEqual([]);
    expect(decodeDesignPicks('#picks=0.12')).toEqual([]);
    expect(decodeDesignPicks('#picks=0.-1')).toEqual([]);
    expect(decodeDesignPicks('#picks=0.x')).toEqual([]);
    expect(decodeDesignPicks('#picks=0.1.2.3.4.5')).toEqual([]);
    expect(decodeDesignPicks('#other=0')).toEqual([]);
  });
});
