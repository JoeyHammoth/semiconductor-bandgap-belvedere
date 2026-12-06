import { describe, expect, it } from 'vitest';
import { shareFilename } from './card';
import { qrMatrix } from './qr';

describe('shareFilename', () => {
  it('names the file for the reading and the commit', () => {
    expect(shareFilename(300, 1.1108, 'abcdef1234567')).toBe('bgo-300K-1.111eV-abcdef1.png');
  });

  it('rounds the temperature and keeps a short commit', () => {
    expect(shareFilename(349.6, 1.05, 'dev')).toBe('bgo-350K-1.050eV-dev.png');
  });
});

describe('qrMatrix', () => {
  it('returns a square matrix with finder patterns in three corners', () => {
    const modules = qrMatrix('https://example.com/#c2FtcGxl');
    expect(modules.length).toBeGreaterThanOrEqual(21);
    expect(modules.every((row) => row.length === modules.length)).toBe(true);
    expect(modules[0][0]).toBe(true);
    expect(modules[0][6]).toBe(true);
    expect(modules[6][0]).toBe(true);
    expect(modules[0][modules.length - 1]).toBe(true);
  });
});
