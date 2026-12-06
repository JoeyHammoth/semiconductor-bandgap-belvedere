/** QR encoding, kept separate from the drawing code. */

import { encode } from 'uqr';

/** Boolean module matrix, row-major, with no quiet zone (the card adds one). */
export function qrMatrix(value: string): boolean[][] {
  return encode(value, { ecc: 'M', border: 0 }).data;
}
