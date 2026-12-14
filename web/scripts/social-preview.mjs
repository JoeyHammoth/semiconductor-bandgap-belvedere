// Renders docs/assets/social-preview.png (1280 x 640) from the committed
// screenshot, so the repository's social card is reproducible instead of a
// one-off export. GitHub exposes no API for the upload itself: after this runs,
// upload the PNG at Settings -> General -> Social preview.
//
// Run from web/: node scripts/social-preview.mjs
import { chromium } from '@playwright/test';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const shot = resolve(here, '../../docs/assets/infer.png');
const out = resolve(here, '../../docs/assets/social-preview.png');

const image = await readFile(shot);
const src = `data:image/png;base64,${image.toString('base64')}`;

// Tokens from web/src/lib/ui/tokens.css, darkroom palette: the card must look
// like the site it links to.
const html = `<!doctype html>
<html><head><meta charset="utf-8"><style>
  @page { margin: 0 }
  * { box-sizing: border-box; margin: 0 }
  body {
    width: 1280px; height: 640px; display: grid; grid-template-columns: 1fr 1fr;
    gap: 40px; align-items: center; padding: 56px 56px 56px 64px;
    background: radial-gradient(70% 90% at 12% 8%, #2a2118 0%, #12100e 45%, #0b0a09 100%);
    color: #f4efe6; font-family: 'Segoe UI', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .eyebrow {
    font-family: Consolas, ui-monospace, monospace; font-size: 15px; letter-spacing: 0.16em;
    text-transform: uppercase; color: #c9b08a; margin-bottom: 22px; max-width: none;
  }
  h1 {
    font-family: Georgia, 'Times New Roman', serif; font-weight: 400;
    font-size: 72px; line-height: 1.02; letter-spacing: -0.02em; margin-bottom: 22px;
  }
  h1 em { font-style: normal; color: #f0b871 }
  p { font-size: 26px; line-height: 1.35; color: #c9c2b6; max-width: 24ch }
  .foot {
    margin-top: 34px; font-family: Consolas, ui-monospace, monospace; font-size: 17px;
    color: #938b7e; letter-spacing: 0.02em;
  }
  .shot {
    height: 100%; border: 1px solid #3a352d; border-radius: 14px; overflow: hidden;
    box-shadow: 0 30px 80px -30px #000, 0 0 0 1px #1c1a16 inset;
  }
  .shot img { width: 100%; height: 100%; object-fit: cover; object-position: top left; display: block }
</style></head>
<body>
  <div>
    <p class="eyebrow">Diode thermometry / PHYC30021</p>
    <h1>How wide is the gap, and how <em>sure</em> are we?</h1>
    <p>A static instrument that interrogates one imperfect measurement, and shows what the data cannot tell us.</p>
    <p class="foot">joeyhammoth.github.io/semiconductor-bandgap-belvedere</p>
  </div>
  <div class="shot"><img src="${src}" alt=""></div>
</body></html>`;

const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1280, height: 640 },
  deviceScaleFactor: 1,
});
await page.setContent(html, { waitUntil: 'load' });
const png = await page.screenshot({ type: 'png' });
await browser.close();

await mkdir(dirname(out), { recursive: true });
await writeFile(out, png);
console.log(`social preview: ${out} (1280 x 640, ${Math.round(png.length / 1024)} KB)`);
