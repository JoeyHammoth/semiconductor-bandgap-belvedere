// Renders web/static/og.png (exactly 1200 x 630) from the built app at a
// pinned state: the landing page's default 300 K reading, darkroom theme and
// prefers-reduced-motion (so the hero is the static SVG, not a live canvas).
//
// Run from web/ after `npm run build`:
//   node scripts/og-image.mjs            # write web/static/og.png
//   node scripts/og-image.mjs --check    # verify the committed PNG and the built meta tags
//
// The state, layout, fonts and dimensions are fixed. Bytes may still differ
// between operating systems because Chromium rasterises fonts per platform;
// CI therefore checks the committed file, its dimensions and the emitted tags
// instead of a byte hash, and fails when the image or a tag is missing.
import { chromium } from '@playwright/test';
import { createServer } from 'node:http';
import { existsSync, readFileSync } from 'node:fs';
import { writeFile } from 'node:fs/promises';
import { dirname, extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const webDir = resolve(here, '..');
const buildDir = join(webDir, 'build');
const staticPng = join(webDir, 'static', 'og.png');
const builtPng = join(buildDir, 'og.png');
const basePath = (process.env.BASE_PATH ?? '').replace(/\/+$/, '');
const WIDTH = 1200;
const HEIGHT = 630;
const ORIGIN = 'https://joeyhammoth.github.io';

function fail(message) {
  console.error(`og-image: ${message}`);
  process.exit(1);
}

function pngSize(bytes) {
  const signature = bytes.subarray(0, 8).toString('hex');
  if (bytes.length < 24 || signature !== '89504e470d0a1a0a') {
    throw new Error('not a PNG file');
  }
  return { width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20) };
}

function check() {
  if (!existsSync(staticPng)) fail('web/static/og.png is missing; run npm run og:image');
  let size;
  try {
    size = pngSize(readFileSync(staticPng));
  } catch (error) {
    fail(`web/static/og.png is invalid: ${error.message}`);
  }
  if (size.width !== WIDTH || size.height !== HEIGHT) {
    fail(`web/static/og.png is ${size.width} x ${size.height}, expected ${WIDTH} x ${HEIGHT}`);
  }
  if (!existsSync(buildDir)) {
    console.log(
      `og-image: committed PNG is ${WIDTH} x ${HEIGHT}; web/build not present, tags not checked`,
    );
    return;
  }
  if (!existsSync(builtPng)) fail('build/og.png is missing from the built site');
  const committed = readFileSync(staticPng);
  const built = readFileSync(builtPng);
  if (!committed.equals(built)) fail('build/og.png differs from web/static/og.png');
  const expectedUrl = `${ORIGIN}${basePath}/og.png`;
  const needles = [
    `property="og:image"`,
    `content="${expectedUrl}"`,
    `property="og:image:width" content="${WIDTH}"`,
    `property="og:image:height" content="${HEIGHT}"`,
    `name="twitter:card" content="summary_large_image"`,
  ];
  for (const page of ['index.html', join('infer', 'index.html')]) {
    const path = join(buildDir, page);
    if (!existsSync(path)) continue;
    const html = readFileSync(path, 'utf8');
    for (const needle of needles) {
      if (!html.includes(needle)) fail(`built ${page} is missing ${needle}`);
    }
  }
  console.log(
    `og-image: ok, ${WIDTH} x ${HEIGHT}, ${Math.round(committed.length / 1024)} KB, tags resolve to ${expectedUrl}`,
  );
}

async function render() {
  if (!existsSync(join(buildDir, 'index.html'))) {
    fail('web/build is missing; run npm run build first');
  }
  const server = createServer((request, response) => {
    let pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
    if (basePath) {
      if (!pathname.startsWith(basePath)) {
        response.writeHead(404);
        response.end('not found');
        return;
      }
      pathname = pathname.slice(basePath.length) || '/';
    }
    if (pathname.endsWith('/')) pathname += 'index.html';
    const file = normalize(join(buildDir, pathname));
    if (!file.startsWith(buildDir) || !existsSync(file)) {
      response.writeHead(404);
      response.end('not found');
      return;
    }
    const types = {
      '.html': 'text/html; charset=utf-8',
      '.js': 'text/javascript; charset=utf-8',
      '.mjs': 'text/javascript; charset=utf-8',
      '.css': 'text/css; charset=utf-8',
      '.wasm': 'application/wasm',
      '.json': 'application/json',
      '.svg': 'image/svg+xml',
      '.png': 'image/png',
      '.woff2': 'font/woff2',
    };
    response.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream' });
    response.end(readFileSync(file));
  });
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  const port = server.address().port;
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({
      viewport: { width: WIDTH, height: HEIGHT },
      deviceScaleFactor: 1,
      reducedMotion: 'reduce',
    });
    const page = await context.newPage();
    await page.goto(`http://127.0.0.1:${port}${basePath}/`, { waitUntil: 'networkidle' });
    // Pinned state: default 300 K readout from the Rust/WASM core.
    await page.waitForFunction(
      () => document.querySelector('.value')?.textContent?.includes('1.111'),
      null,
      { timeout: 30_000 },
    );
    await page.evaluate(() => document.fonts.ready);
    await page.addStyleTag({
      content: `
        footer[aria-label="Compute status"], .hero .scene, .hero .readout-table { display: none !important; }
        main { padding-top: 1rem !important; }
        .hero h1 { font-size: clamp(2.4rem, 4.2vw, 3.4rem) !important; margin: 0.2rem 0 0.5rem !important; }
        .hero .lede { font-size: 0.92rem !important; }
        .readout { margin: 0.7rem 0 0 !important; padding: 0.9rem 1.3rem !important; }
        .value { font-size: clamp(2.6rem, 5.4vw, 3.8rem) !important; }
        .readout p { margin-bottom: 0.4rem !important; }
      `,
    });
    await page.waitForTimeout(250);
    const png = await page.screenshot({ type: 'png' });
    await writeFile(staticPng, png);
    console.log(
      `og-image: wrote ${staticPng} (${WIDTH} x ${HEIGHT}, ${Math.round(png.length / 1024)} KB)`,
    );
  } finally {
    await browser.close();
    server.close();
  }
}

if (process.argv[2] === '--check') {
  check();
} else {
  await render();
}
