import { expect, test, type Page } from '@playwright/test';

async function disableGpuAndGl2(page: Page) {
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, 'gpu', { value: undefined, configurable: true });
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (
      this: HTMLCanvasElement,
      type: string,
      ...args: unknown[]
    ) {
      if (type === 'webgl2' || type === 'webgpu') return null;
      return (original as (...params: unknown[]) => unknown).call(this, type, ...args);
    } as typeof HTMLCanvasElement.prototype.getContext;
  });
}

test('hero renders the static diagram when WebGPU and WebGL2 are absent', async ({ page }) => {
  await disableGpuAndGl2(page);
  await page.goto('./');
  await expect(page.locator('.scene')).toHaveAttribute('data-backend', 'static');
  await expect(page.locator('.scene svg')).toBeVisible();
  await expect(page.locator('.scene-caption')).toContainText('static');
  await expect(page.locator('.value')).toContainText('1.111', { timeout: 20_000 });
  await expect(page.getByRole('contentinfo', { name: 'Compute status' })).toContainText(
    'backend static',
  );
});

test('hero uses WebGL2 when WebGPU is absent but WebGL2 is available', async ({
  page,
  browserName,
}) => {
  // Headless Firefox and WebKit on the CI runners expose no WebGL2 context, so
  // they cannot enter this branch; the static fallback is tested on all three.
  test.skip(
    browserName !== 'chromium',
    'headless Firefox/WebKit CI builds expose no WebGL2 context; WebGL2 path is covered in Chromium',
  );
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, 'gpu', { value: undefined, configurable: true });
  });
  await page.goto('./');
  await expect(page.locator('.scene')).toHaveAttribute('data-backend', 'webgl2');
  await expect(page.locator('.scene canvas')).toBeVisible();
  await expect(page.locator('.scene svg')).toHaveCount(0);
  await expect(page.locator('.value')).toContainText('1.111', { timeout: 20_000 });
  await expect(page.getByRole('contentinfo', { name: 'Compute status' })).toContainText(
    'backend webgl2',
  );
});

test('S3 runs the WASM pairwise path with WebGPU absent', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, 'gpu', { value: undefined, configurable: true });
  });
  await page.goto('evidence/');
  const run = page.getByRole('button', { name: /run svgd/i });
  await expect(run).toBeEnabled({ timeout: 30_000 });
  await run.click();
  await expect(page.getByTestId('swarm-w2')).toContainText(/sliced-W2/i, { timeout: 90_000 });
  await expect(page.getByRole('table', { name: /S3 accessible equivalent/i })).toBeVisible();
});

test('core story and published numbers stay reachable without WebGPU, WebGL2 or WASM', async ({
  page,
}) => {
  await disableGpuAndGl2(page);
  await page.route('**/wasm/**', (route) => route.abort());
  await page.goto('./');

  await expect(page.getByRole('heading', { level: 1 })).toContainText('How wide is the gap');
  await expect(page.locator('.scene')).toHaveAttribute('data-backend', 'static');
  await expect(page.locator('.scene svg')).toBeVisible();
  await expect(page.getByTestId('readout-fallback')).toBeVisible({ timeout: 20_000 });
  await expect(page.locator('.value')).toContainText('1.111');
  const rows = page.locator('.hero .readout-table tbody tr');
  await expect(rows).toHaveCount(3);
  await expect(rows.nth(0)).toContainText('250');
  await expect(rows.nth(0)).toContainText('1.123');
  await expect(rows.nth(1)).toContainText('300');
  await expect(rows.nth(1)).toContainText('1.111');
  await expect(rows.nth(2)).toContainText('350');
  await expect(rows.nth(2)).toContainText('1.097');
  await expect(page.getByText('120 / 120')).toBeVisible();
  await expect(page.getByText('0.936 · 0.998')).toBeVisible();
  await expect(page.getByRole('contentinfo', { name: 'Compute status' })).toContainText(
    'core unavailable',
  );

  await page.goto('story/');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('The line hides');
  // A non-dash receipt means the story component has hydrated its Next handler.
  await expect(page.getByTestId('receipt-data')).not.toHaveText('—', { timeout: 20_000 });
  for (let step = 0; step < 6; step += 1) {
    await page.getByRole('button', { name: 'Next' }).click();
  }
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Read the ledger');

  await page.goto('ledger/');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('evidence');
  await expect(page.getByText('Synthetic M1 observations', { exact: true })).toBeVisible();

  await page.goto('infer/');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('The posterior');
  await expect(page.getByText('Synthetic observations')).toBeVisible();
  await expect(page.getByText(/5,000/).first()).toBeVisible();
  await expect(page.getByRole('button', { name: /run m0 inference/i })).toBeEnabled();

  await page.goto('npe/');
  await expect(page.getByTestId('coverage-dial')).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId('coverage-reading')).toContainText('79.1%');
});
