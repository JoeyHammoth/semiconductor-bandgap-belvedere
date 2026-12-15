import AxeBuilder from '@axe-core/playwright';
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

async function setTemperature(page: Page, value: number) {
  await page.getByTestId('temperature-slider').evaluate((element, next) => {
    const input = element as HTMLInputElement;
    input.value = String(next);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  }, value);
  await expect(page.getByTestId('colour-table')).toContainText(`${value} K`);
}

test('S7 runs EPM, marks silicon infrared and matches its accessible tables', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, 'gpu', { value: undefined, configurable: true });
  });
  await page.goto('colour/');
  await expect(page.getByTestId('epm-path')).toContainText('wasm', { timeout: 50_000 });
  await expect(page.getByTestId('band-ribbons')).toBeVisible();
  await expect(page.getByTestId('dos-plot')).toBeVisible();
  await expect(page.getByTestId('lattice')).toBeVisible();
  await expect(page.getByTestId('infrared-badge')).toContainText('Infrared, invisible');
  await expect(page.getByTestId('cie-infrared-marker')).toBeVisible();
  await expect(page.getByTestId('cie-reference-point')).toBeVisible();
  await expect(page.getByTestId('band-edge-table')).toContainText(/0\.82\d/);
  await expect(page.getByTestId('band-edge-table')).toContainText('Si');
  await expect(page.getByTestId('colour-table')).toContainText('no — infrared, false colour');
  await expect(page.getByTestId('colour-table')).toContainText('Visible reference (illustrative)');
  await expect(page.getByTestId('colour-summary')).toContainText('Si EPM');
  await expect(page.getByTestId('band-point-table')).toContainText('41');
  const dosRows = await page.getByTestId('dos-point-table').locator('tbody tr').count();
  expect(dosRows).toBeGreaterThan(60);
  await expect(page.getByTestId('gap-comparison-verdict')).not.toBeEmpty();
  await expect(page.getByTestId('ni-link-label')).toContainText('illustrative, not derived');

  const referenceBefore = await page.getByTestId('cie-reference-point').getAttribute('cx');
  await setTemperature(page, 400);
  await expect(page.getByTestId('cie-reference-point')).not.toHaveAttribute(
    'cx',
    referenceBefore ?? '',
  );

  await page.getByTestId('material-ge').click();
  await expect(page.getByTestId('colour-summary')).toContainText('Ge EPM', { timeout: 50_000 });
  await expect(page.getByTestId('band-edge-table')).toContainText(/0\.95\d/);
  await expect(page.getByTestId('infrared-badge')).toBeVisible();

  const results = await new AxeBuilder({ page }).analyze();
  const serious = results.violations.filter(
    (violation) => violation.impact === 'serious' || violation.impact === 'critical',
  );
  expect(serious).toEqual([]);
});

test('S7 takes the reduced WASM path on a constrained device', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, 'gpu', { value: undefined, configurable: true });
    Object.defineProperty(navigator, 'hardwareConcurrency', { get: () => 1, configurable: true });
  });
  await page.goto('colour/');
  await expect(page.getByTestId('epm-path')).toContainText('wasm reduced', { timeout: 50_000 });
  await expect(page.getByTestId('colour-summary')).toContainText('51 plane waves');
  await expect(page.getByTestId('band-edge-table')).toContainText(/0\.82\d/);
  await expect(page.getByTestId('dos-summary-table')).toContainText('4³');
  await expect(page.getByText(/fewer k-points/)).toBeVisible();
});

test('S7 falls back to the precomputed EPM table when WASM cannot load', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, 'gpu', { value: undefined, configurable: true });
  });
  await page.route('**/wasm/**', (route) => route.abort());
  await page.goto('colour/');
  await expect(page.getByTestId('epm-path')).toContainText('precomputed', { timeout: 25_000 });
  await expect(page.getByTestId('band-ribbons')).toBeVisible();
  await expect(page.getByTestId('dos-plot')).toBeVisible();
  await expect(page.getByTestId('colour-summary')).toContainText('Si EPM');
  await expect(page.getByTestId('band-edge-table')).toContainText(/0\.82\d/);
  await expect(page.getByTestId('infrared-badge')).toBeVisible();
  await expect(page.getByText(/precomputed/).first()).toBeVisible();
  await expect(page.getByTestId('gap-comparison-verdict')).not.toBeEmpty();
  await expect(page.getByTestId('temperature-slider')).toHaveValue('300');

  const gapBefore = await page
    .getByTestId('colour-table')
    .locator('tbody tr')
    .first()
    .locator('td')
    .first()
    .textContent();
  await setTemperature(page, 400);
  const gapAfter = await page
    .getByTestId('colour-table')
    .locator('tbody tr')
    .first()
    .locator('td')
    .first()
    .textContent();
  expect(Number(gapAfter)).toBeLessThan(Number(gapBefore));
});

test('S7 uses the SVG lattice and a static lamp under reduced motion without GPU or WASM', async ({
  page,
}) => {
  await disableGpuAndGl2(page);
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.route('**/wasm/**', (route) => route.abort());
  await page.goto('colour/');
  await expect(page.getByTestId('lattice')).toHaveAttribute('data-renderer', 'svg', {
    timeout: 25_000,
  });
  await expect(page.getByTestId('lattice').locator('svg')).toBeVisible();
  await expect(page.getByTestId('epm-path')).toContainText('precomputed');
  await expect(page.getByTestId('led-lamp')).not.toHaveClass(/pulse/);
  await expect(page.getByTestId('band-ribbons')).toBeVisible();
  await expect(page.getByTestId('dos-plot')).toBeVisible();
});

test('S7 uses WebGL2 for the lattice when WebGPU is absent', async ({ page, browserName }) => {
  // Headless Firefox and WebKit on the CI runners expose no WebGL2 context, so
  // they cannot enter this branch; the SVG fallback is tested on all three.
  test.skip(
    browserName !== 'chromium',
    'headless Firefox/WebKit CI builds expose no WebGL2 context; WebGL2 path is covered in Chromium',
  );
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, 'gpu', { value: undefined, configurable: true });
  });
  await page.route('**/wasm/**', (route) => route.abort());
  await page.goto('colour/');
  await expect(page.getByTestId('lattice')).toHaveAttribute('data-renderer', 'webgl2', {
    timeout: 25_000,
  });
  await expect(page.getByTestId('lattice').locator('canvas')).toBeVisible();
  await expect(page.getByTestId('lattice').locator('svg')).toHaveCount(0);
  await expect(page.getByTestId('renderer-chip')).toContainText('webgl2');
});

test('S7 falls back from a null WebGPU adapter without claiming WebGPU', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(Navigator, 'gpu', {
      configurable: true,
      value: {
        requestAdapter: () => Promise.resolve(null),
        getPreferredCanvasFormat: () => 'bgra8unorm',
      },
    });
  });
  await page.route('**/wasm/**', (route) => route.abort());
  await page.goto('colour/');
  await expect(page.getByTestId('epm-path')).toContainText('precomputed', { timeout: 25_000 });
  await expect(page.getByTestId('lattice')).toHaveAttribute('data-renderer', /^(webgl2|svg)$/, {
    timeout: 25_000,
  });
  await expect(page.getByTestId('renderer-chip')).not.toContainText('webgpu');
});
