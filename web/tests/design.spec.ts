import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

test('S8 draws the engine EIG terrain and plays the designer game', async ({
  page,
  browserName,
}) => {
  test.skip(browserName !== 'chromium', 'one WASM EIG grid is enough for CI time');
  await page.goto('design/');
  await expect(page.getByTestId('design-terrain')).toBeVisible({ timeout: 60_000 });
  await expect(page.getByTestId('design-recommended')).toContainText('280 K');
  await expect(page.getByTestId('design-eig')).toContainText('400 K');
  await expect(page.getByTestId('design-criterion')).toContainText('D-optimal maximises');
  await expect(page.getByRole('table', { name: /S8 accessible equivalent/i })).toBeVisible();
  await expect(page.getByRole('columnheader', { name: 'EIG (bits)' })).toBeVisible();
  await expect(page.getByRole('columnheader', { name: 'EIG 1σ (bits)' })).toBeVisible();
  await expect(page.getByRole('columnheader', { name: 'D-optimal ln det' })).toBeVisible();

  // Candidate 8 is 280 K at 1.0 mA, the D-optimal pick on this grid.
  await page.getByTestId('design-pick-8').click();
  await expect(page.getByTestId('design-verdict')).toContainText('You matched the designer');
  await expect(page.getByTestId('design-race-table')).toBeVisible();
  await expect(page.getByTestId('design-race-table')).toContainText('yes');
  await expect(page.getByTestId('design-progress')).toContainText('1 / 5');

  await page.getByRole('button', { name: 'Replay' }).click();
  await expect(page.getByTestId('design-verdict')).toContainText('Pick a point');
});

test('S8 design page has no serious accessibility violations', async ({ page }) => {
  await page.goto('design/');
  await expect(page.getByTestId('design-terrain')).toBeVisible({ timeout: 60_000 });
  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter(
      (violation) => violation.impact === 'serious' || violation.impact === 'critical',
    ),
  ).toEqual([]);
});
