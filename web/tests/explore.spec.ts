import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

test('S5 transports the M0 particles onto M1 using the engine paths', async ({
  page,
  browserName,
}) => {
  test.skip(browserName !== 'chromium', 'one 500-particle transport is enough for CI time');
  await page.goto('explore/');
  await expect(page.getByTestId('morph')).toBeVisible({ timeout: 120_000 });

  // The W2 readout is the coupling's own cost, in pooled posterior sd.
  await expect(page.getByTestId('morph-w2')).toContainText('W2');
  await expect(page.getByTestId('morph-w2')).toContainText('pooled sd');

  // Both clouds and their summary are published, with the target model named.
  await expect(page.getByRole('table', { name: /S5 accessible equivalent/i })).toBeVisible();
  await expect(page.getByRole('columnheader', { name: 'E_g sd (meV)' })).toBeVisible();
  await expect(page.getByRole('rowheader', { name: /M0/ })).toBeVisible();
  await expect(page.getByRole('rowheader', { name: /M1/ })).toBeVisible();
  await expect(page.getByTestId('morph')).toContainText('synthetic');

  // The last frame is the end of the Rust path, not a page-side interpolation.
  const slider = page.getByTestId('morph-frame');
  await slider.evaluate((element) => {
    const input = element as HTMLInputElement;
    input.value = input.max;
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await expect(page.getByTestId('morph-progress')).toContainText('41 / 41');
});

test('S5 morph page has no serious accessibility violations', async ({ page }) => {
  await page.goto('explore/');
  await expect(page.getByTestId('morph')).toBeVisible({ timeout: 120_000 });
  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter(
      (violation) => violation.impact === 'serious' || violation.impact === 'critical',
    ),
  ).toEqual([]);
});
