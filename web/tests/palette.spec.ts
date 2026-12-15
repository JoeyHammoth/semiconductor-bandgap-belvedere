import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

test('command palette opens, filters, announces the active option and navigates', async ({
  page,
}) => {
  await page.goto('./');
  // The receipts file is fetched on mount, so a non-dash value means the
  // layout and the palette listener have hydrated.
  await expect(page.getByTestId('receipt-data')).not.toHaveText('—', { timeout: 20_000 });

  await page.keyboard.press('Control+k');
  const palette = page.getByTestId('command-palette');
  await expect(palette).toBeVisible();
  const input = page.getByTestId('command-input');
  await expect(input).toBeFocused();
  await expect(input).toHaveAttribute('role', 'combobox');
  await expect(input).toHaveAttribute('aria-controls', 'command-list');

  // Every route is in the list without a second hard-coded table.
  await expect(page.getByRole('option', { name: /Thermal Twin/i })).toBeVisible();
  await expect(page.getByRole('option', { name: /Instant posterior/i })).toBeVisible();
  await expect(page.getByRole('option', { name: /Start the guided tour/i })).toBeVisible();

  await input.fill('thermal');
  const active = page.locator('#command-option-0');
  await expect(active).toHaveAttribute('role', 'option');
  await expect(active).toHaveAttribute('aria-selected', 'true');
  await expect(active).toContainText('Thermal Twin');
  await expect(input).toHaveAttribute('aria-activedescendant', 'command-option-0');

  await page.keyboard.press('Tab');
  await expect(input).toBeFocused();

  await page.keyboard.press('Enter');
  await expect(palette).toBeHidden();
  await expect(page).toHaveURL(/thermal\/$/, { timeout: 15_000 });
  await expect(page.getByRole('heading', { level: 1 })).toContainText('sensor lags');
});

test('command palette closes with Escape, restores focus and runs the tour action', async ({
  page,
}) => {
  await page.goto('story/');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('line');
  // A non-dash receipt means the layout has hydrated and the palette listener is attached.
  await expect(page.getByTestId('receipt-data')).not.toHaveText('—', { timeout: 20_000 });
  const headerLink = page.getByRole('link', { name: 'Exit story' });
  await headerLink.focus();

  await page.keyboard.press('Control+k');
  const palette = page.getByTestId('command-palette');
  await expect(palette).toBeVisible();
  const input = page.getByTestId('command-input');
  await input.fill('tour');
  await expect(page.locator('#command-option-0')).toContainText('Start the guided tour');
  await page.keyboard.press('Escape');
  await expect(palette).toBeHidden();
  await expect(headerLink).toBeFocused();

  await page.keyboard.press('Control+k');
  await input.fill('tour');
  await page.keyboard.press('Enter');
  await expect(page.getByTestId('tour')).toBeVisible();
  await expect(palette).toBeHidden();
  await expect(page.getByTestId('tour-caption')).toContainText('lab protocol');
});

test('command palette hides its animation under reduced motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('story/');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('line');
  await expect(page.getByTestId('receipt-data')).not.toHaveText('—', { timeout: 20_000 });
  await page.keyboard.press('Control+k');
  await expect(page.getByTestId('command-palette')).toBeVisible();
  const animation = await page
    .getByTestId('command-palette')
    .evaluate((element) => getComputedStyle(element).animationName);
  expect(animation).toBe('none');
});

test('command palette has no serious accessibility violations', async ({ page }) => {
  await page.goto('story/');
  await expect(page.getByRole('heading', { level: 1 })).toContainText('line');
  await expect(page.getByTestId('receipt-data')).not.toHaveText('—', { timeout: 20_000 });
  await page.keyboard.press('Control+k');
  await expect(page.getByTestId('command-palette')).toBeVisible();
  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter(
      (violation) => violation.impact === 'serious' || violation.impact === 'critical',
    ),
  ).toEqual([]);
});
