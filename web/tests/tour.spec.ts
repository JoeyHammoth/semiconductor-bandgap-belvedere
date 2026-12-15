import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

test('the guided tour advances, pauses and exits from the keyboard', async ({ page }) => {
  await page.goto('./?tour=1');
  const tour = page.getByTestId('tour');
  await expect(tour).toBeVisible();
  await expect(page.getByTestId('tour-caption')).toContainText('One diode');
  await expect(page.getByTestId('tour-progress')).toHaveAttribute('aria-valuemax', '90');

  await page.keyboard.press('ArrowRight');
  await expect(page).toHaveURL(/story\/$/, { timeout: 15_000 });
  await expect(page.getByTestId('tour-heading')).toHaveText('The story');

  await page.getByTestId('tour-pause').click();
  const frozen = await page.getByTestId('tour-progress').getAttribute('aria-valuenow');
  await page.waitForTimeout(1200);
  await expect(page.getByTestId('tour-progress')).toHaveAttribute('aria-valuenow', frozen ?? '0');
  await expect(page.getByTestId('tour-pause')).toHaveText('Resume');

  await page.getByTestId('tour-previous').click();
  await expect(page.getByTestId('tour-heading')).toHaveText('The Gap', { timeout: 15_000 });

  await page.keyboard.press('Escape');
  await expect(tour).toBeHidden();
});

test('the status-bar launcher starts the tour once the page has hydrated', async ({ page }) => {
  await page.goto('./');
  // The receipts file is fetched on mount, so a non-dash value means the
  // status bar (and the tour controller) are hydrated and listening.
  await expect(page.getByTestId('receipt-data')).not.toHaveText('—', { timeout: 15_000 });
  const start = page.getByTestId('tour-start');
  await expect(start).toBeVisible();
  await start.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByTestId('tour')).toBeVisible();
  await expect(page.getByTestId('tour-caption')).toContainText('One diode');
});

test('the tour keeps its captions and controls under reduced motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('./?tour=1');
  await expect(page.getByTestId('tour-caption')).toBeVisible();
  await expect(page.getByTestId('tour-previous')).toBeVisible();
  await expect(page.getByTestId('tour-pause')).toBeVisible();
  await expect(page.getByTestId('tour-next')).toBeVisible();
});

test('the tour has no serious accessibility violations', async ({ page }) => {
  await page.goto('./?tour=1');
  await expect(page.getByTestId('tour')).toBeVisible({ timeout: 15_000 });
  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter(
      (violation) => violation.impact === 'serious' || violation.impact === 'critical',
    ),
  ).toEqual([]);
});
