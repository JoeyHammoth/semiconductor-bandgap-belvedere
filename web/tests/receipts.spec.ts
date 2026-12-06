import { expect, test } from '@playwright/test';

for (const route of ['', 'infer/', 'evidence/', 'thermal/', 'story/']) {
  test(`the Receipts footer publishes build facts on /${route}`, async ({ page }) => {
    await page.goto(route);
    const receipts = page.getByTestId('receipts');
    await expect(receipts).toBeVisible();
    await expect(page.getByTestId('receipt-data')).toHaveText(/synthetic only/, {
      timeout: 15_000,
    });
    await expect(page.getByTestId('receipt-tests')).not.toHaveText('—');
    await expect(page.getByTestId('receipt-bundle')).toHaveText(/[1-9]\d*\.\d KB gzip/);
    await expect(page.getByTestId('receipt-sbc')).toHaveText(/\d\.\d{3}, \d\.\d{3}/);
  });
}
