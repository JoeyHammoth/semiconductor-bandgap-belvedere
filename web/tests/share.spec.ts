import { readFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';

test('the share card downloads a 1200x630 PNG named for the current reading', async ({ page }) => {
  // Registered before navigation so a late asset load cannot hide behind the export.
  const requests: string[] = [];
  page.on('request', (request) => requests.push(request.url()));

  await page.goto('./');
  await expect(page.locator('.value')).toContainText(/\d\.\d{3}/, { timeout: 20_000 });
  // Wait for the service worker to become active before the clear: on WebKit its
  // registration request lands after the load event, and it is page setup, not
  // part of the export. Everything else the page needs is already loaded.
  await page.evaluate(() =>
    Promise.race([
      Promise.resolve(document.fonts.ready),
      new Promise((resolve) => setTimeout(resolve, 10_000)),
    ]).then(() =>
      Promise.race([
        navigator.serviceWorker?.ready.then(() => undefined) ?? Promise.resolve(),
        new Promise((resolve) => setTimeout(resolve, 10_000)),
      ]),
    ),
  );
  requests.length = 0;

  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByTestId('share-card').click(),
  ]);

  const name = download.suggestedFilename();
  // CI builds know GITHUB_SHA; a local build without it falls back to "dev".
  expect(name).toMatch(/^bgo-300K-1\.\d{3}eV-(?:[0-9a-f]{7}|dev)\.png$/);

  const path = await download.path();
  expect(path).not.toBeNull();
  const bytes = readFileSync(path as string);
  expect(bytes.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
  expect(bytes.readUInt32BE(16)).toBe(1200);
  expect(bytes.readUInt32BE(20)).toBe(630);

  await expect(page.getByTestId('share-status')).toContainText('Saved');

  // The card is composed and encoded locally. WebKit can still fetch the
  // service-worker script after `ready` settles; that is page setup, not export.
  const exportRequests = requests.filter((url) => !/\/service-worker\.js$/.test(url));
  expect(exportRequests).toEqual([]);
});
