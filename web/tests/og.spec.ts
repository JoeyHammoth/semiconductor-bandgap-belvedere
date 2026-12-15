import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, test } from '@playwright/test';

test('Open Graph image and tags resolve under the site base path', async ({ page }) => {
  await page.goto('./');
  const image = page.locator('meta[property="og:image"]');
  await expect(image).toHaveCount(1);
  const content = (await image.getAttribute('content')) ?? '';
  const parsed = new URL(content);
  expect(parsed.origin).toBe('https://joeyhammoth.github.io');
  // The absolute URL must follow the configured base path, not a root-relative path.
  expect(parsed.pathname).toBe(new URL('./og.png', page.url()).pathname);
  await expect(page.locator('meta[property="og:image:width"]')).toHaveAttribute('content', '1200');
  await expect(page.locator('meta[property="og:image:height"]')).toHaveAttribute('content', '630');
  await expect(page.locator('meta[name="twitter:card"]')).toHaveAttribute(
    'content',
    'summary_large_image',
  );

  const response = await page.request.get('og.png');
  expect(response.ok()).toBe(true);
  expect(response.headers()['content-type']).toContain('image/png');

  const png = readFileSync(resolve(process.cwd(), 'static', 'og.png'));
  expect(png.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
  expect(png.readUInt32BE(16)).toBe(1200);
  expect(png.readUInt32BE(20)).toBe(630);
});
