import { readFile } from 'node:fs/promises';
import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

async function syntheticScan(page) {
  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 224;
    const context = canvas.getContext('2d');
    const pixels = context.createImageData(224, 224);
    for (let y = 0; y < 224; y++) {
      for (let x = 0; x < 224; x++) {
        const nx = x * 2 / 223 - 1;
        const ny = y * 2 / 223 - 1;
        const gray = Math.floor(25 + 170 * Math.exp(-3 * (nx ** 2 + ny ** 2))
          - 20 * Math.exp(-40 * ((nx - 0.3) ** 2 + ny ** 2)));
        const index = (y * 224 + x) * 4;
        pixels.data.set([gray, gray, gray, 255], index);
      }
    }
    context.putImageData(pixels, 0, 0);
    return canvas.toDataURL('image/png').split(',')[1];
  });
  return { name: 'synthetic-scan.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64') };
}

test('runs all trained models, switches Grad-CAM views and downloads the same analysis PDF', async ({ page }, info) => {
  await page.goto('/');
  await expect(page.locator('#shaderCanvas')).toHaveCount(1);
  const file = await syntheticScan(page);
  const chooser = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Browse files' }).focus();
  await page.keyboard.press('Enter');
  await (await chooser).setFiles(file);
  await expect(page.getByAltText('Preview of selected MRI')).toBeVisible();
  const analysisResponse = page.waitForResponse((response) =>
    response.url().endsWith('/api/upload-mri') && response.request().method() === 'POST', { timeout: 210_000 });
  await page.getByRole('button', { name: 'Analyze MRI', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Analyzing…' })).toBeDisabled();
  expect((await analysisResponse).status()).toBe(200);
  await expect(page.getByText('Analysis complete.', { exact: false })).toBeVisible();

  for (const name of ['Custom CNN', 'MobileNetV2', 'EfficientNetB0']) {
    await page.getByRole('button', { name, exact: true }).click();
    await expect(page.getByRole('heading', { name, exact: true })).toBeVisible();
    await expect(page.getByAltText(`${name} Grad-CAM heatmap`)).toBeVisible();
    await expect(page.getByAltText(`${name} Grad-CAM overlay`)).toBeVisible();
  }
  const opacity = page.getByRole('slider', { name: 'Overlay opacity' });
  await opacity.focus();
  await opacity.press('Home');
  await expect(page.getByAltText('EfficientNetB0 Grad-CAM overlay')).toHaveCSS('opacity', '0');
  await opacity.press('End');
  await expect(page.getByAltText('EfficientNetB0 Grad-CAM overlay')).toHaveCSS('opacity', '1');
  await page.getByRole('button', { name: 'Custom CNN', exact: true }).click();

  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download PDF report' }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(/^mindcare-ai-[a-f0-9]{32}\.pdf$/);
  const bytes = await readFile(await download.path());
  expect(bytes.subarray(0, 5).toString()).toBe('%PDF-');
  expect(bytes.length).toBeGreaterThan(15_000);
  expect((await new AxeBuilder({ page }).include('#results').analyze()).violations).toEqual([]);
  await page.locator('#results').screenshot({ path: info.outputPath('results.png') });
  await page.setViewportSize({ width: 375, height: 780 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
  await expect(page.getByRole('slider', { name: 'Overlay opacity' })).toBeVisible();
  expect((await new AxeBuilder({ page }).include('#results').analyze()).violations).toEqual([]);
  await page.locator('#results').screenshot({ path: info.outputPath('results-mobile.png') });
});

test('handles a 25-megapixel PNG after the models have loaded', async ({ page, request }) => {
  test.skip(process.env.MINDCARE_TEST_LARGE_SCAN !== '1', 'Run this under the free-tier container limits.');
  await page.goto('/');
  const fixture = await syntheticScan(page);
  const largePNG = await page.evaluate(async (source) => {
    const scan = new Image();
    scan.src = 'data:image/png;base64,' + source;
    await scan.decode();
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 5000;
    canvas.getContext('2d').drawImage(scan, 0, 0, 5000, 5000);
    return canvas.toDataURL('image/png').split(',')[1];
  }, fixture.buffer.toString('base64'));
  const response = await request.post('/api/upload-mri', {
    multipart: {
      mri: { name: 'large-synthetic.png', mimeType: 'image/png', buffer: Buffer.from(largePNG, 'base64') },
    },
    timeout: 180_000,
  });
  expect(response.status()).toBe(200);
  const result = await response.json();
  expect([result.image.width, result.image.height]).toEqual([5000, 5000]);
  expect(Object.keys(result.predictions)).toEqual(['Custom CNN', 'MobileNetV2', 'EfficientNetB0']);
  expect(result.report?.url).toBeTruthy();
});

test.describe('mobile upload', () => {
  test.use({ viewport: { width: 375, height: 780 }, isMobile: true, deviceScaleFactor: 1, hasTouch: true,
    reducedMotion: 'reduce' });

  test('handles drop, replacement, invalid files and stale requests without horizontal overflow', async ({ page }) => {
    await page.goto('/#mri-upload');
    await expect(page.getByRole('button', { name: 'Analyze MRI', exact: true })).toBeDisabled();
    const file = await syntheticScan(page);
    const transfer = await page.evaluateHandle(({ name, mimeType, bytes }) => {
      const data = new DataTransfer();
      data.items.add(new File([Uint8Array.from(bytes)], name, { type: mimeType }));
      return data;
    }, { name: file.name, mimeType: file.mimeType, bytes: [...file.buffer] });
    await page.locator('.upload-zone').dispatchEvent('drop', { dataTransfer: transfer });
    await expect(page.getByAltText('Preview of selected MRI')).toBeVisible();

    let release;
    const blocked = new Promise((resolve) => { release = resolve; });
    await page.route('**/api/upload-mri', async (route) => {
      await blocked;
      await route.fulfill({ status: 500, json: { error: 'Old request' } }).catch(() => {});
    });
    await page.getByRole('button', { name: 'Analyze MRI', exact: true }).click();
    await expect(page.getByRole('button', { name: 'Analyzing…' })).toBeDisabled();
    await page.getByRole('button', { name: 'Remove image' }).click();
    release();
    await expect(page.locator('#uploadStatus')).toHaveText('Image removed.');
    await expect(page.getByRole('button', { name: 'Browse files' })).toBeFocused();

    await page.locator('#mriInput').setInputFiles({ name: 'bad.txt', mimeType: 'text/plain', buffer: Buffer.from('bad') });
    await expect(page.locator('#uploadStatus')).toContainText('Choose one nonempty JPG or PNG');
    await page.locator('#mriInput').setInputFiles(file);
    await expect(page.getByAltText('Preview of selected MRI')).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
    expect((await new AxeBuilder({ page }).include('#mri-upload').analyze()).violations).toEqual([]);
  });
});
