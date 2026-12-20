// Run after npm run build with playwright-core and Chrome installed.
// Only the API is stubbed. The UI, camera picker, download and rendering are real.
import { chromium } from "playwright-core";
import { preview } from "vite";
import assert from "node:assert/strict";
const server = await preview({ preview: { port: 4297, host: "127.0.0.1" } });
let browser;
try {
  browser = await chromium.launch({ channel: "chrome", headless: true });
  for (const width of [390, 1280]) {
    const page = await browser.newPage({
      viewport: { width, height: 850 },
      permissions: [],
    });
    const fixture = {
      width,
      height: 850,
      total_prawns: 1,
      prawns: [
        {
          id: 1,
          bounding_box: [10, 20, 180, 180],
          detection_confidence: 0.9,
          screening_category: "unable_to_assess",
          classification_confidence: null,
          warnings: [],
          quality_status: "small",
        },
      ],
      summary: { unable_to_assess: 1 },
      warnings: [],
      screening_performed: true,
    };
    await page.route("**/api/**", (route) =>
      route.fulfill({
        json: route.request().url().endsWith("samples")
          ? []
          : route.request().url().endsWith("model-info")
            ? {
                detection: { available: true },
                classification: { available: true },
              }
            : fixture,
      }),
    );
    await page.goto(server.resolvedUrls.local[0]);
    const fits = async () =>
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= window.innerWidth,
        ),
      );
    await page.getByText("Models ready").waitFor();
    await fits();
    const image = await page.screenshot();
    const picker = page.waitForEvent("filechooser");
    await page.getByText("Capture photo").click();
    await (await picker).setFiles([]);
    await page
      .getByLabel("Upload image file")
      .setInputFiles({
        name: "fixture.png",
        mimeType: "image/png",
        buffer: image,
      });
    await page.getByText("Analyze check tray").click();
    const box = page.getByLabel("Inspect prawn 1");
    await box.click();
    await fits();
    const frame = await page.getByAltText("Analyzed check tray").boundingBox();
    const bounds = await box.boundingBox();
    assert(Math.abs(bounds.x - frame.x - (frame.width * 10) / width) < 1);
    await page.getByLabel("Zoom in").click();
    const viewport = page.locator(".viewport");
    await viewport.scrollIntoViewIfNeeded();
    const rect = await viewport.boundingBox();
    await page.mouse.move(rect.x + rect.width * 0.8, rect.y + 100);
    await page.mouse.down();
    await page.mouse.move(rect.x + rect.width * 0.4, rect.y + 100, {
      steps: 10,
    });
    await page.mouse.up();
    assert(await viewport.evaluate((el) => el.scrollLeft > 0));
    for (const name of ["Annotated image", "Download report"]) {
      const pending = page.waitForEvent("download");
      await page.getByText(name, { exact: true }).click();
      assert.equal(await (await pending).failure(), null);
    }
    await page.close();
    console.log("Passed browser workflow at width", width);
  }
} finally {
  await browser?.close();
  server.httpServer.close();
}
