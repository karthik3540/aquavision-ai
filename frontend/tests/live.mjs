import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const sample = (name) =>
    fileURLToPath(new URL("../../samples/" + name, import.meta.url));
  const posts = [];
  page.on("request", (r) => {
    if (r.method() === "POST") posts.push(r.url());
  });
  await page.goto(
    process.argv[2] || "https://karthik3540.github.io/aquavision-ai/",
  );
  await page.getByLabel("Upload image file").setInputFiles(sample("group.jpg"));
  await page.getByText("Analyze check tray").click();
  await page.getByLabel("Inspect prawn 2").click({ timeout: 60000 });
  await page
    .getByLabel("Individual close-up file")
    .setInputFiles(sample("indicators.jpg"));
  await page.getByText("Reassessed from close-up").waitFor({ timeout: 90000 });
  await page.getByRole("button", { name: /Possible white spot/ }).click();
  assert.equal(await page.getByRole("combobox").inputValue(), "2");
  const download = page.waitForEvent("download");
  await page.getByText("Download report").click();
  const report = JSON.parse(
    await readFile(await (await download).path(), "utf8"),
  );
  assert.equal(report.summary.white_spot_indicators, 1);
  assert.equal(
    report.prawns[1].closeup.screening_category,
    "white_spot_indicators",
  );
  assert.equal(
    Object.values(report.summary).reduce((x, y) => x + y),
    report.total_prawns,
  );
  if (!process.argv[2]) assert.deepEqual(posts, []);
  console.log("Live test passed", report.summary);
} finally {
  await browser.close();
}
