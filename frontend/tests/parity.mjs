// Exercise the real Pages adapter in Chrome, serving only known public samples.
import { chromium } from "playwright-core";
import { createServer } from "vite";
import { resolve } from "node:path";
import { writeFile } from "node:fs/promises";
const [models, runtime, output, adapter = "canvas"] = process.argv.slice(2);
const cv = adapter === "cv";
const vite = await createServer({
  server: { host: "127.0.0.1", port: 4582 },
  define: { "import.meta.env.VITE_CV": JSON.stringify(cv ? "1" : "") },
});
await vite.listen();
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  page.on("pageerror", (e) => console.error(e));
  await page.route("**/*", (route) => {
    const name = new URL(route.request().url()).pathname.slice(1);
    if (name === "")
      return route.fulfill({
        contentType: "text/html",
        body: "<html><body>Local parity test</body></html>",
      });
    let path;
    if (
      /^models\/(manifest.json|(detection|classification)\/model.onnx)$/.test(
        name,
      )
    )
      path = resolve(models, name.slice(7));
    if (/^samples\/[a-z]+\.(jpg|png|json)$/.test(name))
      path = resolve("..", name);
    if (/^ort[\w.-]+\.(mjs|wasm)$/.test(name))
      path = resolve(runtime, "onnxruntime-web/dist", name);
    if (name === "opencv.js")
      path = resolve(runtime, "@techstark/opencv-js/dist/opencv.js");
    return path ? route.fulfill({ path }) : route.continue();
  });
  await page.goto(vite.resolvedUrls.local[0]);
  if (cv) {
    await page.addScriptTag({ url: "/opencv.js" });
    await page.waitForFunction(() => !!window.cv?.Mat);
  }
  const report = await page.evaluate(async () => {
    const { run, classifyBatch } = await import("/src/pagesApi.ts");
    const samples = await run("samples");
    const results = [];
    for (const s of samples) {
      const blob = await (await fetch(s.url)).blob();
      const photo = new File([blob], s.title, { type: blob.type });
      let result;
      const times = [];
      for (let i = 0; i < 4; i++) {
        const start = performance.now();
        result = await run(
          s.mode === "tray" ? "analyze" : "health-screen",
          photo,
        );
        times.push(performance.now() - start);
      }
      results.push({
        name: s.url,
        result,
        coldOrFirst: times[0],
        medianWarm: times.slice(1).sort((x, y) => x - y)[1],
        jsHeap: performance.memory?.usedJSHeapSize,
      });
    }
    const zeros = new Float32Array(3 * 224 * 224);
    const skip = {
      screening_category: "unable_to_assess",
      quality_status: "too_small",
      classification_confidence: null,
      warnings: [],
    };
    const [first, middle, last] = await classifyBatch([zeros, skip, zeros]);
    if (first.screening_category !== last.screening_category || middle !== skip)
      throw Error("Batch order");
    return results;
  });
  await writeFile(output, JSON.stringify(report, null, 2));
  console.log(
    models,
    adapter,
    report.map((r) => [
      r.name,
      r.result.total_prawns ?? r.result.screening_category,
      r.medianWarm,
    ]),
  );
} finally {
  await browser.close();
  await vite.close();
}
