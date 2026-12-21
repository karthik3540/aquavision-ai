import { resample, roundEven } from "./cvParity";
// GitHub Pages adapter. No user image leaves this browser.
import { categories, validate, type Screen } from "./api";
type Box = [number, number, number, number];
type Entry = { version: string; sha256: string; threshold: number };
type Area = { x: number; y: number; w: number; h: number };
const base = new URL("./", document.baseURI).href;
async function get(path: string) {
  const r = await fetch(base + path);
  if (!r.ok) throw Error("Download failed. Check your connection and retry.");
  return r;
}
let manifest: Record<string, Entry>;
const sessions = new Map<string, Promise<any>>();
async function load(key: string) {
  const url = base + "ort.wasm.min.mjs";
  const ort = await import(/* @vite-ignore */ url);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = base;
  const data = await (await get("models/" + key + "/model.onnx")).arrayBuffer();
  const hash = Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", data)),
    (x) => x.toString(16).padStart(2, "0"),
  ).join("");
  if (hash !== manifest[key].sha256)
    throw Error("Model integrity check failed. Refresh the page.");
  const session = await ort.InferenceSession.create(data, {
    executionProviders: ["wasm"],
  });
  return async (input: Float32Array, size: number) => {
    const output = await session.run({
      [session.inputNames[0]]: new ort.Tensor("float32", input, [
        input.length / (3 * size * size),
        3,
        size,
        size,
      ]),
    });
    return output[session.outputNames[0]].data as Float32Array;
  };
}
function model(key: string) {
  if (!sessions.has(key))
    sessions.set(
      key,
      load(key).catch((e) => {
        sessions.delete(key);
        throw e;
      }),
    );
  return sessions.get(key)!;
}
function pixels(image: HTMLImageElement, a: Area, size: number) {
  if (import.meta.env.VITE_CV) return resample(image, a, size);
  const canvas = document.createElement("canvas");
  const scale = size / Math.max(a.w, a.h);
  const w = (canvas.width = Math.max(1, roundEven(a.w * scale))),
    h = (canvas.height = Math.max(1, roundEven(a.h * scale)));
  const ctx = canvas.getContext("2d")!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, a.x, a.y, a.w, a.h, 0, 0, w, h);
  return {
    w,
    h,
    data: ctx.getImageData(0, 0, w, h).data,
    left: (size - w) >> 1,
    top: (size - h) >> 1,
  };
}
function tensor(p: ReturnType<typeof pixels>, size: number) {
  const result = new Float32Array(3 * size * size);
  if (size === 640) result.fill(114 / 255);
  const mean = [0.485, 0.456, 0.406],
    std = [0.229, 0.224, 0.225];
  for (let y = 0; y < p.h; y++)
    for (let x = 0; x < p.w; x++)
      for (let c = 0; c < 3; c++) {
        const v = p.data[(y * p.w + x) * 4 + c] / 255;
        result[c * size * size + (p.top + y) * size + p.left + x] =
          size === 640 ? v : (v - mean[c]) / std[c];
      }
  return result;
}
function quality(image: HTMLImageElement, a: Area) {
  const { w, h, data } = pixels(image, a, 320);
  const g = new Float32Array(w * h);
  let sum = 0,
    squares = 0,
    extreme = 0,
    edges = 0;
  for (let i = 0; i < g.length; i++) {
    const v = (g[i] =
      0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]);
    sum += v;
    squares += v * v;
    if (v < 8 || v > 247) extreme++;
  }
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      edges += (4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]) ** 2;
    }
  return {
    contrast: Math.sqrt(squares / g.length - (sum / g.length) ** 2),
    extreme: extreme / g.length,
    blur: edges / g.length,
  };
}
const area = ([l, t, r, b]: Box) => (r - l) * (b - t);
const intersection = ([l, t, r, b]: Box, [x, y, u, v]: Box) =>
  Math.max(0, Math.min(r, u) - Math.max(l, x)) *
  Math.max(0, Math.min(b, v) - Math.max(t, y));
async function detect(image: HTMLImageElement, a: Area) {
  const p = pixels(image, a, 640);
  const data: Float32Array = await (
    await model("detection")
  )(tensor(p, 640), 640);
  const n = data.length / 5;
  const candidates: { bounding_box: Box; detection_confidence: number }[] = [];
  for (let i = 0; i < n; i++) {
    const score = data[4 * n + i];
    if (
      !Number.isFinite(score) ||
      score > 1 ||
      score < (manifest.detection.threshold ?? 0.3)
    )
      continue;
    const x = ((data[i] - p.left) * a.w) / p.w,
      y = ((data[i + n] - p.top) * a.h) / p.h;
    const dx = (data[i + 2 * n] * a.w) / p.w / 2,
      dy = (data[i + 3 * n] * a.h) / p.h / 2;
    const box: Box = [
      Math.max(0, roundEven(x - dx)),
      Math.max(0, roundEven(y - dy)),
      Math.min(a.w, roundEven(x + dx)),
      Math.min(a.h, roundEven(y + dy)),
    ];
    if (box[2] - box[0] >= 3 && box[3] - box[1] >= 3)
      candidates.push({ bounding_box: box, detection_confidence: score });
  }
  const kept: typeof candidates = [];
  for (const d of candidates.sort(
    (a, b) => b.detection_confidence - a.detection_confidence,
  )) {
    if (
      !kept.some((k) => {
        const i = intersection(k.bounding_box, d.bounding_box);
        return i / (area(k.bounding_box) + area(d.bounding_box) - i) > 0.3;
      })
    )
      kept.push(d);
  }
  return kept.sort(
    (a, b) =>
      a.bounding_box[1] - b.bounding_box[1] ||
      a.bounding_box[0] - b.bounding_box[0],
  );
}
function unable(quality_status: string, msg: string): Screen {
  return {
    quality_status,
    classification_confidence: null,
    screening_category: "unable_to_assess",
    warnings: [msg],
  };
}
function prepareCrop(
  image: HTMLImageElement,
  a: Area,
  blocked = false,
): Screen | Float32Array {
  if (Math.min(a.w, a.h) < 64 || Math.max(a.w, a.h) < 150)
    return unable("too_small", "Move closer to the prawn.");
  if (blocked)
    return unable("obstructed", "Photograph the whole prawn separately.");
  const q = quality(image, a);
  if (q.contrast < 12 || q.extreme > 0.7)
    return unable("poor_visibility", "Use even light without glare.");
  if (q.blur < 28)
    return unable("blurred", "Refocus and hold the camera steady.");
  return tensor(pixels(image, a, 224), 224);
}

function interpret(logits: Float32Array): Screen {
  if (logits.length !== 4 || !logits.every(Number.isFinite))
    throw Error("Invalid classifier output.");
  const max = Math.max(...logits);
  const score =
    1 / Array.from(logits, (v) => Math.exp(v - max)).reduce((a, b) => a + b);
  if (!(score >= manifest.classification.threshold))
    return unable("uncertain", "A clearer close-up is needed.");
  return {
    screening_category: (
      Object.keys(categories) as Screen["screening_category"][]
    )[logits.indexOf(max)],
    classification_confidence: score,
    quality_status: "acceptable",
    warnings: [],
  };
}
// Keep preprocessing failures in place and cap the temporary tensor at four crops.
export async function classifyBatch(
  inputs: (Float32Array | Screen)[],
): Promise<Screen[]> {
  const eligible = inputs.filter(
    (x): x is Float32Array => x instanceof Float32Array,
  );
  if (!eligible.length) return inputs as Screen[];
  const stride = 224 * 224 * 3;
  const batch = new Float32Array(eligible.length * stride);
  eligible.forEach((arr, i) => batch.set(arr, i * stride));
  const logits: Float32Array = await (
    await model("classification")
  )(batch, 224);
  if (logits.length !== eligible.length * 4) throw Error("Invalid batch size.");
  let i = 0;
  return inputs.map((x) =>
    x instanceof Float32Array ? interpret(logits.slice(i * 4, ++i * 4)) : x,
  );
}

export async function run<T>(path: string, file?: File): Promise<T> {
  if (path === "samples") return (await get("samples/index.json")).json();
  manifest ??= await (await get("models/manifest.json")).json();
  if (path === "model-info") {
    const info = (key: string) => ({
      available: !!manifest[key],
      version: manifest[key]?.version ?? null,
    });
    return {
      detection: info("detection"),
      classification: info("classification"),
    } as T;
  }
  if (!file) throw Error("Choose a photo.");
  const start = performance.now(),
    image = await validate(file);
  try {
    const w = image.naturalWidth,
      h = image.naturalHeight,
      a = { x: 0, y: 0, w, h };
    if (path === "health-screen")
      return (await classifyBatch([prepareCrop(image, a)]))[0] as T;
    const q = quality(image, a);
    if (Math.min(w, h) < 160 || q.contrast < 6 || q.blur < 2)
      throw Error(
        "Too little detail. Retake in even light with the tray in focus.",
      );
    const detections = await detect(image, a);
    if (detections.length > 500) throw Error("Photograph a smaller area.");
    const warnings = [
      "Experimental models. Verify counts manually. Visual screening cannot confirm disease.",
    ];
    if (!detections.length)
      warnings.push(
        "No prawns detected. Check lighting and focus before concluding the tray is empty.",
      );
    const summary = Object.fromEntries(
      Object.keys(categories).map((k) => [k, 0]),
    );
    const prawns: import("./api").Prawn[] = [];
    let screening = !!manifest.classification;
    for (let startIndex = 0; startIndex < detections.length; startIndex += 4) {
      const chunk = detections.slice(startIndex, startIndex + 4);
      let results: Screen[] = chunk.map(() =>
        unable("not_screened", "Screening unavailable."),
      );
      if (screening)
        try {
          results = await classifyBatch(
            chunk.map((d) => {
              const box = d.bounding_box,
                [l, t, r, b] = box;
              const dx = roundEven((r - l) * 0.08),
                dy = roundEven((b - t) * 0.08),
                x = Math.max(0, l - dx),
                y = Math.max(0, t - dy);
              const blocked =
                !l ||
                !t ||
                r === w ||
                b === h ||
                detections.some(
                  (k) =>
                    k !== d &&
                    intersection(k.bounding_box, box) / area(box) > 0.25,
                );
              return prepareCrop(
                image,
                {
                  x,
                  y,
                  w: Math.min(w, r + dx) - x,
                  h: Math.min(h, b + dy) - y,
                },
                blocked,
              );
            }),
          );
        } catch {
          screening = false;
          warnings.push("Screening failed. Check connection and retry.");
        }
      chunk.forEach((d, i) => {
        const result = results[i];
        summary[result.screening_category]++;
        prawns.push({ id: prawns.length + 1, ...d, ...result });
      });
    }
    return {
      analysis_id: crypto.randomUUID(),
      status: "completed",
      width: w,
      height: h,
      total_prawns: prawns.length,
      prawns,
      summary,
      warnings,
      screening_performed: screening,
      processing_time_ms: roundEven(performance.now() - start),
      model_versions: {
        detection: manifest.detection.version,
        classification: manifest.classification?.version ?? null,
      },
    } as T;
  } finally {
    URL.revokeObjectURL(image.src);
  }
}
