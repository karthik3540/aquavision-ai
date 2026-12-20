export const categories = {
  no_visible_abnormality: "No visible abnormality",
  white_spot_indicators: "Possible white spot indicators",
  black_gill_indicators: "Possible black gill indicators",
  multiple_abnormalities: "Multiple visible abnormalities",
  unable_to_assess: "Unable to assess",
};
export type Category = keyof typeof categories;
export type Screen = {
  screening_category: Category;
  classification_confidence: number | null;
  quality_status: string;
  warnings: string[];
};
export type Prawn = Screen & {
  id: number;
  bounding_box: [number, number, number, number];
  detection_confidence: number;
  closeup?: Screen;
};
export type Result = {
  analysis_id: string;
  width: number;
  height: number;
  total_prawns: number;
  prawns: Prawn[];
  screening_performed: boolean;
  warnings: string[];
  summary: Record<Category, number>;
};
export type Sample = { title: string; url: string; mode: "tray" | "closeup" };
export type Models = Record<
  "detection" | "classification",
  { available: boolean; version: string | null }
>;
export const disclaimer =
  "Visual screening only. Results cannot confirm or rule out disease. Confidence scores describe model predictions, not infection risk.";
export function color(c: Category) {
  return c === "unable_to_assess"
    ? "#ffce38"
    : c === "no_visible_abnormality"
      ? "#008657"
      : "#ce3447";
}
export function failure(e: unknown) {
  return e instanceof Error ? e.message : "Please try again.";
}
export async function request<T>(path: string, file?: File): Promise<T> {
  if (import.meta.env.VITE_PAGES)
    return (await import("./pagesApi")).run<T>(path, file);
  const data = new FormData();
  if (file) data.append("file", file);
  let res;
  try {
    res = await fetch("/api/" + path, {
      ...(file ? { method: "POST", body: data } : {}),
      signal: AbortSignal.timeout(120000),
    });
  } catch {
    throw Error("The server did not respond. Check your connection and retry.");
  }
  if (!res.ok) {
    const msg = (await res.json().catch(() => null))?.detail;
    throw Error(
      typeof msg === "string"
        ? msg
        : "Server unavailable. Please retry in a moment.",
    );
  }
  return res.json();
}
export const accept = "image/jpeg,image/png,image/webp";
export async function validate(file: File) {
  if (file.size > 12 * 1024 * 1024) throw Error("Choose an image under 12 MB.");
  if (!accept.split(",").includes(file.type))
    throw Error("Choose a JPEG, PNG or WebP image.");
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
    if (image.naturalWidth * image.naturalHeight > 24_000_000)
      throw Error("Choose an image up to 24 megapixels.");
    return image;
  } catch (e) {
    URL.revokeObjectURL(url);
    throw e instanceof DOMException
      ? Error("Could not read this image. Please choose another.")
      : e;
  }
}
export function save(data: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(data);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
export function annotate(image: HTMLImageElement, r: Result) {
  const canvas = document.createElement("canvas");
  canvas.width = r.width;
  canvas.height = r.height;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(image, 0, 0, r.width, r.height);
  const n = Math.max(12, r.width / 45);
  ctx.font = "bold " + n * 0.75 + "px sans-serif";
  ctx.lineWidth = Math.max(2, n / 7);
  for (const p of r.prawns) {
    const [x, y, x2, y2] = p.bounding_box;
    const c = (p.closeup ?? p).screening_category;
    ctx.fillStyle = ctx.strokeStyle = color(c);
    ctx.strokeRect(x, y, x2 - x, y2 - y);
    ctx.fillRect(x, y, n * 1.5, n);
    ctx.fillStyle = c === "unable_to_assess" ? "#112233" : "white";
    ctx.fillText(String(p.id), x + n * 0.15, y + n * 0.77);
  }
  canvas.toBlob(
    (blob) =>
      blob
        ? save(blob, "AquaVision-annotated.jpg")
        : alert("Image export failed. Try a smaller image."),
    "image/jpeg",
    0.94,
  );
}
