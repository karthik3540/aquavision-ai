// Opt-in laboratory adapter. OpenCV.js is supplied only by the parity harness.
export function roundEven(x: number) {
  const lo = Math.floor(x);
  return x - lo === 0.5 ? lo + Math.abs(lo % 2) : Math.round(x);
}
export function resample(
  image: HTMLImageElement,
  a: { x: number; y: number; w: number; h: number },
  size: number,
) {
  const cv = (window as any).cv;
  const canvas = document.createElement("canvas");
  canvas.width = a.w;
  canvas.height = a.h;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(image, a.x, a.y, a.w, a.h, 0, 0, a.w, a.h);
  const src = cv.imread(canvas),
    dst = new cv.Mat();
  canvas.width = canvas.height = 1;
  const scale = size / Math.max(a.w, a.h);
  const w = Math.max(1, roundEven(a.w * scale)),
    h = Math.max(1, roundEven(a.h * scale));
  try {
    if (size === 320) cv.cvtColor(src, src, cv.COLOR_RGBA2GRAY);
    cv.resize(
      src,
      dst,
      new cv.Size(w, h),
      0,
      0,
      size === 640 ? cv.INTER_LINEAR : cv.INTER_AREA,
    );
    if (size === 320) cv.cvtColor(dst, dst, cv.COLOR_GRAY2RGBA);
    return {
      w,
      h,
      left: (size - w) >> 1,
      top: (size - h) >> 1,
      data: new Uint8ClampedArray(dst.data),
    };
  } finally {
    src.delete();
    dst.delete();
  }
}
