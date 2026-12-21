import { useRef, useState } from "react";
import { ZoomIn, ZoomOut, Eye, EyeOff, Download, Upload } from "lucide-react";
import {
  Prawn,
  Screen,
  Result,
  accept,
  annotate,
  categories,
  Category,
  color,
  disclaimer,
  failure,
  request,
  save,
  validate,
} from "./api";

const percent = (value: number) => Math.round(value * 100) + "%";
export function Details({ screen: s }: { screen: Screen }) {
  return (
    <>
      <h3>{categories[s.screening_category]}</h3>
      <p>Image quality · {s.quality_status.replaceAll("_", " ")}</p>
      {s.classification_confidence != null && (
        <p>Screening confidence · {percent(s.classification_confidence)}</p>
      )}
      {s.warnings.map((w) => (
        <p className="warning" key={w}>
          {w}
        </p>
      ))}
    </>
  );
}
export function Report({ data }: { data: Result | Screen }) {
  return (
    <button
      onClick={() =>
        save(
          new Blob([JSON.stringify({ ...data, disclaimer }, null, 2)], {
            type: "application/json",
          }),
          "AquaVision-report.json",
        )
      }
    >
      <Download />
      Download report
    </button>
  );
}

function Crop({ p, image }: { p: Prawn; image: HTMLImageElement }) {
  const [x, y, x2, y2] = p.bounding_box;
  return (
    <svg
      className="crop"
      viewBox={[x, y, x2 - x, y2 - y].join(" ")}
      role="img"
      aria-label={"Original crop of prawn " + p.id}
    >
      <defs>
        <clipPath id="selected-crop">
          <rect x={x} y={y} width={x2 - x} height={y2 - y} />
        </clipPath>
      </defs>
      <image
        clipPath="url(#selected-crop)"
        href={image.src}
        width={image.naturalWidth}
        height={image.naturalHeight}
      />
    </svg>
  );
}

export function Results({
  result,
  image,
  screening,
}: {
  result: Result;
  image: HTMLImageElement;
  screening: boolean;
}) {
  const [r, set] = useState(result);
  const [filter, filterBy] = useState("");
  const [show, toggle] = useState(true);
  const [zoom, scale] = useState(1);
  const [id, select] = useState(r.prawns[0]?.id);
  const [error, fail] = useState("");
  const [busy, start] = useState(false);
  const upload = useRef<HTMLInputElement>(null);
  const drag = useRef<number[]>([]);
  const visible = r.prawns.filter(
    (p) => !filter || (p.closeup ?? p).screening_category === filter,
  );
  const p = visible.find((p) => p.id === id) ?? visible[0];
  const name = (c: string) =>
    c ? categories[c as Category] : "Prawns detected";
  async function reassess(file: File, target: Prawn) {
    fail("");
    start(true);
    try {
      const check = await validate(file);
      URL.revokeObjectURL(check.src);
      const closeup = await request<Screen>("health-screen", file);
      const summary = { ...r.summary };
      summary[(target.closeup ?? target).screening_category]--;
      summary[closeup.screening_category]++;
      set({
        ...r,
        summary,
        prawns: r.prawns.map((q) => (q === target ? { ...q, closeup } : q)),
      });
      filterBy("");
      select(target.id);
    } catch (e) {
      fail(failure(e));
    } finally {
      start(false);
    }
  }
  return (
    <>
      <div className="summary">
        {["", ...Object.keys(categories)].map((c) => (
          <button
            key={c}
            aria-pressed={c === filter}
            onClick={() => {
              filterBy(c);
              toggle(true);
            }}
          >
            <strong>
              {c ? r.summary[c as Category] : r.total_prawns}
              {c && <i style={{ background: color(c as Category) }} />}
            </strong>
            {name(c)}
          </button>
        ))}
      </div>
      {!r.screening_performed && (
        <p className="notice">
          Health screening unavailable for this tray. Only the count was
          analyzed.
        </p>
      )}
      {r.warnings.map((w) => (
        <p className="notice" key={w}>
          {w}
        </p>
      ))}
      <div className="layout">
        <section className="card view">
          <div className="tools">
            <button onClick={() => toggle(!show)}>
              {show ? <EyeOff /> : <Eye />}
              {show ? "Original" : "Annotations"}
            </button>
            <button
              aria-label="Zoom out"
              disabled={zoom <= 1}
              onClick={() => scale(zoom - 0.5)}
            >
              <ZoomOut />
            </button>
            {percent(zoom)}
            <button
              aria-label="Zoom in"
              disabled={zoom >= 5}
              onClick={() => scale(zoom + 0.5)}
            >
              <ZoomIn />
            </button>
          </div>
          <div
            className="viewport"
            style={
              zoom === 1
                ? {
                    maxWidth: (64 * r.width) / r.height + "vh",
                    marginInline: "auto",
                  }
                : undefined
            }
            onPointerDown={(e) => {
              if (
                e.pointerType !== "mouse" ||
                zoom === 1 ||
                e.target instanceof HTMLButtonElement
              )
                return;
              const el = e.currentTarget;
              el.setPointerCapture(e.pointerId);
              drag.current = [
                el.scrollLeft + e.clientX,
                el.scrollTop + e.clientY,
              ];
            }}
            onPointerMove={(e) => {
              const el = e.currentTarget;
              if (el.hasPointerCapture(e.pointerId) && drag.current.length) {
                el.scrollLeft = drag.current[0] - e.clientX;
                el.scrollTop = drag.current[1] - e.clientY;
              }
            }}
            onLostPointerCapture={() => (drag.current = [])}
          >
            <div style={{ width: percent(zoom), position: "relative" }}>
              <img
                src={image.src}
                alt="Analyzed check tray"
                draggable={false}
              />
              {show &&
                visible.map((q) => {
                  const [x, y, x2, y2] = q.bounding_box;
                  const c = (q.closeup ?? q).screening_category;
                  return (
                    <button
                      key={q.id}
                      aria-label={"Inspect prawn " + q.id}
                      aria-pressed={q === p}
                      className="box"
                      style={{
                        left: (x / r.width) * 100 + "%",
                        top: (y / r.height) * 100 + "%",
                        width: ((x2 - x) / r.width) * 100 + "%",
                        height: ((y2 - y) / r.height) * 100 + "%",
                        borderColor: color(c),
                      }}
                      onClick={() => select(q.id)}
                    >
                      <span
                        style={{
                          background: color(c),
                          color: c === "unable_to_assess" ? "#123" : "white",
                        }}
                      >
                        {q.id}
                      </span>
                    </button>
                  );
                })}
            </div>
          </div>
          <p>
            {zoom > 1 ? "Drag to pan. " : ""}Select a numbered box to inspect a
            prawn.
          </p>
          <div className="actions">
            <button onClick={() => annotate(image, r)}>
              <Download />
              Annotated image
            </button>
            <Report data={r} />
          </div>
        </section>
        <aside className="card inspect">
          {p ? (
            <>
              <label>
                Individual inspection
                <select value={p.id} onChange={(e) => select(+e.target.value)}>
                  {visible.map((q) => (
                    <option value={q.id} key={q.id}>
                      Prawn #{q.id}
                    </option>
                  ))}
                </select>
              </label>
              <Crop image={image} p={p} />
              <p>Detection confidence · {percent(p.detection_confidence)}</p>
              {p.closeup && <strong>Reassessed from close-up</strong>}
              <Details screen={p.closeup ?? p} />
              {screening && (
                <>
                  <button
                    disabled={busy}
                    onClick={() => upload.current?.click()}
                  >
                    <Upload />
                    {busy ? "Screening…" : "Upload clearer close-up"}
                  </button>
                  <input
                    hidden
                    type="file"
                    ref={upload}
                    aria-label="Individual close-up file"
                    accept={accept}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) reassess(f, p);
                      e.target.value = "";
                    }}
                  />
                </>
              )}
              {error && <p role="alert">{error}</p>}
            </>
          ) : (
            <p>
              {r.total_prawns
                ? "No prawns in this category."
                : "No prawns detected. Check the photo and try a clearer view."}
            </p>
          )}
        </aside>
      </div>
    </>
  );
}
