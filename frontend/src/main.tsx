import { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Camera,
  Upload,
  Images,
  ShieldCheck,
  LoaderCircle,
  AlertTriangle,
  ArrowRight,
  ImagePlus,
  X,
  RefreshCw,
  ScanLine,
} from "lucide-react";
import { Guide, Brand } from "./Guide";
import {
  Screen,
  Models,
  Sample,
  Result,
  validate,
  accept,
  request,
  failure,
  disclaimer,
} from "./api";
import { Results, Details, Report } from "./Results";
import "./style.css";

export function App() {
  const [models, setModels] = useState<Models>();
  const [offline, setOffline] = useState(false);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");
  const [close, setClose] = useState(false);
  const [drag, setDrag] = useState(false);
  const [photo, setPhoto] = useState<{ file: File; image: HTMLImageElement }>();
  const [result, setResult] = useState<Result | Screen>();
  const upload = useRef<HTMLInputElement>(null);
  const camera = useRef<HTMLInputElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  function load() {
    setOffline(false);
    request<Models>("model-info")
      .then(setModels)
      .catch(() => setOffline(true));
    request<Sample[]>("samples")
      .then(setSamples)
      .catch(() => setSamples([]));
  }
  useEffect(load, []);
  useEffect(
    () => () => {
      if (photo) URL.revokeObjectURL(photo.image.src);
    },
    [photo],
  );
  const count = models?.detection.available;
  const screen = models?.classification.available;
  const ready = close ? screen : count;
  async function choose(file?: File) {
    if (!file || busy) return;
    setBusy("Checking image format and resolution");
    setError("");
    try {
      setPhoto({ file, image: await validate(file) });
    } catch (e) {
      setError(failure(e));
    } finally {
      setBusy("");
    }
  }
  async function sample(s: Sample) {
    dialog.current?.close();
    setBusy("Loading sample");
    setError("");
    try {
      const r = await fetch(s.url);
      if (!r.ok) throw Error("Sample unavailable. Please upload a photo.");
      const blob = await r.blob();
      setClose(s.mode === "closeup");
      await choose(new File([blob], s.title, { type: blob.type }));
    } catch (e) {
      setBusy("");
      setError(failure(e));
    }
  }
  async function run() {
    if (!photo || busy || !ready) return;
    setError("");
    setBusy(
      close
        ? "Screening close-up"
        : screen
          ? "Detecting prawns and screening visible signs"
          : "Detecting and counting prawns",
    );
    try {
      const output = await request<Result | Screen>(
        close ? "health-screen" : "analyze",
        photo.file,
      );
      setResult(output);
      window.scrollTo(0, 0);
    } catch (e) {
      setError(failure(e));
      load();
    } finally {
      setBusy("");
    }
  }
  function reset() {
    setResult(undefined);
    setPhoto(undefined);
    setClose(false);
    setError("");
    window.scrollTo(0, 0);
  }
  const stage = result ? 3 : busy && photo ? 2 : 1;
  return (
    <>
      <header>
        <div className="wrap flex justify-between items-center">
          <Brand />
          <span className={"status " + (count && screen ? "ok" : "")}>
            <i />
            {offline
              ? "Offline"
              : !models
                ? "Connecting…"
                : count
                  ? screen
                    ? import.meta.env.VITE_PAGES
                      ? "Models available"
                      : "Models ready"
                    : "Counting only"
                  : screen
                    ? "Close-ups only"
                    : "Setup needed"}
          </span>
        </div>
      </header>
      <main className="wrap">
        <div className="intro">
          <div>
            <h1>
              {result
                ? close
                  ? "Close-up results"
                  : "Tray results"
                : "Check tray analysis"}
            </h1>
            <p>
              {!close && models?.detection.version && (
                <strong>Detector {models.detection.version} · </strong>
              )}
              {result
                ? "Experimental results. Verify each prediction before relying on it."
                : "Frame the full tray. Very small prawns may be skipped."}
            </p>
          </div>
          <ol>
            {["Photo", "Analysis", "Results"].map((x, i) => (
              <li
                key={x}
                className={stage >= i + 1 ? "active" : ""}
                aria-current={stage === i + 1 ? "step" : undefined}
              >
                <b>{i + 1}</b>
                {x}
              </li>
            ))}
          </ol>
        </div>
        {result && photo ? (
          <>
            {"prawns" in result ? (
              <Results
                result={result}
                image={photo.image}
                screening={!!screen}
              />
            ) : (
              <section className="card single">
                <img alt="Individual prawn" src={photo.image.src} />
                <div>
                  <Details screen={result} />
                  <Report data={result} />
                </div>
              </section>
            )}
            <p className="note">{disclaimer}</p>
            <button className="primary" onClick={reset}>
              <RefreshCw />
              Analyze another photo
            </button>
          </>
        ) : (
          <>
            {(!count || !screen) && models && (
              <div className="notice">
                <AlertTriangle />
                <span>
                  {!count ? "Tray counting is unavailable. " : ""}
                  {!screen ? "Health screening is unavailable. " : ""}
                  {screen
                    ? "Choose Individual close-up below."
                    : count
                      ? "You can still count prawns."
                      : "Install trained models to enable analysis."}
                </span>
                <button onClick={load}>Retry</button>
              </div>
            )}
            {offline && (
              <div role="alert" className="notice">
                Could not connect to the analysis service.
                <button onClick={load}>Retry</button>
              </div>
            )}
            <div className="layout">
              <section className="card upload">
                <div className="switch">
                  {["Check tray", "Individual close-up"].map((x, i) => (
                    <button
                      key={x}
                      disabled={!!busy}
                      aria-pressed={close === !!i}
                      onClick={() => {
                        setClose(!!i);
                        setError("");
                      }}
                    >
                      {x}
                    </button>
                  ))}
                </div>
                <input
                  hidden
                  ref={upload}
                  type="file"
                  aria-label="Upload image file"
                  accept={accept}
                  onChange={(e) => {
                    choose(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                <input
                  hidden
                  ref={(el) => {
                    camera.current = el;
                    if (!el) return;
                    const cancel = () =>
                      setError(
                        "Camera closed. If the camera is unavailable, choose a saved image.",
                      );
                    el.addEventListener("cancel", cancel);
                    return () => {
                      el.removeEventListener("cancel", cancel);
                      camera.current = null;
                    };
                  }}
                  type="file"
                  aria-label="Camera input"
                  accept="image/*"
                  capture="environment"
                  onChange={(e) => {
                    choose(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                {photo ? (
                  <div className="preview">
                    <img src={photo.image.src} alt="Photo preview" />
                    {!busy && (
                      <div className="actions">
                        <button onClick={() => camera.current?.click()}>
                          <Camera />
                          Retake
                        </button>
                        <button onClick={() => upload.current?.click()}>
                          <ImagePlus />
                          Replace image
                        </button>
                      </div>
                    )}
                  </div>
                ) : (
                  <div
                    className={"drop " + (drag ? "drag" : "")}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDrag(true);
                    }}
                    onDragLeave={() => setDrag(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDrag(false);
                      choose(e.dataTransfer.files[0]);
                    }}
                  >
                    <span className="scan">
                      <ScanLine />
                      <Camera />
                    </span>
                    <h2>
                      {close
                        ? "Add one prawn close-up"
                        : "Add a check tray photo"}
                    </h2>
                    <p>
                      {close
                        ? "Fill the frame with one clearly visible prawn."
                        : "Take a photo or drag and drop an image here."}
                    </p>
                    <div className="actions">
                      <button
                        disabled={!!busy}
                        className="primary"
                        onClick={() => camera.current?.click()}
                      >
                        <Camera />
                        Capture photo
                      </button>
                      <button
                        disabled={!!busy}
                        onClick={() => upload.current?.click()}
                      >
                        <Upload />
                        Upload image
                      </button>
                    </div>
                    <small>JPEG, PNG or WebP · Up to 12 MB · 24 MP</small>
                  </div>
                )}
                {error && (
                  <p role="alert" className="notice">
                    {error}
                  </p>
                )}
                {busy ? (
                  <p role="status" className="progress">
                    <LoaderCircle className="animate-spin" />
                    {busy}…
                  </p>
                ) : photo ? (
                  <button
                    className="primary analyze"
                    disabled={!ready}
                    onClick={run}
                  >
                    {close ? "Screen close-up" : "Analyze check tray"}
                    <ArrowRight />
                  </button>
                ) : samples.length ? (
                  <button
                    className="link"
                    onClick={() => dialog.current?.showModal()}
                  >
                    <Images />
                    Try sample image
                  </button>
                ) : (
                  <small>No sample images available</small>
                )}
                <dialog ref={dialog}>
                  <div className="flex items-center justify-between">
                    <h2>Choose a sample</h2>
                    <button
                      aria-label="Close"
                      onClick={() => dialog.current?.close()}
                    >
                      <X />
                    </button>
                  </div>
                  {samples.map((s) => (
                    <button key={s.url} onClick={() => sample(s)}>
                      <img src={s.url} alt="" />
                      {s.title}
                    </button>
                  ))}
                </dialog>
              </section>
              <Guide />
            </div>
          </>
        )}
        <footer>
          <span>
            <ShieldCheck />
            {import.meta.env.VITE_PAGES
              ? "Photos stay on this device."
              : "Photos are processed without permanent storage."}
          </span>
          <span>
            Experimental · Unvalidated on farm trays ·{" "}
            <a
              href="https://github.com/karthik3540/aquavision-ai/blob/main/THIRD_PARTY_NOTICES.md"
              target="_blank"
              rel="noreferrer"
            >
              Photo credits
            </a>
          </span>
        </footer>
      </main>
    </>
  );
}
if (document.getElementById("root"))
  createRoot(document.getElementById("root")!).render(<App />);
