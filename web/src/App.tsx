import { useCallback, useEffect, useRef, useState } from "react";
import type { HolisticLandmarker } from "@mediapipe/tasks-vision";
import { loadClassifier, type SignClassifier } from "./lib/classifier";
import { loadCtcModel, type CtcModel } from "./lib/ctc";
import { mergeTranscript, type CtcMeta } from "./lib/ctc-decode";
import { frameToFeatures, HAND_COUNT } from "./lib/features";
import { createHolistic, toLandmarkFrame } from "./lib/holistic";
import { hasHand, prepareWindow } from "./lib/preprocess";
import type {
  CollectFrame,
  CollectedClip,
  Landmark3D,
  LandmarkFrame,
  ModelMeta,
  Prediction,
  VocabularySign,
} from "./lib/types";

const INFER_EVERY = 2; // mode isolé
const ISO_WINDOW = 64; // ~2 s : assez pour un signe entier (médiane 56 frames)
const ISO_MIN_FRAMES = 16;
const CTC_INFER_EVERY = 6; // mode continu (~5 inférences/s à 30 fps)
const TOP_K = 3;
const RECORD_LIMIT_ISOLATED = 120; // ~4 s
const RECORD_LIMIT_CONTINUOUS = 320; // ~10 s
const MIN_RECORD_FRAMES = 8;

type Status = "loading" | "ready" | "error";
type Mode = "isolated" | "continuous" | "collect";
type CollectKind = "isolated" | "continuous";

function pushFeature(buffer: Float32Array[], features: Float32Array, maxLen: number) {
  buffer.push(features);
  while (buffer.length > maxLen) buffer.shift();
}

function flattenFrames(frames: Float32Array[], dim: number): Float32Array {
  const flat = new Float32Array(frames.length * dim);
  frames.forEach((frame, index) => flat.set(frame, index * dim));
  return flat;
}

async function fetchJson<T>(url: string): Promise<T | null> {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) return null;
  return (await response.json()) as T;
}

function roundCoord(value: number): number {
  return Math.round(value * 1e5) / 1e5;
}

function toCollectFrame(frame: LandmarkFrame): CollectFrame {
  const clean = (points: Landmark3D[]) =>
    points.map((p) => ({ x: roundCoord(p.x), y: roundCoord(p.y), z: roundCoord(p.z) }));
  return {
    pose: clean(frame.pose),
    left_hand: clean(frame.leftHand),
    right_hand: clean(frame.rightHand),
  };
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const classifierRef = useRef<SignClassifier | null>(null);
  const ctcModelRef = useRef<CtcModel | null>(null);
  const holisticRef = useRef<HolisticLandmarker | null>(null);
  const isoMetaRef = useRef<ModelMeta | null>(null);
  const ctcMetaRef = useRef<CtcMeta | null>(null);
  const modeRef = useRef<Mode>("collect");

  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const bufferRef = useRef<Float32Array[]>([]);
  const busyRef = useRef(false);
  const frameCountRef = useRef(0);
  const lastVideoTimeRef = useRef(-1);
  const handsRef = useRef({ left: false, right: false });
  const committedRef = useRef<string[]>([]);
  const pendingRef = useRef<string[]>([]);
  const pendingCountRef = useRef(0);

  // Collecte
  const recordingRef = useRef(false);
  const recordFramesRef = useRef<CollectFrame[]>([]);
  const recordStartRef = useRef(0);
  const recordLimitRef = useRef(RECORD_LIMIT_ISOLATED);
  const recordMetaRef = useRef<{
    kind: CollectKind;
    gloss: string | null;
    glosses: string[];
  } | null>(null);

  const [status, setStatus] = useState<Status>("loading");
  const [error, setError] = useState<string | null>(null);
  const [isoMeta, setIsoMeta] = useState<ModelMeta | null>(null);
  const [ctcMeta, setCtcMeta] = useState<CtcMeta | null>(null);
  const [mode, setMode] = useState<Mode>("collect");
  const [cameraOn, setCameraOn] = useState(false);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [hands, setHands] = useState({ left: false, right: false });
  const [committed, setCommitted] = useState<string[]>([]);
  const [windowSeq, setWindowSeq] = useState<string[]>([]);

  // Collecte (état UI)
  const [vocabulary, setVocabulary] = useState<VocabularySign[]>([]);
  const [collectKind, setCollectKind] = useState<CollectKind>("isolated");
  const [glossInput, setGlossInput] = useState("");
  const [glossesInput, setGlossesInput] = useState("");
  const [recording, setRecording] = useState(false);
  const [recordCount, setRecordCount] = useState(0);
  const [clip, setClip] = useState<CollectedClip | null>(null);
  const [collectNotice, setCollectNotice] = useState<string | null>(null);

  const drawOverlay = useCallback((frame: LandmarkFrame, width: number, height: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, width, height);

    const drawPoints = (points: LandmarkFrame["pose"], color: string, radius: number) => {
      ctx.fillStyle = color;
      for (const p of points) {
        ctx.beginPath();
        ctx.arc(p.x * width, p.y * height, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    drawPoints(frame.pose, "rgba(148, 163, 184, 0.55)", 2.5);
    drawPoints(frame.leftHand, "#38bdf8", 3.5);
    drawPoints(frame.rightHand, "#f472b6", 3.5);
  }, []);

  // Chargement de MediaPipe + modèles (optionnels) + vocabulaire au montage.
  useEffect(() => {
    let cancelled = false;

    async function init() {
      try {
        const [loadedIsoMeta, loadedCtcMeta, loadedVocab] = await Promise.all([
          fetchJson<ModelMeta>("/models/labels.json"),
          fetchJson<CtcMeta>("/models/ctc_labels.json"),
          fetchJson<VocabularySign[]>("/vocabulary.json"),
        ]);

        const [holistic, classifier, ctcModel] = await Promise.all([
          createHolistic(),
          loadedIsoMeta
            ? loadClassifier("/models/sign_classifier.onnx", loadedIsoMeta)
            : Promise.resolve(null),
          loadedCtcMeta
            ? loadCtcModel("/models/ctc_classifier.onnx", loadedCtcMeta)
            : Promise.resolve(null),
        ]);

        if (cancelled) {
          holistic.close();
          await classifier?.dispose();
          await ctcModel?.dispose();
          return;
        }

        holisticRef.current = holistic;
        if (loadedVocab) setVocabulary(loadedVocab);
        if (loadedIsoMeta && classifier) {
          isoMetaRef.current = loadedIsoMeta;
          classifierRef.current = classifier;
          setIsoMeta(loadedIsoMeta);
        }
        if (loadedCtcMeta && ctcModel) {
          ctcMetaRef.current = loadedCtcMeta;
          ctcModelRef.current = ctcModel;
          setCtcMeta(loadedCtcMeta);
        }
        const initialMode: Mode = loadedIsoMeta
          ? "isolated"
          : loadedCtcMeta
            ? "continuous"
            : "collect";
        modeRef.current = initialMode;
        setMode(initialMode);
        setStatus("ready");
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
          setStatus("error");
        }
      }
    }
    void init();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
      holisticRef.current?.close();
      void classifierRef.current?.dispose();
      void ctcModelRef.current?.dispose();
    };
  }, []);

  const resetStream = useCallback(() => {
    bufferRef.current = [];
    frameCountRef.current = 0;
    lastVideoTimeRef.current = -1;
    pendingRef.current = [];
    pendingCountRef.current = 0;
    committedRef.current = [];
    setCommitted([]);
    setWindowSeq([]);
    setPredictions([]);
    recordingRef.current = false;
    recordFramesRef.current = [];
    setRecording(false);
    setRecordCount(0);
  }, []);

  const clearTranscript = useCallback(() => {
    bufferRef.current = [];
    frameCountRef.current = 0;
    pendingRef.current = [];
    pendingCountRef.current = 0;
    committedRef.current = [];
    setCommitted([]);
    setWindowSeq([]);
  }, []);

  const changeMode = useCallback(
    (next: Mode) => {
      if (next === modeRef.current) return;
      modeRef.current = next;
      setMode(next);
      resetStream();
      setCollectNotice(null);
    },
    [resetStream],
  );

  const finishRecording = useCallback(() => {
    if (!recordingRef.current) return;
    recordingRef.current = false;
    setRecording(false);
    const meta = recordMetaRef.current;
    const frames = recordFramesRef.current;
    if (!meta || frames.length < MIN_RECORD_FRAMES) {
      setCollectNotice(
        `Enregistrement trop court (minimum ${MIN_RECORD_FRAMES} frames). Réessayez.`,
      );
      recordFramesRef.current = [];
      setRecordCount(0);
      return;
    }
    const elapsedSec = Math.max((performance.now() - recordStartRef.current) / 1000, 0.001);
    const fps = Math.round((frames.length / elapsedSec) * 10) / 10;
    setClip({
      version: 1,
      kind: meta.kind,
      gloss: meta.gloss,
      glosses: meta.glosses,
      created_at: new Date().toISOString(),
      fps,
      n_frames: frames.length,
      include_face: false,
      frames,
    });
    setCollectNotice(null);
    recordFramesRef.current = [];
  }, []);

  const runLoop = useCallback(() => {
    const tick = () => {
      const video = videoRef.current;
      const holistic = holisticRef.current;

      if (video && holistic && video.readyState >= 2 && video.videoWidth > 0) {
        // Une inférence MediaPipe par nouvelle frame vidéo.
        if (video.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = video.currentTime;
          const result = holistic.detectForVideo(video, performance.now());
          const frame = toLandmarkFrame(result);
          drawOverlay(frame, video.videoWidth, video.videoHeight);

          const nextHands = {
            left: frame.leftHand.length === HAND_COUNT,
            right: frame.rightHand.length === HAND_COUNT,
          };
          if (
            nextHands.left !== handsRef.current.left ||
            nextHands.right !== handsRef.current.right
          ) {
            handsRef.current = nextHands;
            setHands(nextHands);
          }

          const currentMode = modeRef.current;
          const metaIso = isoMetaRef.current;
          const metaCtc = ctcMetaRef.current;

          if (currentMode === "isolated" && metaIso && classifierRef.current) {
            const features = frameToFeatures(frame, metaIso.use_face);
            pushFeature(bufferRef.current, features, ISO_WINDOW);
            frameCountRef.current += 1;

            if (
              bufferRef.current.length >= ISO_MIN_FRAMES &&
              !busyRef.current &&
              frameCountRef.current % INFER_EVERY === 0
            ) {
              if (!hasHand(bufferRef.current)) {
                setPredictions((prev) => (prev.length > 0 ? [] : prev));
              } else {
                busyRef.current = true;
                const flat = prepareWindow(
                  bufferRef.current,
                  metaIso.n_frames,
                  metaIso.harmonized ?? false,
                );
                classifierRef.current
                  .predict(flat)
                  .then((preds) => {
                    if (modeRef.current === "isolated") setPredictions(preds.slice(0, TOP_K));
                  })
                  .catch((err) => console.error("Inférence", err))
                  .finally(() => {
                    busyRef.current = false;
                  });
              }
            }
          } else if (currentMode === "continuous" && metaCtc && ctcModelRef.current) {
            const features = frameToFeatures(frame, metaCtc.use_face);
            // Buffer croissant (pas de glissement) : on n'ajoute plus rien
            // une fois la capacité max atteinte ; « Effacer la phrase » réinitialise.
            if (bufferRef.current.length < metaCtc.window_frames) {
              bufferRef.current.push(features);
            }
            frameCountRef.current += 1;
            const frames = bufferRef.current.length;

            if (
              frames >= metaCtc.min_frames &&
              !busyRef.current &&
              frameCountRef.current % CTC_INFER_EVERY === 0
            ) {
              busyRef.current = true;
              const flat = flattenFrames(bufferRef.current, metaCtc.input_dim);
              ctcModelRef.current
                .decode(flat, frames)
                .then((seq) => {
                  if (modeRef.current !== "continuous") return;
                  setWindowSeq(seq);
                  const merged = mergeTranscript(
                    committedRef.current,
                    pendingRef.current,
                    pendingCountRef.current,
                    seq,
                  );
                  pendingRef.current = merged.pending;
                  pendingCountRef.current = merged.count;
                  if (merged.appended.length > 0) {
                    committedRef.current = merged.committed;
                    setCommitted(merged.committed);
                  }
                })
                .catch((err) => console.error("Décodage CTC", err))
                .finally(() => {
                  busyRef.current = false;
                });
            }
          } else if (currentMode === "collect" && recordingRef.current) {
            const frames = recordFramesRef.current;
            frames.push(toCollectFrame(frame));
            const count = frames.length;
            if (count % 6 === 0) setRecordCount(count);
            if (count >= recordLimitRef.current) finishRecording();
          }
        }
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    cancelAnimationFrame(rafRef.current);
    rafRef.current = requestAnimationFrame(tick);
  }, [drawOverlay, finishRecording]);

  const startCamera = useCallback(async () => {
    if (!videoRef.current || !holisticRef.current) return;
    try {
      setError(null);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      video.srcObject = stream;
      await video.play();
      resetStream();
      setCameraOn(true);
      runLoop();
    } catch (err) {
      setError(`Caméra indisponible : ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [resetStream, runLoop]);

  const stopCamera = useCallback(() => {
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setCameraOn(false);
    resetStream();
  }, [resetStream]);

  // --- Collecte ---
  const startRecording = useCallback(() => {
    if (modeRef.current !== "collect") return;
    if (!cameraOn) {
      setCollectNotice("Activez d'abord la caméra.");
      return;
    }

    let meta: { kind: CollectKind; gloss: string | null; glosses: string[] };
    if (collectKind === "isolated") {
      const gloss = glossInput.trim().toUpperCase().replace(/\s+/g, "-");
      if (!gloss) {
        setCollectNotice("Saisissez le libellé du signe (ex. BONJOUR).");
        return;
      }
      meta = { kind: "isolated", gloss, glosses: [gloss] };
    } else {
      const glosses = glossesInput.trim().toUpperCase().split(/\s+/).filter(Boolean);
      if (glosses.length === 0) {
        setCollectNotice("Saisissez une ou plusieurs glosses (ex. BONJOUR MERCI).");
        return;
      }
      meta = { kind: "continuous", gloss: null, glosses };
    }

    recordMetaRef.current = meta;
    recordFramesRef.current = [];
    recordStartRef.current = performance.now();
    recordLimitRef.current =
      meta.kind === "isolated" ? RECORD_LIMIT_ISOLATED : RECORD_LIMIT_CONTINUOUS;
    recordingRef.current = true;
    setRecording(true);
    setRecordCount(0);
    setCollectNotice(null);
    setClip(null);
  }, [cameraOn, collectKind, glossInput, glossesInput]);

  const downloadClip = useCallback(() => {
    if (!clip) return;
    const labelPart = clip.kind === "isolated" ? (clip.gloss ?? "SIGNE") : clip.glosses.join("_");
    const prefix = clip.kind === "isolated" ? "sign" : "phrase";
    const stamp = clip.created_at.replace(/[:.]/g, "-");
    const filename = `${prefix}__${labelPart}__${stamp}.json`;
    const blob = new Blob([JSON.stringify(clip)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }, [clip]);

  const discardClip = useCallback(() => {
    setClip(null);
    setCollectNotice(null);
  }, []);

  const top = predictions[0];
  const confidence = top ? Math.round(top.prob * 100) : 0;
  const activeMeta = mode === "isolated" ? isoMeta : mode === "continuous" ? ctcMeta : null;

  return (
    <div className="app">
      <header>
        <h1>LSF Recognition</h1>
        <p className="subtitle">
          Démo temps réel — signes isolés, phrases continues et collecte de données
          (caméra → landmarks → ONNX)
        </p>
      </header>

      {status === "error" && (
        <div className="banner error">
          <strong>Impossible de charger la démo.</strong>
          <span>{error}</span>
        </div>
      )}

      <main className="layout">
        <section className="camera-card">
          <div className="video-wrapper">
            <video
              ref={videoRef}
              playsInline
              muted
              className={cameraOn ? "video" : "video hidden"}
            />
            <canvas ref={canvasRef} className="overlay" />
            {!cameraOn && (
              <div className="placeholder">
                {status === "loading" && <p>Chargement des modèles (MediaPipe + ONNX)…</p>}
                {status === "ready" && <p>Caméra désactivée</p>}
                {status === "error" && <p>Modèle indisponible</p>}
              </div>
            )}
          </div>

          <div className="controls">
            {!cameraOn ? (
              <button
                className="primary"
                onClick={() => void startCamera()}
                disabled={status !== "ready"}
              >
                {status === "loading" ? "Chargement…" : "Activer la caméra"}
              </button>
            ) : (
              <button className="secondary" onClick={stopCamera}>
                Couper la caméra
              </button>
            )}
            <div className="chips">
              <span className={`chip ${hands.left ? "on" : ""}`}>Main gauche</span>
              <span className={`chip ${hands.right ? "on" : ""}`}>Main droite</span>
            </div>
          </div>
        </section>

        <section className="result-card">
          <div className="mode-switch" role="tablist" aria-label="Mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "isolated"}
              className={`mode-button ${mode === "isolated" ? "active" : ""}`}
              onClick={() => changeMode("isolated")}
              disabled={!isoMeta}
            >
              Signe isolé
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "continuous"}
              className={`mode-button ${mode === "continuous" ? "active" : ""}`}
              onClick={() => changeMode("continuous")}
              disabled={!ctcMeta}
            >
              Phrases
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "collect"}
              className={`mode-button ${mode === "collect" ? "active" : ""}`}
              onClick={() => changeMode("collect")}
            >
              Collecte
            </button>
          </div>

          {mode === "isolated" && (
            <>
              <h2>Signe reconnu</h2>
              {top ? (
                <>
                  <div className="gloss">{top.gloss}</div>
                  <div className="french">{top.fr}</div>
                  <div className="confidence">
                    <div className="confidence-bar">
                      <span style={{ width: `${confidence}%` }} />
                    </div>
                    <span className="confidence-value">{confidence} %</span>
                  </div>
                </>
              ) : (
                <p className="placeholder-text">
                  {cameraOn ? "Signez devant la caméra…" : "Activez la caméra puis signez."}
                </p>
              )}

              {predictions.length > 0 && (
                <div className="top-list">
                  <h3>Top {predictions.length}</h3>
                  {predictions.map((prediction) => (
                    <div className="top-row" key={prediction.gloss}>
                      <span className="top-gloss">{prediction.gloss}</span>
                      <span className="top-prob">
                        {(prediction.prob * 100).toFixed(1)} %
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}

          {mode === "continuous" && (
            <>
              <h2>Phrase reconnue</h2>
              {committed.length > 0 ? (
                <>
                  <div className="phrase">
                    {committed.map((g, i) => (
                      <span key={`${g}-${i}`}>
                        {ctcMeta?.gloss_fr[g] ?? g.toLowerCase()}
                        {i < committed.length - 1 ? " " : ""}
                      </span>
                    ))}
                  </div>
                  <div className="gloss-chips">
                    {committed.map((g, i) => (
                      <span className="gloss-chip" key={`${g}-${i}`}>
                        {g}
                      </span>
                    ))}
                  </div>
                </>
              ) : (
                <p className="placeholder-text">
                  {cameraOn
                    ? "Signez une phrase (2 à 4 signes)…"
                    : "Activez la caméra puis signez une phrase."}
                </p>
              )}

              {windowSeq.length > 0 && (
                <div className="window-decode">
                  <h3>Décodage courant</h3>
                  <div className="window-tokens">{windowSeq.join(" · ")}</div>
                </div>
              )}

              <p className="hint">
                Les signes sont ajoutés après confirmation. Environ 10 s maximum par phrase
                (buffer de {ctcMeta?.window_frames ?? 0} frames) — effacez pour recommencer.
              </p>

              <button
                type="button"
                className="secondary small"
                onClick={clearTranscript}
                disabled={committed.length === 0 && windowSeq.length === 0}
              >
                Effacer la phrase
              </button>
            </>
          )}

          {mode === "collect" && (
            <>
              <h2>Collecte de données</h2>
              <p className="hint">
                Enregistrez un signe ou une phrase : les landmarks sont capturés dans le
                navigateur et téléchargeables en JSON, puis importés avec <code>lsf import</code>.
              </p>

              <div className="form-row">
                <label htmlFor="collect-kind">Type</label>
                <select
                  id="collect-kind"
                  value={collectKind}
                  onChange={(event) => setCollectKind(event.target.value as CollectKind)}
                  disabled={recording}
                >
                  <option value="isolated">Signe isolé</option>
                  <option value="continuous">Phrase continue</option>
                </select>
              </div>

              {collectKind === "isolated" ? (
                <div className="form-row">
                  <label htmlFor="gloss-input">Libellé (gloss)</label>
                  <input
                    id="gloss-input"
                    list="gloss-list"
                    value={glossInput}
                    onChange={(event) => setGlossInput(event.target.value)}
                    placeholder="Ex. BONJOUR"
                    disabled={recording}
                  />
                  <datalist id="gloss-list">
                    {vocabulary.map((sign) => (
                      <option key={sign.gloss} value={sign.gloss}>
                        {sign.fr}
                      </option>
                    ))}
                  </datalist>
                </div>
              ) : (
                <div className="form-row">
                  <label htmlFor="glosses-input">Glosses (séparées par des espaces)</label>
                  <input
                    id="glosses-input"
                    value={glossesInput}
                    onChange={(event) => setGlossesInput(event.target.value)}
                    placeholder="Ex. BONJOUR MERCI OUI"
                    disabled={recording}
                  />
                </div>
              )}

              {!recording ? (
                <button
                  type="button"
                  className="primary"
                  onClick={startRecording}
                  disabled={!cameraOn}
                >
                  {clip ? "Nouvel enregistrement" : "Enregistrer"}
                </button>
              ) : (
                <button type="button" className="danger" onClick={finishRecording}>
                  ■ Arrêter ({recordCount} frames)
                </button>
              )}

              {collectNotice && <p className="notice">{collectNotice}</p>}

              {clip && (
                <div className="clip-card">
                  <h3>Clip prêt</h3>
                  <p className="clip-label">
                    {clip.kind === "isolated"
                      ? `Signe : ${clip.gloss}`
                      : `Phrase : ${clip.glosses.join(" · ")}`}
                  </p>
                  <p className="clip-meta">
                    {clip.n_frames} frames ·{" "}
                    {(clip.n_frames / Math.max(clip.fps, 1)).toFixed(1)} s · {clip.fps} fps
                  </p>
                  <div className="clip-actions">
                    <button type="button" className="primary" onClick={downloadClip}>
                      Télécharger le JSON
                    </button>
                    <button type="button" className="secondary" onClick={discardClip}>
                      Jeter
                    </button>
                  </div>
                </div>
              )}

              <p className="hint">
                Placez les fichiers téléchargés dans <code>data/collected/</code>, puis lancez{" "}
                <code>lsf import --input data/collected</code> avant d'entraîner.
              </p>
            </>
          )}

          {activeMeta && (
            <footer className="meta">
              <span>{activeMeta.classes.length} classes</span>
              <span>
                {mode === "isolated"
                  ? `${isoMeta?.n_frames} frames`
                  : `${ctcMeta?.window_frames} frames max`}
              </span>
              <span>{activeMeta.input_dim} features</span>
            </footer>
          )}
        </section>
      </main>
    </div>
  );
}
