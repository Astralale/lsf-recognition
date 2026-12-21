import { useCallback, useEffect, useRef, useState } from "react";
import type { HolisticLandmarker } from "@mediapipe/tasks-vision";
import { loadClassifier, type SignClassifier } from "./lib/classifier";
import { frameToFeatures, HAND_COUNT } from "./lib/features";
import { createHolistic, toLandmarkFrame } from "./lib/holistic";
import type { LandmarkFrame, ModelMeta, Prediction } from "./lib/types";

const INFER_EVERY = 2;
const TOP_K = 3;

type Status = "loading" | "ready" | "error";

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const classifierRef = useRef<SignClassifier | null>(null);
  const holisticRef = useRef<HolisticLandmarker | null>(null);
  const metaRef = useRef<ModelMeta | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const bufferRef = useRef<Float32Array[]>([]);
  const busyRef = useRef(false);
  const frameCountRef = useRef(0);
  const lastVideoTimeRef = useRef(-1);
  const handsRef = useRef({ left: false, right: false });

  const [status, setStatus] = useState<Status>("loading");
  const [error, setError] = useState<string | null>(null);
  const [meta, setMeta] = useState<ModelMeta | null>(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [hands, setHands] = useState({ left: false, right: false });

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

  // Chargement des modèles (ONNX + MediaPipe) au montage.
  useEffect(() => {
    let cancelled = false;

    async function init() {
      try {
        const response = await fetch("/models/labels.json", { cache: "no-store" });
        if (!response.ok) {
          throw new Error(
            "Modèle introuvable dans web/public/models/. Générez-le avec `lsf synthetic` puis `lsf train ... --onnx web/public/models/sign_classifier.onnx --labels web/public/models/labels.json`.",
          );
        }
        const loadedMeta = (await response.json()) as ModelMeta;
        const [classifier, holistic] = await Promise.all([
          loadClassifier("/models/sign_classifier.onnx", loadedMeta),
          createHolistic(),
        ]);
        if (cancelled) {
          await classifier.dispose();
          holistic.close();
          return;
        }
        classifierRef.current = classifier;
        holisticRef.current = holistic;
        metaRef.current = loadedMeta;
        setMeta(loadedMeta);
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
    };
  }, []);

  const runLoop = useCallback(() => {
    const tick = () => {
      const video = videoRef.current;
      const holistic = holisticRef.current;
      const classifier = classifierRef.current;
      const currentMeta = metaRef.current;

      if (
        video &&
        holistic &&
        classifier &&
        currentMeta &&
        video.readyState >= 2 &&
        video.videoWidth > 0
      ) {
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

          const features = frameToFeatures(frame, currentMeta.use_face);
          const buffer = bufferRef.current;
          buffer.push(features);
          if (buffer.length > currentMeta.n_frames) buffer.shift();
          frameCountRef.current += 1;

          if (
            buffer.length === currentMeta.n_frames &&
            !busyRef.current &&
            frameCountRef.current % INFER_EVERY === 0
          ) {
            busyRef.current = true;
            const flat = new Float32Array(currentMeta.n_frames * currentMeta.input_dim);
            buffer.forEach((frameFeatures, index) => {
              flat.set(frameFeatures, index * currentMeta.input_dim);
            });
            classifier
              .predict(flat)
              .then((preds) => setPredictions(preds.slice(0, TOP_K)))
              .catch((err) => console.error("Inférence", err))
              .finally(() => {
                busyRef.current = false;
              });
          }
        }
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    cancelAnimationFrame(rafRef.current);
    rafRef.current = requestAnimationFrame(tick);
  }, [drawOverlay]);

  const startCamera = useCallback(async () => {
    if (!videoRef.current || !holisticRef.current || !classifierRef.current) return;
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
      bufferRef.current = [];
      frameCountRef.current = 0;
      lastVideoTimeRef.current = -1;
      setPredictions([]);
      setCameraOn(true);
      runLoop();
    } catch (err) {
      setError(`Caméra indisponible : ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [runLoop]);

  const stopCamera = useCallback(() => {
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    bufferRef.current = [];
    setCameraOn(false);
    setPredictions([]);
  }, []);

  const top = predictions[0];
  const confidence = top ? Math.round(top.prob * 100) : 0;

  return (
    <div className="app">
      <header>
        <h1>LSF Recognition</h1>
        <p className="subtitle">
          Démo temps réel — reconnaissance de signes isolés (caméra → landmarks → ONNX)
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
                  <span className="top-prob">{(prediction.prob * 100).toFixed(1)} %</span>
                </div>
              ))}
            </div>
          )}

          {meta && (
            <footer className="meta">
              <span>{meta.classes.length} classes</span>
              <span>{meta.n_frames} frames</span>
              <span>{meta.input_dim} features</span>
            </footer>
          )}
        </section>
      </main>
    </div>
  );
}
