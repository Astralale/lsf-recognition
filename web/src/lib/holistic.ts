import { FilesetResolver, HolisticLandmarker } from "@mediapipe/tasks-vision";
import type { HolisticLandmarkerResult } from "@mediapipe/tasks-vision";
import type { Landmark3D, LandmarkFrame } from "./types";

export const TASKS_VISION_VERSION = "1.5.0";
export const HOLISTIC_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task";

export async function createHolistic(): Promise<HolisticLandmarker> {
  const vision = await FilesetResolver.forVisionTasks(
    `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VISION_VERSION}/wasm`,
  );
  return HolisticLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: HOLISTIC_MODEL_URL,
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    outputFaceBlendshapes: false,
    outputPoseSegmentationMasks: false,
  });
}

function toPoints(detections: Landmark3D[][] | undefined): Landmark3D[] {
  // MediaPipe Tasks renvoie une liste de détections (une par personne) ;
  // on ne garde que la première.
  const points = detections?.[0];
  if (!points) return [];
  return points.map((p) => ({ x: p.x, y: p.y, z: p.z }));
}

/** Convertit le résultat MediaPipe (détections imbriquées) en LandmarkFrame. */
export function toLandmarkFrame(result: HolisticLandmarkerResult): LandmarkFrame {
  return {
    pose: toPoints(result.poseLandmarks),
    leftHand: toPoints(result.leftHandLandmarks),
    rightHand: toPoints(result.rightHandLandmarks),
    face: toPoints(result.faceLandmarks),
  };
}
