import type { Landmark3D, LandmarkFrame } from "./types";

export const POSE_COUNT = 33;
export const HAND_COUNT = 21;
export const FACE_COUNT = 478;

const LEFT_SHOULDER = 11;
const RIGHT_SHOULDER = 12;

/**
 * Dimension du vecteur de features par frame.
 * Doit rester identique à `lsf.features.feature_dim` côté Python.
 */
export function featureDim(useFace: boolean): number {
  const base = POSE_COUNT * 3 + 1 + 2 * (HAND_COUNT * 3 + 1); // 228
  return useFace ? base + FACE_COUNT * 3 + 1 : base;
}

/**
 * Normalisation identique au Python : recentrage sur le milieu des épaules,
 * échelle = largeur d'épaules 2D. Repli : centre 0, échelle 1.
 */
function normalizeFrame(frame: LandmarkFrame): LandmarkFrame {
  let cx = 0;
  let cy = 0;
  let cz = 0;
  let scale = 1;

  const left = frame.pose[LEFT_SHOULDER];
  const right = frame.pose[RIGHT_SHOULDER];
  if (frame.pose.length === POSE_COUNT && left && right) {
    const shoulderDistance = Math.hypot(left.x - right.x, left.y - right.y);
    if (Number.isFinite(shoulderDistance) && shoulderDistance > 1e-6) {
      cx = (left.x + right.x) / 2;
      cy = (left.y + right.y) / 2;
      cz = (left.z + right.z) / 2;
      scale = shoulderDistance;
    }
  }

  const apply = (points: Landmark3D[]): Landmark3D[] =>
    points.map((p) => ({
      x: (p.x - cx) / scale,
      y: (p.y - cy) / scale,
      z: (p.z - cz) / scale,
    }));

  return {
    pose: apply(frame.pose),
    leftHand: apply(frame.leftHand),
    rightHand: apply(frame.rightHand),
    face: frame.face ? apply(frame.face) : undefined,
  };
}

/**
 * Convertit les landmarks d'une frame en vecteur de features, dans le même
 * ordre que `lsf.features.sequence_to_features` :
 * pour chaque groupe → coordonnées à plat (NaN → 0) puis indicateur de présence.
 */
export function frameToFeatures(rawFrame: LandmarkFrame, useFace: boolean): Float32Array {
  const frame = normalizeFrame(rawFrame);
  const out = new Float32Array(featureDim(useFace));
  let offset = 0;

  const pushSlot = (points: Landmark3D[], expected: number) => {
    const present = points.length === expected;
    for (let i = 0; i < expected; i++) {
      if (present) {
        const p = points[i];
        out[offset++] = p.x;
        out[offset++] = p.y;
        out[offset++] = p.z;
      } else {
        out[offset++] = 0;
        out[offset++] = 0;
        out[offset++] = 0;
      }
    }
    out[offset++] = present ? 1 : 0;
  };

  pushSlot(frame.pose, POSE_COUNT);
  pushSlot(frame.leftHand, HAND_COUNT);
  pushSlot(frame.rightHand, HAND_COUNT);
  if (useFace) {
    pushSlot(frame.face ?? [], FACE_COUNT);
  }

  return out;
}
