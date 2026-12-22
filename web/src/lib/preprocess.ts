/**
 * Prépare une fenêtre de features pour le modèle isolé, comme à l'entraînement :
 * recadrage sur le signe → alignement (si demandé) → ré-échantillonnage.
 * Miroir de `trim_to_active`, `harmonize_features` et `resample_features`
 * (`src/lsf/features.py`), vérifié par `tests/test_web_parity.py`.
 */
import { HAND_COUNT, POSE_COUNT } from "./features.ts";

const LEGS_START = 23 * 3;
const LEGS_END = POSE_COUNT * 3;
const HAND_DIM = HAND_COUNT * 3;
const LEFT_START = POSE_COUNT * 3 + 1;
const LEFT_FLAG = LEFT_START + HAND_DIM;
const RIGHT_START = LEFT_FLAG + 1;
const RIGHT_FLAG = RIGHT_START + HAND_DIM;

/** Au moins une main détectée dans la fenêtre ? */
export function hasHand(frames: Float32Array[]): boolean {
  return frames.some((f) => f[LEFT_FLAG] > 0.5 || f[RIGHT_FLAG] > 0.5);
}

export function trimToActive(frames: Float32Array[], pad = 4, minFrames = 8): Float32Array[] {
  let first = -1;
  let last = -1;
  frames.forEach((f, i) => {
    if (f[LEFT_FLAG] > 0.5 || f[RIGHT_FLAG] > 0.5) {
      if (first < 0) first = i;
      last = i;
    }
  });
  if (first < 0) return frames;
  const start = Math.max(0, first - pad);
  const end = Math.min(frames.length, last + pad + 1);
  return end - start < minFrames ? frames : frames.slice(start, end);
}

export function harmonize(frames: Float32Array[]): Float32Array[] {
  const out = frames.map((f) => f.slice().fill(0, LEGS_START, LEGS_END));
  for (const [start, flag] of [
    [LEFT_START, LEFT_FLAG],
    [RIGHT_START, RIGHT_FLAG],
  ]) {
    const seen: number[] = [];
    frames.forEach((f, i) => {
      if (f[flag] > 0.5) seen.push(i);
    });
    if (seen.length === 0 || seen.length === frames.length) continue;
    let k = 0; // dernière détection à gauche (ou la première s'il n'y en a pas)
    for (let i = 0; i < out.length; i++) {
      while (k + 1 < seen.length && seen[k + 1] <= i) k++;
      const a = seen[k];
      const b = i > a && k + 1 < seen.length ? seen[k + 1] : a;
      const w = b > a ? (i - a) / (b - a) : 0;
      for (let j = start; j < flag; j++) {
        out[i][j] = frames[a][j] * (1 - w) + frames[b][j] * w;
      }
      out[i][flag] = 1;
    }
  }
  return out;
}

/** Ré-échantillonnage linéaire ; retourne les `nFrames` frames mises à plat. */
export function resample(frames: Float32Array[], nFrames: number): Float32Array {
  const dim = frames[0].length;
  const flat = new Float32Array(nFrames * dim);
  for (let i = 0; i < nFrames; i++) {
    const pos = nFrames > 1 ? (i * (frames.length - 1)) / (nFrames - 1) : 0;
    const a = Math.min(Math.floor(pos), frames.length - 1);
    const b = Math.min(a + 1, frames.length - 1);
    const w = pos - a;
    for (let j = 0; j < dim; j++) {
      flat[i * dim + j] = frames[a][j] * (1 - w) + frames[b][j] * w;
    }
  }
  return flat;
}

export function prepareWindow(
  frames: Float32Array[],
  nFrames: number,
  harmonized: boolean,
): Float32Array {
  const trimmed = trimToActive(frames);
  return resample(harmonized ? harmonize(trimmed) : trimmed, nFrames);
}
