/**
 * Décodage CTC et fusion de transcription pour le mode « phrases continues ».
 * Fonctions pures (aucune dépendance ONNX / DOM) pour être testables isolément.
 */

export interface CtcMeta {
  type: "ctc";
  classes: string[];
  gloss_fr: Record<string, string>;
  input_dim: number;
  blank_index: number;
  max_frames: number;
  /** Taille max du buffer de frames accumulées (buffer croissant). */
  window_frames: number;
  min_frames: number;
  use_face: boolean;
  feature_layout: string;
}

/** Nombre de décodages identiques consécutifs avant de valider un nouveau signe. */
export const CONFIRMATIONS_REQUIRED = 3;

/**
 * Décodage CTC glouton sur les logits d'une séquence.
 *
 * @param logits     tableau plat de taille `frames * vocabSize`
 * @param frames     nombre de pas de temps en sortie du modèle (T / 4)
 * @param vocabSize  nombre de sorties du modèle (classes + blank)
 * @param classes    glosses indexées 1..C (index 0 = blank)
 * @param blankIndex doit valoir 0
 */
export function greedyDecode(
  logits: Float32Array,
  frames: number,
  vocabSize: number,
  classes: string[],
  blankIndex: number,
): string[] {
  if (blankIndex !== 0) {
    throw new Error("blank_index doit valoir 0 (classes indexées 1..C)");
  }
  const decoded: string[] = [];
  let prev = -1;
  for (let t = 0; t < frames; t++) {
    const offset = t * vocabSize;
    let best = 0;
    let bestValue = logits[offset];
    for (let v = 1; v < vocabSize; v++) {
      const value = logits[offset + v];
      if (value > bestValue) {
        bestValue = value;
        best = v;
      }
    }
    // Collapse des répétitions puis suppression du blank.
    if (best !== prev && best !== blankIndex) {
      decoded.push(classes[best - 1]);
    }
    prev = best;
  }
  return decoded;
}

export interface TranscriptState {
  committed: string[];
  pending: string[];
  /** Nombre de décodages consécutifs où `pending` est resté identique. */
  count: number;
  /** Tokens ajoutés à la transcription par cet appel (vide si rien de stable). */
  appended: string[];
}

/**
 * Fusionne le décodage courant du buffer avec la transcription déjà validée.
 *
 * Le buffer grandit (le décodage porte sur tout l'historique), donc les tokens
 * déjà commités restent en tête du décodage : on cherche le plus grand
 * recouvrement entre la fin de `committed` et le début de `seq`. Ce qui suit
 * constitue les tokens candidats (`pending`). Un candidat n'est commité
 * qu'après `confirmations` décodages consécutifs identiques, pour éviter de
 * valider un signe partiel encore en cours d'exécution.
 */
export function mergeTranscript(
  committed: string[],
  pending: string[],
  count: number,
  seq: string[],
  confirmations: number = CONFIRMATIONS_REQUIRED,
): TranscriptState {
  let overlap = 0;
  const maxOverlap = Math.min(committed.length, seq.length);
  for (let k = maxOverlap; k > 0; k--) {
    let matches = true;
    for (let i = 0; i < k; i++) {
      if (committed[committed.length - k + i] !== seq[i]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      overlap = k;
      break;
    }
  }

  const fresh = seq.slice(overlap);
  if (fresh.length === 0) {
    return { committed, pending: [], count: 0, appended: [] };
  }

  const isSamePending =
    pending.length === fresh.length && pending.every((token, i) => token === fresh[i]);
  const nextCount = isSamePending ? count + 1 : 1;

  if (nextCount >= confirmations) {
    return {
      committed: [...committed, ...fresh],
      pending: [],
      count: 0,
      appended: fresh,
    };
  }
  return { committed, pending: fresh, count: nextCount, appended: [] };
}
