export interface Landmark3D {
  x: number;
  y: number;
  z: number;
}

/** Landmarks d'une frame (listes vides si le groupe n'est pas détecté). */
export interface LandmarkFrame {
  pose: Landmark3D[];
  leftHand: Landmark3D[];
  rightHand: Landmark3D[];
  face?: Landmark3D[];
}

export interface Prediction {
  gloss: string;
  fr: string;
  prob: number;
}

/** Métadonnées écrites par `lsf export` à côté du modèle ONNX. */
export interface ModelMeta {
  classes: string[];
  gloss_fr: Record<string, string>;
  n_frames: number;
  input_dim: number;
  use_face: boolean;
  feature_layout: string;
  /** Le modèle attend des landmarks alignés (voir `lib/preprocess.ts`). */
  harmonized?: boolean;
}

/** Frame exportée par l'onglet Collecte (clés snake_case = format Python). */
export interface CollectFrame {
  pose: Landmark3D[];
  left_hand: Landmark3D[];
  right_hand: Landmark3D[];
}

/** Clip JSON téléchargé par l'onglet Collecte, importé par `lsf import`. */
export interface CollectedClip {
  version: number;
  kind: "isolated" | "continuous";
  gloss: string | null;
  glosses: string[];
  created_at: string;
  fps: number;
  n_frames: number;
  include_face: boolean;
  frames: CollectFrame[];
}

export interface VocabularySign {
  gloss: string;
  fr: string;
  category: string;
}
