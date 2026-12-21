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
}
