import * as ort from "onnxruntime-web";
import { greedyDecode, type CtcMeta } from "./ctc-decode";

/** Doit correspondre à la version de `onnxruntime-web` dans package.json. */
const ORT_WEB_VERSION = "1.31.1";

export interface CtcModel {
  /** Décode les `frames` premières frames de `features` (taille frames * input_dim). */
  decode(features: Float32Array, frames: number): Promise<string[]>;
  dispose(): Promise<void>;
}

export async function loadCtcModel(modelUrl: string, meta: CtcMeta): Promise<CtcModel> {
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_WEB_VERSION}/dist/`;
  ort.env.wasm.numThreads = 1;

  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const vocabSize = meta.classes.length + 1;

  return {
    async decode(features: Float32Array, frames: number): Promise<string[]> {
      if (frames < 1 || frames > meta.max_frames) {
        throw new Error(`Nombre de frames invalide : ${frames} (max ${meta.max_frames})`);
      }
      if (features.length !== frames * meta.input_dim) {
        throw new Error(
          `Taille de features inattendue : ${features.length} (attendu ${frames * meta.input_dim})`,
        );
      }
      const tensor = new ort.Tensor("float32", features, [1, frames, meta.input_dim]);
      const outputs = await session.run({ [inputName]: tensor });
      const logits = outputs[outputName].data as Float32Array;
      // Le modèle sous-échantillonne le temps (×4) : le nombre de pas de
      // sortie est logits.length / vocabSize (soit ceil(frames / 4)).
      const outputFrames = logits.length / vocabSize;
      return greedyDecode(logits, outputFrames, vocabSize, meta.classes, meta.blank_index);
    },
    async dispose(): Promise<void> {
      await session.release();
    },
  };
}
