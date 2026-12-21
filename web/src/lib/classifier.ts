import * as ort from "onnxruntime-web";
import type { ModelMeta, Prediction } from "./types";

/** Doit correspondre à la version de `onnxruntime-web` dans package.json. */
const ORT_WEB_VERSION = "1.31.1";

export interface SignClassifier {
  predict(features: Float32Array): Promise<Prediction[]>;
  dispose(): Promise<void>;
}

function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const probs = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  return probs;
}

export async function loadClassifier(
  modelUrl: string,
  meta: ModelMeta,
): Promise<SignClassifier> {
  // WASM servi depuis le CDN (version épinglée) ; mono-thread pour éviter
  // d'exiger les en-têtes COOP/COEP de SharedArrayBuffer.
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_WEB_VERSION}/dist/`;
  ort.env.wasm.numThreads = 1;

  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const expectedSize = meta.n_frames * meta.input_dim;

  return {
    async predict(features: Float32Array): Promise<Prediction[]> {
      if (features.length !== expectedSize) {
        throw new Error(
          `Taille de features inattendue : ${features.length} (attendu ${expectedSize})`,
        );
      }
      const tensor = new ort.Tensor("float32", features, [1, meta.n_frames, meta.input_dim]);
      const outputs = await session.run({ [inputName]: tensor });
      const logits = outputs[outputName].data as Float32Array;
      const probs = softmax(logits);

      return Array.from(probs)
        .map((prob, index) => {
          const gloss = meta.classes[index];
          return {
            gloss,
            fr: meta.gloss_fr[gloss] ?? gloss.toLowerCase(),
            prob,
          };
        })
        .sort((a, b) => b.prob - a.prob);
    },
    async dispose(): Promise<void> {
      await session.release();
    },
  };
}
