// Exécuté par tests/test_web_parity.py : lit un JSON sur stdin, écrit les features sur stdout.
import { readFileSync } from "node:fs";
import { frameToFeatures } from "../web/src/lib/features.ts";
import { prepareWindow } from "../web/src/lib/preprocess.ts";

const points = (rows) => rows.map(([x, y, z]) => ({ x, y, z }));
const { frames, n_frames: nFrames } = JSON.parse(readFileSync(0, "utf8"));
const features = frames.map((f) =>
  frameToFeatures(
    { pose: points(f.pose), leftHand: points(f.left_hand), rightHand: points(f.right_hand) },
    false,
  ),
);
process.stdout.write(
  JSON.stringify({
    raw: Array.from(prepareWindow(features, nFrames, false)),
    harmonized: Array.from(prepareWindow(features, nFrames, true)),
  }),
);
