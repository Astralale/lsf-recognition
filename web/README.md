# Démo web — LSF Recognition (Phases 1 & 2)

Application React + TypeScript + Vite qui fait tourner **entièrement dans le navigateur** :

1. caméra (`getUserMedia`) → 2. **MediaPipe Holistic** (`@mediapipe/tasks-vision`) → landmarks
3. normalisation + features (mêmes calculs que le Python, `src/lib/features.ts`)
4. **ONNX Runtime Web** (`onnxruntime-web`) → modèle ONNX → résultat affiché

Deux modes :

| Mode | Modèle | Comportement |
|---|---|---|
| **Signe isolé** | `sign_classifier.onnx` + `labels.json` | buffer de `n_frames` (32) → softmax → top-3 avec confiance |
| **Phrases continues** | `ctc_classifier.onnx` + `ctc_labels.json` | buffer croissant (max 320 frames ≈ 10 s) → décodage CTC glouton de tout l'historique → transcription stable (3 décodages identiques) |

Un onglet est désactivé si son modèle est absent. Le rendu et l'inférence restent locaux :
aucune image n'est envoyée à un serveur.

## Prérequis

- Node.js ≥ 20
- Modèle(s) dans `web/public/models/` :
  - isolé : `sign_classifier.onnx`, `labels.json`
  - continu : `ctc_classifier.onnx`, `ctc_labels.json`

## Générer les modèles de démonstration

Sans vraies données LSF, on valide toute la chaîne avec les datasets synthétiques
(5 faux signes : `BONJOUR`, `MERCI`, `OUI`, `NON`, `MANGER`). Depuis la racine du dépôt,
avec le venv Python activé :

```powershell
# Mode signe isolé
lsf synthetic --output data/synthetic
lsf train --input data/synthetic --output web/public/models/sign_classifier.pt `
  --onnx web/public/models/sign_classifier.onnx `
  --labels web/public/models/labels.json

# Mode phrases continues (CTC)
lsf synthetic-continuous --output data/synthetic_continuous
lsf train-ctc --input data/synthetic_continuous --output web/public/models/ctc_classifier.pt `
  --onnx web/public/models/ctc_classifier.onnx `
  --labels web/public/models/ctc_labels.json
```

> Le modèle CTC a un front-end convolutif qui sous-échantillonne le temps ×4 ; l'ONNX a un axe
> temps dynamique. Côté web, le décodage renvoie `logits.length / (classes + 1)` pas de temps.

> Ces modèles synthétiques ne reconnaissent **pas** de vrais signes LSF. Pour de vraies
> données, remplacer `data/synthetic` par `data/processed` (issu de `lsf extract`) et fournir
> un dataset continu annoté en glosses pour `train-ctc`.

## Lancer la démo

```powershell
npm install
npm run dev
```

Ouvrir <http://localhost:5173>, cliquer sur **Activer la caméra**, choisir l'onglet
**Signe isolé** ou **Phrases continues**, puis signer.

> La démo charge MediaPipe (wasm + modèle Holistic) et ONNX Runtime (wasm) depuis des CDN :
> une connexion internet est nécessaire au premier chargement.

## Build de production

```powershell
npm run build     # tsc --noEmit && vite build
npm run preview
```

## Fichiers clés

| Fichier | Rôle |
|---|---|
| `src/App.tsx` | caméra, boucle vidéo, buffers, inférence, bascule des deux modes, UI |
| `src/lib/holistic.ts` | création du `HolisticLandmarker` + conversion du résultat |
| `src/lib/features.ts` | normalisation épaules + vecteur de features (miroir de `lsf/features.py`) |
| `src/lib/classifier.ts` | ONNX Runtime Web + softmax (mode isolé) |
| `src/lib/ctc.ts` | session ONNX Runtime Web pour le modèle CTC (axe temps dynamique, sous-échantillonnage ×4) |
| `src/lib/ctc-decode.ts` | décodage CTC glouton + fusion stable de transcription (3 confirmations, pur, testable) |
| `src/lib/types.ts` | types partagés |
