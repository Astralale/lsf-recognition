# Démo web — LSF Recognition (Phase 1)

Application React + TypeScript + Vite qui fait tourner **entièrement dans le navigateur** :

1. caméra (`getUserMedia`) → 2. **MediaPipe Holistic** (`@mediapipe/tasks-vision`) → landmarks
3. normalisation + features (mêmes calculs que le Python, `src/lib/features.ts`)
4. **ONNX Runtime Web** (`onnxruntime-web`) → `sign_classifier.onnx` → signe reconnu

Le rendu et l'inférence restent locaux : aucune image n'est envoyée à un serveur.

## Prérequis

- Node.js ≥ 20
- Un modèle exporté dans `web/public/models/` :
  - `sign_classifier.onnx`
  - `labels.json`

## Générer un modèle de démonstration

Sans vraies données LSF, on peut valider toute la chaîne avec le dataset synthétique
(5 faux signes : `BONJOUR`, `MERCI`, `OUI`, `NON`, `MANGER`). Depuis la racine du dépôt,
avec le venv Python activé :

```powershell
lsf synthetic --output data/synthetic
lsf train --input data/synthetic --output models/sign_classifier.pt `
  --onnx web/public/models/sign_classifier.onnx `
  --labels web/public/models/labels.json
```

Pour de vrais signes, remplacer `data/synthetic` par `data/processed` (issu de `lsf extract`).

## Lancer la démo

```powershell
npm install
npm run dev
```

Ouvrir <http://localhost:5173>, cliquer sur **Activer la caméra** et signer.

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
| `src/App.tsx` | caméra, boucle vidéo, buffer de `n_frames`, inférence, UI |
| `src/lib/holistic.ts` | création du `HolisticLandmarker` + conversion du résultat |
| `src/lib/features.ts` | normalisation épaules + vecteur de features (miroir de `lsf/features.py`) |
| `src/lib/classifier.ts` | session ONNX Runtime Web + softmax |
| `src/lib/types.ts` | types partagés |
