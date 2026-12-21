# LSF Recognition

Reconnaissance de la **Langue des Signes Française (LSF)** en temps réel : caméra → landmarks → modèle séquence → texte français.

> Objectif : démo web d'abord, reconnaissance de **signes isolés** comme socle, puis **phrases continues**.
> Le dictionnaire Français → LSF (avatar animé) est hors périmètre de ce dépôt.

## État du projet

- [x] **Phase 0** — socle : dépôt, environnement Python, vocabulaire v1, extraction des landmarks MediaPipe, normalisation, manifest, tests.
- [x] **Phase 1** — reconnaissance de signes isolés : features, dataset, Transformer + classifieur, entraînement, export ONNX, prédiction locale, démo web React + MediaPipe + ONNX Runtime Web.
- [ ] **Phase 2** — reconnaissance continue (Transformer + CTC, glosses → français).
- [ ] **Phase 3** — robustesse et polish.

> ⚠️ **Phase 1 validée sur données synthétiques** (5 faux signes) : tout le pipeline
> entraînement → ONNX → navigateur fonctionne de bout en bout. Pour de vrais signes LSF,
> il faut fournir de vraies vidéos dans `data/raw/<GLOSS>/` puis relancer `extract` + `train`
> (voir « Données réelles » plus bas).

## Comment ça marche

```
[Entraînement — Python, hors-ligne]
   vidéos LSF ──► MediaPipe (landmarks) ──► features (T, 228) ──► Transformer + classifieur
        ──► checkpoint PyTorch ──► export ONNX + labels.json

[Démo web — navigateur, 100 % local]
   caméra ──► getUserMedia ──► MediaPipe Tasks JS (Holistic) ──► landmarks
        ──► features (mêmes calculs que Python) ──► ONNX Runtime Web ──► signe reconnu
```

## Stack

| Brique | Outils |
|---|---|
| Extraction landmarks | MediaPipe Holistic (Tasks API, Python & JS) |
| Entraînement | PyTorch, Transformer encoder maison + pooling + classifieur |
| Export / inférence | ONNX / ONNX Runtime (Web) |
| Démo web | React 19 + TypeScript + Vite, `@mediapipe/tasks-vision`, `onnxruntime-web` |

## Installation

Prérequis : Python ≥ 3.10 (testé sur 3.12), Node.js ≥ 20 pour la démo web.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,train]"       # ou ".[dev]" puis torch CPU :
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install onnx onnxruntime
```

## Utilisation (Python)

### 1. Préparer les vidéos

Le dossier `data/raw/` contient **un sous-dossier par signe (gloss)**, avec les vidéos à l'intérieur :

```
data/raw/
├── BONJOUR/
│   ├── signeur1_01.mp4
│   └── signeur2_01.mp4
├── MERCI/
│   └── signeur1_01.mp4
└── ...
```

### 2. Extraire les landmarks

```powershell
lsf extract --input data/raw --output data/processed
```

Options : `--face` (inclure les landmarks du visage), `--max-frames N`, `--overwrite`.
Le modèle MediaPipe est téléchargé automatiquement dans `models/`.

**Sortie :** `data/processed/manifest.jsonl` + `data/processed/landmarks/<GLOSS>/*.npz`.

### 3. Entraîner et exporter

```powershell
lsf train --input data/processed --output models/sign_classifier.pt `
  --onnx models/sign_classifier.onnx --labels models/labels.json
```

Options utiles : `--epochs`, `--batch-size`, `--lr`, `--n-frames` (défaut 32), `--d-model`,
`--n-heads`, `--n-layers`, `--val-fraction`, `--seed`, `--use-face`.
Le découpage train/val est stratifié par gloss (split aléatoire : pour de vraies données,
prévoir un split par signeur).

**Sortie :** checkpoint `.pt`, `*.metrics.json` (accuracies, matrice de confusion), et si
`--onnx` est fourni : modèle `.onnx` + `labels.json` (classes, traduction française, `n_frames`).

### 4. Prédire localement sur un `.npz`

```powershell
lsf predict --checkpoint models/sign_classifier.pt --input data/processed/landmarks/BONJOUR/sample.npz
```

### 5. Vocabulaire

```powershell
lsf vocab          # ou lsf vocab --json
```

`config/vocabulary.yaml` : **69 signes** utilitaires (glosses + sens français), 8 catégories.

### 6. Dataset synthétique (validation technique)

```powershell
lsf synthetic --output data/synthetic --samples 24
```

Génère 5 faux signes à trajectoires distinctes (`BONJOUR`, `MERCI`, `OUI`, `NON`, `MANGER`).
**Ce ne sont pas de vrais signes LSF** : uniquement pour tester le pipeline sans données réelles.

## Démo web

Voir `web/README.md`. En résumé, depuis la racine :

```powershell
# modèle de démo (synthétique)
lsf synthetic --output data/synthetic
lsf train --input data/synthetic --output web/public/models/sign_classifier.pt `
  --onnx web/public/models/sign_classifier.onnx --labels web/public/models/labels.json

cd web
npm install
npm run dev        # http://localhost:5173
```

La démo charge MediaPipe (wasm + modèle Holistic) et ONNX Runtime (wasm) depuis des CDN.
Pour de vrais signes, remplacer `data/synthetic` par `data/processed`.

## Format des landmarks et features

Chaque échantillon `.npz` contient :

| Clé | Forme | Description |
|---|---|---|
| `pose` | `(T, 33, 3)` | posture (MediaPipe Pose) |
| `left_hand` | `(T, 21, 3)` | main gauche |
| `right_hand` | `(T, 21, 3)` | main droite |
| `face` *(optionnel)* | `(T, 478, 3)` | visage (si `--face` ; 468 si MediaPipe antérieur) |

- Les points non détectés valent `NaN`.
- **Normalisation** : chaque frame est recentrée sur le milieu des épaules et mise à l'échelle
  par la largeur d'épaules (invariant position/taille du signeur).
- **Features par frame** (sans visage = 228 dims) : pour chaque groupe
  `pose`, `left_hand`, `right_hand` → coordonnées à plat (NaN→0) + indicateur de présence.
- **Modèle** : les séquences de longueur variable sont ré-échantillonnées à `n_frames` (32)
  puis passées à un Transformer (2 blocs, 128 dims, 4 têtes) avec pooling temporel.
- La normalisation et les features sont **réimplémentées à l'identique en TypeScript**
  (`web/src/lib/features.ts`) et vérifiées par un test de parité Python/JS.

## Structure du dépôt

```
lsf-recognition/
├── config/vocabulary.yaml      # vocabulaire de référence (glosses → français)
├── data/                       # vidéos / landmarks / synthétique — non versionnés
├── models/                     # modèles téléchargés / entraînés — non versionnés
├── scripts/extract_landmarks.py
├── src/lsf/
│   ├── schema.py               # schéma + LandmarkSequence (save/load/presence)
│   ├── normalize.py            # normalisation épaules
│   ├── extract.py              # MediaPipe Holistic + découverte des vidéos
│   ├── vocabulary.py           # chargement du vocabulaire
│   ├── features.py             # features par frame + resampling temporel
│   ├── dataset.py              # manifest, samples, split stratifié
│   ├── synthetic.py            # générateur de dataset synthétique
│   ├── model.py                # SignClassifier (Transformer maison) + checkpoint
│   ├── train.py                # entraînement, évaluation, matrice de confusion
│   ├── export.py               # export ONNX + labels.json + vérification
│   ├── predict.py              # inférence locale
│   └── cli.py                  # commandes `lsf` (extract, vocab, synthetic, train, export, predict)
├── tests/                      # 16 tests (normalisation, features, modèle, smoke train/export)
└── web/                        # démo React + TypeScript + Vite
    ├── src/App.tsx             # caméra, buffer, inférence, UI
    └── src/lib/                # holistic, features, classifier, types
```

## Tests

```powershell
pytest
```

## Feuille de route

- **Phase 2** : reconnaissance continue — corpus LSF continu (LSFB / collecte), pré-entraînement
  DGS (PHOENIX-2014T), Transformer + CTC, décodage fenêtre glissante, couche glosses → français.
- **Phase 3** : robustesse multi-signeurs, expressions non-manuelles (visage), quantization ONNX,
  cas limites, split par signeur.

Voir le plan détaillé : `plan-reconnaissance-lsf.md`.
