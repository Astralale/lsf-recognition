# LSF Recognition

Reconnaissance de la **Langue des Signes Française (LSF)** en temps réel : caméra → landmarks → modèle séquence → texte français.

> Objectif : démo web d'abord, reconnaissance de **signes isolés** comme socle, puis **phrases continues**.
> Le dictionnaire Français → LSF (avatar animé) est hors périmètre de ce dépôt.

## État du projet

- [x] **Phase 0** — socle : dépôt, environnement Python, vocabulaire v1, extraction des landmarks MediaPipe, normalisation, manifest, tests.
- [x] **Phase 1** — reconnaissance de signes isolés : features, dataset, Transformer + classifieur, entraînement, export ONNX, prédiction locale, démo web React + MediaPipe + ONNX Runtime Web.
- [x] **Phase 2** — reconnaissance continue : phrases synthétiques, Transformer + **CTC**, décodage glouton, export ONNX à temps dynamique, mode « Phrases continues » dans la démo web (fenêtre glissante + transcription stable).
- [ ] **Phase 3** — robustesse et polish (vraies données LSF, multi-signeurs, visage, quantization).

> ⚠️ **Phases 1 et 2 validées sur données synthétiques** (5 faux signes et phrases de 2–4 signes) :
> tout le pipeline entraînement → ONNX → navigateur fonctionne de bout en bout. Pour de vrais
> signes LSF, il faut fournir de vraies vidéos dans `data/raw/<GLOSS>/` puis relancer
> `extract` + `train` / `train-ctc`.

## Comment ça marche

```
[Entraînement — Python, hors-ligne]
   vidéos LSF ──► MediaPipe (landmarks) ──► features (T, 228)
        ├─► signes isolés : Transformer + classifieur (softmax)
        └─► phrases continues : Transformer + CTC (logits T × (C+1), blank=0)
        ──► checkpoints PyTorch ──► export ONNX + labels.json

[Démo web — navigateur, 100 % local]
   caméra ──► getUserMedia ──► MediaPipe Tasks JS (Holistic) ──► landmarks
        ──► features (mêmes calculs que Python) ──► ONNX Runtime Web
             ├─ mode « Signe isolé »  : softmax → signe reconnu
             └─ mode « Phrases continues » : CTC glouton + fenêtre glissante → phrase française
```

## Stack

| Brique | Outils |
|---|---|
| Extraction landmarks | MediaPipe Holistic (Tasks API, Python & JS) |
| Entraînement | PyTorch, Transformer encoder maison + pooling/classifieur (isolé) ou tête CTC (continu) |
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

### 7. Reconnaissance continue (CTC)

```powershell
# dataset continu synthétique : phrases uniques de 2 à 4 signes (repos entre les signes)
lsf synthetic-continuous --output data/synthetic_continuous --phrases 200

# entraînement Transformer + CTC + export ONNX (défauts : 150 epochs, batch 16, lr 2e-3)
lsf train-ctc --input data/synthetic_continuous --output models/ctc_classifier.pt `
  --onnx models/ctc_classifier.onnx --labels models/ctc_labels.json

# ré-exporter un checkpoint sans ré-entraîner
lsf export-ctc --checkpoint models/ctc_classifier.pt --onnx models/ctc_classifier.onnx --labels models/ctc_labels.json

# décodage d'une séquence .npz complète
lsf predict-ctc --checkpoint models/ctc_classifier.pt --input data/synthetic_continuous/landmarks/phrase_0000.npz
```

- **Architecture** : front-end convolutif temporel (2 × `Conv1d`, stride 2 → **sous-échantillonnage ×4**,
  capte les motifs de mouvement locaux) → embedding positionnel → blocs Transformer → tête linéaire.
- Le modèle produit des logits `(ceil(T/4), C+1)` : **index 0 = blank CTC**, index 1..C = classes.
- Perte `CTCLoss(blank=0, zero_infinity=True)`, décodage glouton (collapse des répétitions + suppression du blank).
- L'export ONNX a un **axe temps dynamique** (`input` et `logits` en `[batch, time, …]`).
- `ctc_labels.json` contient `type: "ctc"`, `blank_index: 0`, `window_frames` (320 = `max_frames`), `min_frames` (24).
- Dans la démo web, le buffer de frames **grandit** jusqu'à 320 frames (~10 s) et le modèle décode
  tout l'historique à chaque inférence. Les tokens candidats sont fusionnés par recouvrement et
  un signe n'est ajouté à la phrase qu'après **3 décodages consécutifs identiques**
  (`web/src/lib/ctc-decode.ts`, fonction `mergeTranscript`) — cela élimine les faux signes
  décodés sur un signe encore en cours. Le bouton « Effacer la phrase » vide le buffer.

## Résultats (dataset synthétique)

| Modèle | Validation | Remarque |
|---|---|---|
| Isolé (`SignClassifier`) | **acc 1.000** (25 échantillons) | 5 classes, 120 échantillons |
| Continu (`ContinuousSignClassifier` + CTC) | **phrase acc 0.975**, **gloss error rate 0.007** (40 phrases) | 160 phrases train / 40 val |
| Décodage streaming simulé (confirmations ×3, 30 phrases longues) | **30/30 exactes** | buffer croissant + frames de repos |

> Ces chiffres mesurent la validité du **pipeline** sur des données synthétiques ; ils ne
> préjugent pas des performances sur de vrais signes LSF.

## Démo web

Voir `web/README.md`. En résumé, depuis la racine :

```powershell
# modèle isolé de démo (synthétique)
lsf synthetic --output data/synthetic
lsf train --input data/synthetic --output web/public/models/sign_classifier.pt `
  --onnx web/public/models/sign_classifier.onnx --labels web/public/models/labels.json

# modèle continu de démo (synthétique)
lsf synthetic-continuous --output data/synthetic_continuous
lsf train-ctc --input data/synthetic_continuous --output web/public/models/ctc_classifier.pt `
  --onnx web/public/models/ctc_classifier.onnx --labels web/public/models/ctc_labels.json

cd web
npm install
npm run dev        # http://localhost:5173
```

La démo propose deux onglets : **Signe isolé** et **Phrases continues** (un onglet est désactivé
si son modèle est absent). Elle charge MediaPipe (wasm + modèle Holistic) et ONNX Runtime (wasm)
depuis des CDN. Pour de vrais signes, remplacer `data/synthetic*` par `data/processed` (et un
dataset continu annoté en glosses pour `train-ctc`).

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
│   ├── ctc_data.py             # chargement / split des phrases continues
│   ├── ctc_model.py            # ContinuousSignClassifier + décodage glouton + checkpoint
│   ├── ctc_train.py            # entraînement CTC, évaluation (phrase acc, gloss error rate)
│   ├── export.py               # export ONNX isolé + CTC + labels.json + vérification
│   ├── predict.py              # inférence locale (isolé + continu)
│   └── cli.py                  # commandes `lsf` (extract, vocab, synthetic*, train*, export, predict*)
├── tests/                      # 21 tests (normalisation, features, modèle, smoke train/export, CTC)
└── web/                        # démo React + TypeScript + Vite
    ├── src/App.tsx             # caméra, buffer, inférence, UI (modes isolé / continu)
    └── src/lib/                # holistic, features, classifier, ctc, ctc-decode, types
```

## Tests

```powershell
pytest
```

## Feuille de route

- **Données réelles** : collecter/annoter de vraies vidéos LSF (isolées + phrases continues),
  puis ré-entraîner les deux modèles ; pré-entraînement DGS (PHOENIX-2014T) et fine-tuning.
- **Phase 3** : robustesse multi-signeurs, expressions non-manuelles (visage), couche de
  réordonnancement glosses → français plus riche, quantization ONNX, cas limites, split par signeur.

Voir le plan détaillé : `plan-reconnaissance-lsf.md`.
