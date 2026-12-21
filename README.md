# LSF Recognition

Reconnaissance de la **Langue des Signes Française (LSF)** en temps réel : caméra → landmarks → modèle séquence → texte français.

> Objectif : démo web d'abord, reconnaissance de **signes isolés** comme socle, puis **phrases continues**.
> Le dictionnaire Français → LSF (avatar animé) est hors périmètre de ce dépôt.

## État du projet

- [x] **Phase 0** — socle : dépôt, environnement Python, vocabulaire v1, extraction des landmarks MediaPipe, normalisation, manifest, tests.
- [ ] **Phase 1** — reconnaissance de signes isolés en temps réel (entraînement + export ONNX + démo web React).
- [ ] **Phase 2** — reconnaissance continue (Transformer + CTC, glosses → français).
- [ ] **Phase 3** — robustesse et polish.

## Comment ça marche

```
[Entraînement — Python, hors-ligne]
   vidéos LSF ──► MediaPipe (landmarks) ──► séquences normalisées ──► Transformer + CTC ──► modele.onnx

[Démo web — navigateur]
   caméra ──► getUserMedia ──► MediaPipe Tasks (JS) ──► landmarks
        ──► ONNX Runtime Web ──► glosses ──► réordonnancement ──► texte français
```

Le « cerveau » est entraîné en Python puis exporté en **ONNX**, exécuté localement dans le navigateur. L'app et l'algo évoluent indépendamment.

## Stack

| Brique | Outils |
|---|---|
| Extraction landmarks | MediaPipe Holistic (Tasks API) |
| Entraînement (à venir) | PyTorch, Transformer + CTC |
| Export / inférence | ONNX / ONNX Runtime Web |
| Démo web (à venir) | React + TypeScript + Vite, MediaPipe Tasks JS |

## Installation

Prérequis : Python ≥ 3.10 (testé sur 3.12).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Utilisation

### 1. Préparer les vidéos

Le dossier `data/raw/` doit contenir **un sous-dossier par signe (gloss)**, avec les vidéos à l'intérieur :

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
# ou sans installer le package :
python scripts/extract_landmarks.py extract --input data/raw --output data/processed
```

Options : `--face` (inclure les landmarks du visage, 478 points avec MediaPipe 1.5+), `--max-frames N`, `--overwrite`.

Le modèle MediaPipe est téléchargé automatiquement dans `models/holistic_landmarker.task` s'il est absent.

**Sortie :**

```
data/processed/
├── manifest.jsonl                # 1 ligne par vidéo (gloss, frames, présence des mains…)
└── landmarks/
    └── <GLOSS>/<video>.npz       # tenseurs pose / left_hand / right_hand (/ face)
```

### 3. Consulter le vocabulaire

```powershell
lsf vocab
lsf vocab --json
```

## Vocabulaire v1

`config/vocabulary.yaml` définit **69 signes** utilitaires (glosses en majuscules + sens français), répartis en 8 catégories : politesse, personnes, verbes, temps, questions, quotidien, états, couleurs.

## Format des landmarks

Chaque échantillon `.npz` contient :

| Clé | Forme | Description |
|---|---|---|
| `pose` | `(T, 33, 3)` | posture (MediaPipe Pose) |
| `left_hand` | `(T, 21, 3)` | main gauche |
| `right_hand` | `(T, 21, 3)` | main droite |
| `face` *(optionnel)* | `(T, 478, 3)` | visage (si `--face` ; 468 si version MediaPipe antérieure) |

- Les points non détectés valent `NaN`.
- **Normalisation** (`lsf.normalize.normalize`) : chaque frame est recentrée sur le milieu des épaules et mise à l'échelle par la largeur d'épaules → invariant à la position/taille du signeur.

## Structure du dépôt

```
lsf-recognition/
├── config/vocabulary.yaml      # vocabulaire de référence (glosses → français)
├── data/raw/                   # vidéos brutes (<GLOSS>/*.mp4) — non versionnées
├── data/processed/             # landmarks .npz + manifest.jsonl — non versionnés
├── models/                     # modèles téléchargés (.task, .onnx) — non versionnés
├── scripts/extract_landmarks.py
├── src/lsf/
│   ├── schema.py               # schéma + LandmarkSequence (save/load/presence)
│   ├── normalize.py            # normalisation épaules
│   ├── extract.py              # MediaPipe Holistic + découverte des vidéos
│   ├── vocabulary.py           # chargement du vocabulaire
│   └── cli.py                  # commandes `lsf extract`, `lsf vocab`
└── tests/
```

## Tests

```powershell
pytest
```

## Feuille de route

- **Phase 1** : classifieur de signes isolés (encodeur de frames + Transformer + pooling), export ONNX, démo web React + MediaPipe Tasks.
- **Phase 2** : reconnaissance continue (Transformer + CTC), pré-entraînement DGS (PHOENIX-2014T) puis fine-tuning LSF, couche glosses → français.
- **Phase 3** : robustesse multi-signeurs, quantization, cas limites.

Voir le plan détaillé : `plan-reconnaissance-lsf.md`.
