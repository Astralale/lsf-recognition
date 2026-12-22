# LSF Recognition

Reconnaissance de la **Langue des Signes Française (LSF)** en temps réel : caméra → landmarks → modèle séquence → texte français.

> Objectif : démo web d'abord, reconnaissance de **signes isolés** comme socle, puis **phrases continues**.
> Le dictionnaire Français → LSF (avatar animé) est hors périmètre de ce dépôt.

## État du projet

- [x] **Phase 0** — socle : dépôt, environnement Python, vocabulaire v1, extraction des landmarks MediaPipe, normalisation, manifest, tests.
- [x] **Phase 1** — reconnaissance de signes isolés : features, dataset, Transformer + classifieur, entraînement, export ONNX, prédiction locale, démo web React + MediaPipe + ONNX Runtime Web.
- [x] **Phase 2** — reconnaissance continue : phrases synthétiques, Transformer + **CTC**, décodage glouton, export ONNX à temps dynamique, mode « Phrases continues » dans la démo web (buffer croissant + transcription stable après 3 confirmations).
- [x] **Collecte de données** — onglet « Collecte » dans la démo web (enregistrement de signes / phrases, capture des landmarks, export JSON) + commande `lsf import` (JSON → datasets isolé et continu prêts à entraîner).
- [x] **Données réelles LSF** — 36 signes, 103 vidéos réelles Wikimedia Commons (multi-signeurs, licences libres) téléchargées par script, landmarks extraits, modèle isolé entraîné sur ces vrais signes.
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

## Résultats

**Données réelles LSF** (36 signes, 103 vidéos Wikimedia Commons ; 67 train / 36 val, une
vidéo de validation par classe, généralement d'un signeur/source différent) :

| Modèle | Validation | Remarque |
|---|---|---|
| Isolé réel (`SignClassifier`, d_model 64, recadrage actif, dropout 0.2, label smoothing 0.1) | **top-1 0.222**, **top-3 0.389**, **top-5 0.611** | train acc 0.925 |

> Le modèle réel est limité par le volume de données ouvertes : 2 à 5 vidéos par signe,
> souvent un seul signeur par (signe, source). La généralisation à de nouveaux signeurs
> reste faible ; collecter davantage de vidéos (onglet Collecte) est la voie d'amélioration.

**Données synthétiques** (validation technique du pipeline, pas de vrais signes) :

| Modèle | Validation | Remarque |
|---|---|---|
| Isolé (`SignClassifier`) | **acc 1.000** (25 échantillons) | 5 classes, 120 échantillons |
| Continu (`ContinuousSignClassifier` + CTC) | **phrase acc 0.975**, **gloss error rate 0.007** (40 phrases) | 160 phrases train / 40 val |
| Décodage streaming simulé (confirmations ×3, 30 phrases longues) | **30/30 exactes** | buffer croissant + frames de repos |

> Le modèle continu (CTC) reste entraîné sur des phrases synthétiques faute de corpus
> continu LSF ouvert ; le modèle isolé de la démo web, lui, est pré-entraîné sur LSFB puis
> affiné sur les vidéos réelles ci-dessus (voir « Pré-entraînement LSFB »).

## Compléter le dataset réel (Wikimedia Commons)

```powershell
python scripts/discover_lsf_commons.py      # inventaire → data/commons_inventory.json
python scripts/build_real_sources.py        # complète config/real_sources.json (+ real_labels.yaml)
python scripts/fetch_lsf_dataset.py --delay 8 --retries 6 --backoff 30   # télécharge + crédits
lsf extract --input data/raw --output data/processed
lsf train --input data/processed ... --min-samples 2 --min-hand-presence 0.15
```

- Inventaire Commons (déc. 2026) : **885 vidéos LSF sous licence libre, 772 mots**, mais
  577 mots n'ont qu'un seul signeur (5 au maximum). La sélection retient les glosses déjà
  présentes, celles de `vocabulary.yaml` et les nouvelles glosses à ≥ 2 signeurs :
  **134 glosses, 261 vidéos**. 12 glosses du vocabulaire n'ont aucune vidéo libre
  (AIMER, AMI, ARGENT, AVOIR, DONNER, ETRE, FAIRE, PARLER, SAVOIR, TRAVAIL, VOIR, VOULOIR).
- Résultats après extension (même config que ci-dessus + `--min-samples 2 --min-hand-presence 0.15`,
  4 clips écartés car mains < 15 %) :
  - 86 glosses validables (209 clips) : top-1 0.081, top-5 0.209 — la plupart des nouvelles
    glosses n'ont que 2 vidéos (1 en entraînement), insuffisant ;
  - 36 glosses d'origine (+5 vidéos) : top-1 0.278 / top-5 0.667 (seed 42), mais moyenne sur
    3 autres seeds 0.250 / 0.556 contre 0.241 / 0.546 pour les 103 vidéos d'origine : gain
    non significatif. Le modèle de la démo web n'a donc pas été remplacé.
- `--min-samples 2` ignore les glosses à une seule vidéo (non validables) ;
  `--min-hand-presence 0.15` écarte les clips où les mains sont trop peu détectées.
- Wikimedia limite fortement le débit des clients anonymes (HTTP 429) : pour fournir un
  contact, définir la variable d'environnement `LSF_USER_AGENT`.
- Aucun corpus continu LSF sous licence libre (sans clause NC) n'a été trouvé. Sur Ortolang,
  Dicta-Sign-LSF-v2, Rosetta-LSF, Mediapi-SKEL et Mediapi-RGB sont de plus **réservés aux
  membres de l'enseignement supérieur et de la recherche (ESR)**. Pour de vraies phrases LSF,
  il reste l'onglet **Collecte** ; à défaut, voir la section LSFB ci-dessous.

## Données continues LSFB (Belgique, non commercial)

[LSFB-CONT](https://huggingface.co/datasets/ppoitier/lsfb-cont) (Université de Namur,
**CC BY-NC-SA 4.0**) est en accès libre et fournit landmarks MediaPipe et gloses alignées.
C'est la langue des signes **de Belgique francophone**, proche de la LSF mais distincte.
Attribution et périmètre : `docs/CREDITS_LSFB_NC.md`.

```powershell
python scripts/fetch_lsfb.py --shards 1 2 3   # ~3,5 Go transférés, 1,4 Go sur disque
lsf import-lsfb                               # -> data/processed_nc et data/continuous_nc
lsf train-ctc --input data/continuous_nc --output models_nc/ctc_lsfb.pt `
  --onnx models_nc/ctc_lsfb.onnx --labels models_nc/ctc_labels.json `
  --epochs 40 --batch-size 32 --lr 1e-3 --dropout 0.2 --noise-std 0.02 --val-by-signer
lsf train --input data/processed_nc --output models_nc/sign_lsfb.pt `
  --onnx models_nc/sign_lsfb.onnx --labels models_nc/sign_labels.json `
  --epochs 40 --batch-size 32 --dropout 0.2 --noise-std 0.02 --label-smoothing 0.1 --val-by-signer
```

- **Continu** : 6 338 phrases de 2 à 4 signes, 179 gloses (≥ 50 occurrences), 37 signeurs.
  Une phrase est coupée par tout signe hors sélection, pointage, chevauchement ou pause > 0,5 s.
- **Isolé** : 3 084 clips, 97 gloses présentes à l'identique dans le vocabulaire (60 max par
  glose). Les variantes numérotées (`ALLER.1`, `PAPA.8`) ne sont ni fusionnées ni renommées.
- `--val-by-signer` valide sur des signeurs absents de l'entraînement.
- Les dossiers `*_nc` et `data/external/` ne sont pas versionnés et restent séparés des
  données Wikimedia, dont la licence permet d'autres usages.

Résultats (seed 42, une seule exécution, meilleure époque choisie sur la validation) :

| Modèle LSFB | Validation (9 signeurs jamais vus) | Référence |
|---|---|---|
| Isolé, 97 gloses (2 378 train / 706 val) | **top-1 0.445**, **top-5 0.715** | hasard 0.010 / 0.052 |
| Continu CTC, 179 gloses (5 019 train / 1 319 val) | **GER 0.791**, phrases exactes 0.031 | toujours `AUSSI` : GER 0.948 |

- Le modèle continu n'est **pas utilisable** en l'état : il apprend l'entraînement mais
  généralise mal.
- Transfert vers la LSF : modèle isolé LSFB appliqué sans ré-entraînement à 153 clips
  Wikimedia (85 gloses communes). Tel quel : top-1 0.033 / top-5 0.111. En mettant à 0 les
  jambes des clips : 0.078 / 0.248. En interpolant aussi les mains non détectées :
  0.118 / 0.288. L'écart vient donc en partie du format des landmarks, pas seulement des langues.
- Ces deux modèles LSFB ne sont pas utilisés dans la démo web ; voir ci-dessous pour le modèle
  affiné sur la LSF.

### Pré-entraînement LSFB → signes LSF réels

```powershell
lsf import-lsfb --isolated-only --isolated-output data/pretrain_nc --isolated-min-count 30 --max-per-gloss 40
lsf train --input data/pretrain_nc --output models_nc/pre353.pt --harmonize --val-by-signer `
  --epochs 25 --lr 2e-3 --batch-size 32 --d-model 64 --dropout 0.2 --noise-std 0.02 --label-smoothing 0.1
lsf train --input data/processed --output models_nc/sign_lsf_finetuned.pt --harmonize `
  --init-from models_nc/pre353.pt --glosses-from web/public/models/labels.json `
  --onnx models_nc/sign_lsf_finetuned.onnx --labels models_nc/sign_lsf_labels.json `
  --epochs 70 --batch-size 8 --d-model 64 --dropout 0.2 --noise-std 0.02 `
  --label-smoothing 0.1 --min-samples 2 --min-hand-presence 0.15 --seed 42
python scripts/compare_pretraining.py brut aligne pre353=models_nc/pre353.pt
```

36 signes LSF (Wikimedia, 71 train / 36 val), moyenne ± écart-type sur 10 graines, mêmes
découpages et hyperparamètres partout :

| Condition | top-1 (meilleure époque) | top-5 (meilleure époque) | top-1 (dernière époque) |
|---|---|---|---|
| Référence | 0.247 ± 0.044 | 0.564 ± 0.085 | 0.189 ± 0.039 |
| Landmarks alignés (`--harmonize`) | 0.289 ± 0.054 | 0.606 ± 0.062 | 0.228 ± 0.043 |
| + pré-entraînement LSFB, 97 gloses | 0.433 ± 0.070 | **0.728 ± 0.043** | 0.350 ± 0.065 |
| + pré-entraînement LSFB, 353 gloses | **0.461 ± 0.045** | 0.692 ± 0.036 | **0.403 ± 0.062** |

- Les deux pré-entraînements battent la référence sur les 10 graines (dernière époque).
- La colonne « meilleure époque » choisit l'époque sur la validation : elle est optimiste.
  Le découpage n'est pas fait par signeur, donc un signeur inconnu fera sans doute moins bien.
- Modèle candidat (graine 42) : top-1 0.472 / top-5 0.694, contre 0.278 / 0.667 sans
  pré-entraînement sur le même découpage. Il hérite de la licence **CC BY-NC-SA 4.0**.
- **C'est le modèle isolé de la démo web** (copier `sign_lsf_finetuned.onnx` et
  `sign_lsf_labels.json` vers `web/public/models/sign_classifier.onnx` et `labels.json`).
  La démo n'est donc **plus utilisable commercialement**, et sa diffusion doit créditer LSFB
  (`docs/CREDITS_LSFB_NC.md`) et Wikimedia. Le code reste sous licence MIT.
- La démo applique maintenant les mêmes étapes qu'à l'entraînement (recadrage, alignement,
  ré-échantillonnage) sur 64 frames. Simulation sur les 36 clips de validation : top-1 0.472,
  contre 0.278 avec l'ancienne fenêtre de 32 frames brutes.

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

## Collecter de vraies données LSF (boucle complète)

L'onglet **Collecte** de la démo web permet de constituer un vrai dataset sans installer
d'outil externe :

1. `cd web && npm run dev` → onglet **Collecte** (ne nécessite aucun modèle ONNX, seulement MediaPipe).
2. **Activer la caméra**, choisir le type :
   - **Signe isolé** : saisir le libellé (gloss) — autocomplétion depuis les 69 signes du
     vocabulaire (`web/public/vocabulary.json`), max ~4 s par clip.
   - **Phrase continue** : saisir les glosses séparées par des espaces (ex. `BONJOUR MERCI OUI`),
     max ~10 s par clip.
3. Cliquer **Enregistrer**, signer, puis **Arrêter** (arrêt automatique à la limite).
4. **Télécharger le JSON** et le déposer dans `data/collected/` (sous-dossiers libres).
   Un clip contient les landmarks bruts par frame (`pose`, `left_hand`, `right_hand`,
   coordonnées arrondies à 1e-5, listes vides = groupe non détecté), pas la vidéo.
5. Importer (normalise les landmarks, écrit les `.npz` et fusionne les manifests) :

```powershell
lsf import --input data/collected
# isolé   -> data/processed   (manifest avec gloss)
# continu -> data/continuous  (manifest avec glosses)
```

6. Entraîner sur ces données réelles :

```powershell
# signes isolés
lsf train --input data/processed --output web/public/models/sign_classifier.pt `
  --onnx web/public/models/sign_classifier.onnx --labels web/public/models/labels.json
# phrases continues
lsf train-ctc --input data/continuous --output web/public/models/ctc_classifier.pt `
  --onnx web/public/models/ctc_classifier.onnx --labels web/public/models/ctc_labels.json
```

> Il faut au moins **2 glosses différentes** et plusieurs exemples par gloss pour entraîner.
> Pour la reconnaissance continue, les phrases doivent contenir les mêmes signes (glosses)
> que ceux vus à l'entraînement. Les dossiers `data/collected/`, `data/continuous/` et
> `data/processed/` ne sont pas versionnés.

## Jeu de données réel LSF (Wikimedia Commons)

Pour disposer de **vraies vidéos de LSF** sans caméra ni corpus privé, un dataset a été
constitué depuis Wikimedia Commons (catégorie *French Sign Language* et sous-catégorie
*Elix* : séries Lingua Libre `LL-Q33302 (fsl)-…`, série Laura Jauvert, Elix, LSF Vocab) :

- **36 signes**, **103 vidéos**, 2 à 5 signeurs/sources par signe (7 signeurs Lingua Libre
  + Elix + Laura Jauvert) ;
- licences : **58 CC0**, **28 CC BY 3.0**, **14 CC BY-SA 4.0**, **3 CC BY-SA 2.0** ;
- sélection curatée et reproductible dans `config/real_sources.json` ;
- attribution complète (œuvre, auteur, licence, lien) : `docs/CREDITS_LSF_WIKIMEDIA.md`.

```powershell
python scripts/fetch_lsf_dataset.py          # télécharge dans data/raw/<GLOSS>/ (non versionné)
lsf extract --input data/raw --output data/processed
lsf train --input data/processed --output web/public/models/sign_classifier.pt `
  --onnx web/public/models/sign_classifier.onnx --labels web/public/models/labels.json `
  --epochs 70 --batch-size 8 --d-model 64 --dropout 0.2 --noise-std 0.02 `
  --label-smoothing 0.1 --seed 42
```

Le pipeline isole automatiquement la partie active du clip (frames où une main est détectée,
marge de 4 frames) et les traductions françaises des 36 signes proviennent de
`config/vocabulary.yaml` + `config/real_labels.yaml`.

> Les vidéos ne sont pas versionnées. Les contenus CC BY-SA imposent le partage à
> l'identique des données dérivées (landmarks, modèle entraîné) ; les traductions des
> signes hors vocabulaire principal sont dans `config/real_labels.yaml`.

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
  (`web/src/lib/features.ts`, `preprocess.ts`) et vérifiées par `tests/test_web_parity.py`
  (Node.js ≥ 22.6 ; ignoré sinon).

## Structure du dépôt

```
lsf-recognition/
├── config/
│   ├── vocabulary.yaml         # vocabulaire de référence (glosses → français)
│   ├── real_labels.yaml        # traductions des signes réels hors vocabulaire
│   └── real_sources.json       # sélection curatée des vidéos Wikimedia Commons
├── docs/CREDITS_LSF_WIKIMEDIA.md  # attribution des vidéos réelles (auteurs, licences)
├── docs/CREDITS_LSFB_NC.md     # attribution LSFB-CONT (CC BY-NC-SA)
├── data/                       # vidéos / landmarks / synthétique — non versionnés
├── models/                     # modèles téléchargés / entraînés — non versionnés
├── scripts/
│   ├── extract_landmarks.py
│   └── fetch_lsf_dataset.py    # téléchargement débit-limité + génération des crédits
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
│   ├── lsfb.py                 # conversion LSFB-CONT (NC) → datasets isolé / continu
│   ├── collect.py              # import des clips JSON collectés → datasets + manifests
│   ├── export.py               # export ONNX isolé + CTC + labels.json + vérification
│   ├── predict.py              # inférence locale (isolé + continu)
│   └── cli.py                  # commandes `lsf` (extract, vocab, import, synthetic*, train*, export*, predict*)
├── tests/                      # 40 tests (normalisation, features, modèle, smoke train/export, CTC, collecte)
└── web/                        # démo React + TypeScript + Vite
    ├── public/vocabulary.json  # glosses + traductions pour l'autocomplétion (Collecte)
    ├── src/App.tsx             # caméra, buffers, inférence, collecte, UI (modes isolé / phrases / collecte)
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
