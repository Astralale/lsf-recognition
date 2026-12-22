# Crédits — LSFB-CONT (données non commerciales)

**Licence : [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** —
attribution, **pas d'utilisation commerciale**, partage à l'identique.

- **Œuvre** : LSFB-CONT, partie continue du corpus LSFB (Université de Namur).
- **Distribution utilisée** : <https://huggingface.co/datasets/ppoitier/lsfb-cont>
  (Pierre Poitier), archives annotées 1, 2 et 3 sur 8.
- **Corpus d'origine** : <https://www.corpus-lsfb.be/>
- **Site du dataset** : <https://lsfb.info.unamur.be/>

## Citation

> Jérôme Fink, Benoît Frénay, Laurence Meurant, Anthony Cleve. *LSFB-CONT and LSFB-ISOL:
> Two New Datasets for Vision-Based Sign Language Recognition*. International Joint
> Conference on Neural Networks (IJCNN), 2021. <https://doi.org/10.1109/ijcnn52387.2021.9534336>

## Langue

Il s'agit de la **langue des signes de Belgique francophone (LSFB)**, proche de la LSF
mais distincte. Une glose identique ne garantit pas un signe identique.

## Modifications apportées

Aucune vidéo n'est téléchargée. À partir des landmarks et annotations fournis,
`lsf import-lsfb` :

- découpe des signes isolés et des phrases de 2 à 4 signes lexicaux ;
- passe de 50 à 25 images par seconde ;
- normalise par la largeur d'épaules et met à 0 les points des jambes, absents du corpus ;
- écrit les lemmes en majuscules sans accents, sans fusionner les variantes (`ALLER.1` ≠ `ALLER`).

## Périmètre

Ces conditions s'appliquent à `data/external/lsfb-cont/`, `data/processed_nc/`,
`data/continuous_nc/`, `data/pretrain_nc/` et, par prudence, aux modèles de `models_nc/` ainsi
qu'au modèle isolé de la démo web (`web/public/models/sign_classifier.onnx`), pré-entraîné sur LSFB. Ces dossiers ne sont
pas versionnés. Ne pas les mélanger à `data/processed/` (Wikimedia, licences libres) :
le résultat deviendrait non commercial.

# Corpus non utilisé : Dicta-Sign-LSF-v2

Aucune donnée de ce corpus n'a été téléchargée : Ortolang en réserve l'accès aux membres de
l'enseignement supérieur et de la recherche publics (ESR). Référence, si l'accès est obtenu :

> Valentin Belissen, Annelies Braffort, Michèle Gouiffès. *Dicta-Sign-LSF-v2: Remake of a
> Continuous French Sign Language Dialogue Corpus and a First Baseline for Automatic Sign
> Language Processing*. LREC 2020, 12th Conference on Language Resources and Evaluation,
> 2020, Marseille, France. hal-02541792. <https://hdl.handle.net/11403/dicta-sign-lsf-v2/v1>
