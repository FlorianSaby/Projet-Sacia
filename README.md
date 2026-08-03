# Pipeline de segmentation 3D (microscopie) avec UNet MONAI

Pipeline complet pour entraîner et utiliser un modèle de segmentation 3D
(UNet MONAI, PyTorch) à partir d'images de microscopie brutes (LSM, TIFF,
Amira `.am`, `.npy`, PNG/JPG...).

## Vue d'ensemble

```
brut/input/          brut/label/           (vos données brutes)
      │                     │
      ▼                     ▼
      convert_brut_to_hdf5.py              (conversion en HDF5)
      │                     │
      ▼                     ▼
brut/input_hdf5/      brut/label_hdf5/
      │                     │
      └────────┬────────────┘
               ▼
      check_size_brut.py                   (vérifie les paires et les tailles)
               │
               ▼
      split_hdf5_dataset.py                (split train/val)
               │
               ▼
data/train/{images,labels} et data/val/{images,labels}
               │
               ▼
           train.py     ──►  outputs/best_model.pt  
               │
               ▼
          inference.py  ──►  predictions/*.tif
```

Les scripts `dataloader.py` (utilisé par `train.py`) et `run.sh` (script
SLURM pour lancer `train.py` sur un cluster) complètent le pipeline.

## Prérequis

```bash
pip install h5py numpy tifffile pillow torch monai
```

`convert_brut_to_hdf5.py` a aussi besoin de `zlib` (inclus dans la
bibliothèque standard de Python).

Le script `run.sh` est écrit pour un cluster SLURM utilisant des modules
(`module load arch/h100 pytorch-gpu/py3/2.7.0`, partition `gpu_p6`, GPU
H100) — typiquement le supercalculateur Jean Zay. Adaptez les lignes
`#SBATCH` et le `module load` à votre propre cluster si besoin.

## Arborescence attendue

```
brut/
├── input/          # images brutes (.lsm, .tif, .am, .npy, .png, ...)
└── label/          # masques bruts correspondants
```

Les noms d'image et de label n'ont pas besoin d'être identiques : le
pairage automatique retire les mots comme `image`, `input`, `label`,
`mask`, `seg`, `gt`, etc. Par exemple `patient01_image.tif` et
`patient01_mask.tif` seront reconnus comme une paire.

## Étape 1 — Conversion des données brutes en HDF5

`convert_brut_to_hdf5.py` lit chaque image/volume et l'enregistre dans un
fichier HDF5 avec un dataset `image` (compression gzip).

Formats pris en charge : `.lsm`, `.tif`, `.tiff`, `.am` (AmiraMesh binaire,
avec support de HxZip et HxByteRLE), `.npy`, `.png`, `.jpg`, `.jpeg`,
`.bmp`, `.webp`.

Éditez le dictionnaire `DIRECTORIES` en tête de fichier pour indiquer les
dossiers source → destination, par exemple :

```python
DIRECTORIES = {
    Path("brut/input"): Path("brut/input_hdf5"),
    Path("brut/label"): Path("brut/label_hdf5"),
}
```

Puis lancez :

```bash
python convert_brut_to_hdf5.py
```

Le script affiche, pour chaque dossier, le nombre de fichiers convertis,
les erreurs éventuelles, et la plage (min/max) des dimensions rencontrées.

> Note : dans le fichier fourni, seule la ligne `label` est active (celle
> d'`input` est commentée). Décommentez-la si vous devez aussi convertir
> vos images brutes.

## Étape 2 (optionnelle) — Vérifier les paires et les tailles

`check_size_brut.py` associe automatiquement chaque image HDF5 à son
label et affiche leurs shapes, dtypes et tailles mémoire/disque. Utile
pour repérer une paire mal associée ou une image trop volumineuse avant
l'entraînement.

```bash
python check_size_brut.py \
    --images-dir brut/input_hdf5 \
    --labels-dir brut/label_hdf5
```

Options :
- `--pairing {auto,sorted}` : `auto` (par défaut) associe par nom de
  fichier normalisé ; `sorted` associe le n-ième fichier trié de chaque
  dossier (à utiliser seulement si les deux dossiers ont le même nombre
  de fichiers et le même ordre).

## Étape 3 — Split train / validation

`split_hdf5_dataset.py` associe les images/labels HDF5, les répartit en
train/val, et copie (ou déplace, ou symlink) le résultat dans une
arborescence standardisée :

```
data/
├── train/{images,labels}/
└── val/{images,labels}/
```

```bash
python split_hdf5_dataset.py \
    --images-dir brut/input_hdf5 \
    --labels-dir brut/label_hdf5 \
    --output-dir data \
    --val-ratio 0.20 \
    --mode copy
```

Options principales :
- `--val-ratio` : fraction réservée à la validation (défaut 0.20).
- `--seed` : graine du split (défaut 42, pour reproductibilité).
- `--mode {copy,symlink,move}` : `copy` par défaut ; `move` supprime les
  fichiers source, à utiliser seulement une fois le split validé.
- `--pairing {auto,sorted}` : identique à `check_size_brut.py`.
- `--overwrite` : remplace un dossier de sortie déjà existant.

Le script :
- vérifie qu'image et label ont bien le même nom de sortie dans chaque
  split ;
- renomme automatiquement la clé HDF5 `image` en `label` dans les
  fichiers de labels si nécessaire (le dataloader attend `/label` ou
  `/volume`) ;
- écrit un `split_manifest.json` (traçabilité : quel fichier source a
  atterri où) ;
- affiche à la fin les chemins à copier tels quels dans `train.py`
  (`TRAIN_IMAGES_DIR`, `TRAIN_LABELS_DIR`, `VAL_IMAGES_DIR`,
  `VAL_LABELS_DIR`).

## Étape 4 — Entraînement

Toute la configuration se fait en modifiant les constantes en haut de
`train.py` (pas d'arguments en ligne de commande) :

```python
TRAIN_IMAGES_DIR = "./dataset/data/train/images"
TRAIN_LABELS_DIR = "./dataset/data/train/labels"
VAL_IMAGES_DIR   = "./dataset/data/val/images"
VAL_LABELS_DIR   = "./dataset/data/val/labels"

IN_CHANNELS = 1
EPOCHS = 1000
BATCH_SIZE = 4
PATCH_SIZE = (64, 256, 256)     # (D, H, W)
LEARNING_RATE = 1e-4
OUTPUT_DIR = "./outputs"
RESUME_CHECKPOINT = None        # ex: "./outputs/best_model.pt"
```

Points clés :
- `NUM_CLASSES` est détecté automatiquement à partir des masques
  d'entraînement (les classes doivent être des entiers contigus
  0, 1, ..., C-1 — un masque binaire codé 0/255 doit être reconverti en
  0/1).
- Un poids de classe est calculé automatiquement (`CLASS_WEIGHT_METHOD`)
  pour compenser le déséquilibre entre classes (ex. beaucoup de fond, peu
  d'objet), et utilisé dans une focal loss multi-classe.
- Le modèle est un UNet 3D MONAI ; l'entraînement se fait par patches
  (`PATCH_SIZE`) tirés aléatoirement dans chaque volume
  (`TRAIN_PATCHES_PER_VOLUME` patches par volume et par époque) ; la
  validation utilise une grille fixe de patches (`VAL_GRID_SHAPE`).
- Chaque amélioration de la validation sauvegarde `outputs/best_model.pt`
  (checkpoint utilisable par `inference.py`) ; `outputs/history.json` et
  `outputs/training_config.json` sont mis à jour à chaque époque.
- Pour reprendre un entraînement interrompu, renseignez
  `RESUME_CHECKPOINT`.

Lancement local :

```bash
python train.py
```

Lancement sur un cluster SLURM (via `run.sh`) :

```bash
sbatch run.sh
```

`run.sh` charge les modules du cluster, détecte le nombre de nœuds/GPU
alloués (affichage informatif) puis lance `srun python -u train.py`.
Adaptez `--partition`, `--qos`, `--account`, `--constraint` et le
`module load` à votre environnement.

## Étape 5 — Inférence

`inference.py` prend un checkpoint entraîné et un fichier (ou dossier) de
volumes HDF5, et écrit les prédictions sous forme de piles TIFF. Il
travaille par tuiles directement depuis le disque (le volume complet et
la carte de logits ne sont jamais chargés intégralement en RAM), avec
recouvrement configurable entre tuiles et `torch.compile` activé par
défaut.

Un seul fichier :

```bash
python inference.py \
    --checkpoint outputs/best_model.pt \
    --input dataset/data/test/images/cerveau.h5 \
    --output-dir predictions
```

Un dossier entier (récursif) :

```bash
python inference.py \
    --checkpoint outputs/best_model.pt \
    --input dataset/data/test/images \
    --output-dir predictions \
    --patch-batch-size 2
```

Options utiles :
- `--patch-size D H W` : remplace la taille de patch enregistrée dans le
  checkpoint.
- `--overlap` : fraction de recouvrement entre tuiles voisines (défaut
  0.25) pour limiter les artefacts de bord.
- `--device {auto,cpu,cuda,cuda:N}`.
- `--no-compile` : désactive `torch.compile`, utile pour diagnostiquer un
  problème (en cas d'échec de compilation, le script bascule
  automatiquement en mode eager sauf si `--strict-compile` est précisé).
- `--amp/--no-amp` et `--amp-dtype {float16,bfloat16}` : précision mixte.
- `--save-confidence` : sauvegarde en plus un TIFF `*_confidence.tif`
  (float16).
- `--overwrite` : remplace une prédiction déjà présente.

## Format des fichiers HDF5

- **Images** : dataset à la racine nommé `image` (ou `volume`), forme
  `(D, H, W)`.
- **Labels** : dataset à la racine nommé `label` (ou `volume`), même
  forme que l'image correspondante, valeurs entières de classes
  contiguës (0, 1, 2, ...).

`split_hdf5_dataset.py` s'occupe de renommer automatiquement `image` en
`label` dans les fichiers de labels lors du split.

## Dépannage rapide

- **"Certaines images n'ont pas de label correspondant"** (dans
  `check_size_brut.py` / `split_hdf5_dataset.py`) : vérifiez les noms de
  fichiers, ou essayez `--pairing sorted` si les deux dossiers ont
  exactement le même nombre de fichiers dans le même ordre.
- **"Les indices de classes ne sont pas contigus"** : reconvertissez vos
  masques pour utiliser 0, 1, ..., C-1 (par exemple un masque binaire
  0/255 doit devenir 0/1).
- **Volume trop petit pour `PATCH_SIZE`** : réduisez `PATCH_SIZE` dans
  `train.py` ou vérifiez la shape du volume concerné avec
  `check_size_brut.py`.
