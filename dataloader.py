from __future__ import annotations

from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from monai.transforms import (
    Compose,
    EnsureTyped,
    NormalizeIntensityd,
    RandAdjustContrastd,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
)
from torch.utils.data import DataLoader, Dataset


def analyze_label_distribution(
    labels_dir: str,
    max_block_bytes: int = 64 * 1024 * 1024,
    require_contiguous: bool = True,
) -> tuple[list[int], list[int]]:
    """
    Détecte les classes et compte leurs voxels dans tous les masques HDF5.

    Les volumes sont lus par blocs afin d'éviter de charger un masque complet
    en mémoire. Les comptes retournés sont alignés avec ``classes``.
    """
    labels_path = Path(labels_dir)
    label_paths = sorted(labels_path.rglob("*.h5"))

    if not label_paths:
        raise RuntimeError(f"Aucun masque .h5 trouvé dans {labels_path}")

    counts_by_class: dict[int, int] = {}

    for label_path in label_paths:
        with h5py.File(label_path, "r") as label_h5:
            label_dataset = HDF5SegmentationDataset._find_dataset(
                h5_file=label_h5,
                possible_names=("label", "volume"),
                file_path=label_path,
            )

            if label_dataset.ndim != 3:
                raise RuntimeError(
                    f"Le masque doit être 3D (D, H, W), reçu "
                    f"{tuple(label_dataset.shape)} dans {label_path}"
                )

            bytes_per_plane = (
                int(np.prod(label_dataset.shape[1:])) * label_dataset.dtype.itemsize
            )
            block_depth = max(1, max_block_bytes // max(1, bytes_per_plane))

            for start in range(0, label_dataset.shape[0], block_depth):
                stop = min(start + block_depth, label_dataset.shape[0])
                block = np.asarray(label_dataset[start:stop])

                if not np.issubdtype(block.dtype, np.integer):
                    if not np.all(np.isfinite(block)):
                        raise ValueError(
                            f"Le masque {label_path} contient des valeurs non finies."
                        )
                    rounded = np.rint(block)
                    if not np.array_equal(block, rounded):
                        raise ValueError(
                            f"Le masque {label_path} contient des classes non entières."
                        )
                    block = rounded

                values, counts = np.unique(block, return_counts=True)
                for value, count in zip(values, counts):
                    class_id = int(value)
                    if class_id < 0:
                        raise ValueError(
                            f"Les classes doivent être positives ou nulles, "
                            f"reçu {class_id} dans {label_path}."
                        )
                    counts_by_class[class_id] = (
                        counts_by_class.get(class_id, 0) + int(count)
                    )

    classes = sorted(counts_by_class)

    if not classes:
        raise RuntimeError(f"Aucune classe trouvée dans {labels_path}")

    expected_classes = list(range(classes[-1] + 1))
    if require_contiguous and classes != expected_classes:
        missing = sorted(set(expected_classes) - set(classes))
        raise ValueError(
            "Les indices de classes ne sont pas contigus. "
            f"Classes détectées : {classes}; classes manquantes : {missing}. "
            "Les masques doivent utiliser 0, 1, ..., C-1. Par exemple, "
            "un masque binaire codé avec 0 et 255 doit être converti en 0 et 1."
        )

    class_counts = [counts_by_class[class_id] for class_id in classes]
    return classes, class_counts


def detect_label_classes(
    labels_dir: str,
    max_block_bytes: int = 64 * 1024 * 1024,
    require_contiguous: bool = True,
) -> list[int]:
    """Retourne uniquement les indices de classes présents."""
    classes, _ = analyze_label_distribution(
        labels_dir=labels_dir,
        max_block_bytes=max_block_bytes,
        require_contiguous=require_contiguous,
    )
    return classes


class HDF5SegmentationDataset(Dataset):
    """
    Dataset de segmentation 3D lisant directement des patches dans les HDF5.

    Les fichiers image peuvent contenir un dataset nommé ``/image`` ou
    ``/volume``. Les masques peuvent contenir ``/label`` ou ``/volume``.
    Les datasets doivent avoir la forme spatiale ``(D, H, W)``.

    ``samples_per_volume`` permet de tirer plusieurs patches différents dans
    chaque cerveau au cours d'une époque, sans dupliquer les fichiers.
    """

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        patch_size: Sequence[int] = (64, 256, 256),
        samples_per_volume: int = 1,
        random_crop: bool = True,
        grid_shape: Sequence[int] | None = None,
        transform=None,
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.patch_size = tuple(int(size) for size in patch_size)
        self.samples_per_volume = int(samples_per_volume)
        self.random_crop = random_crop
        self.grid_shape = (
            None
            if grid_shape is None
            else tuple(int(size) for size in grid_shape)
        )
        self.transform = transform

        if len(self.patch_size) != 3 or any(size <= 0 for size in self.patch_size):
            raise ValueError(
                "patch_size doit contenir trois entiers strictement positifs "
                f"(D, H, W), reçu : {self.patch_size}"
            )

        if self.samples_per_volume <= 0:
            raise ValueError("samples_per_volume doit être strictement positif.")

        if self.grid_shape is not None:
            if len(self.grid_shape) != 3 or any(size <= 0 for size in self.grid_shape):
                raise ValueError(
                    "grid_shape doit contenir trois entiers strictement positifs "
                    f"(D, H, W), reçu : {self.grid_shape}"
                )
            # En mode grille, chaque combinaison de positions est un patch.
            self.samples_per_volume = int(np.prod(self.grid_shape))

        image_paths = sorted(self.images_dir.rglob("*.h5"))

        if not image_paths:
            raise RuntimeError(
                f"Aucune image .h5 trouvée dans {self.images_dir}"
            )

        self.samples: list[dict[str, Path]] = []

        for image_path in image_paths:
            relative_path = image_path.relative_to(self.images_dir)
            label_path = self.labels_dir / relative_path

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Masque introuvable pour {image_path}: {label_path}"
                )

            self.samples.append(
                {
                    "image": image_path,
                    "label": label_path,
                }
            )

    def __len__(self) -> int:
        return len(self.samples) * self.samples_per_volume

    @staticmethod
    def _find_dataset(
        h5_file: h5py.File,
        possible_names: Sequence[str],
        file_path: Path,
    ) -> h5py.Dataset:
        """Retourne le premier dataset HDF5 trouvé parmi les noms proposés."""
        for name in possible_names:
            if name in h5_file:
                dataset = h5_file[name]
                if isinstance(dataset, h5py.Dataset):
                    return dataset

        raise KeyError(
            f"Aucun dataset parmi {tuple(possible_names)} dans {file_path}. "
            f"Clés disponibles : {list(h5_file.keys())}"
        )

    def _choose_crop_slices(
        self,
        volume_shape: Sequence[int],
        patch_index: int,
    ) -> tuple[slice, slice, slice]:
        """Choisit un crop aléatoire, central ou sur une grille déterministe."""
        starts: list[int] = []

        grid_coordinates: tuple[int, int, int] | None = None
        if self.grid_shape is not None:
            grid_coordinates = tuple(
                int(value)
                for value in np.unravel_index(patch_index, self.grid_shape)
            )

        for axis, (dimension, crop_size) in enumerate(
            zip(volume_shape, self.patch_size)
        ):
            if dimension < crop_size:
                raise RuntimeError(
                    f"Le volume est trop petit sur l'axe {axis}: "
                    f"dimension={dimension}, patch={crop_size}."
                )

            maximum_start = dimension - crop_size

            if grid_coordinates is not None:
                number_of_positions = self.grid_shape[axis]
                position_index = grid_coordinates[axis]

                if number_of_positions == 1 or maximum_start == 0:
                    start = maximum_start // 2
                else:
                    # Répartit les débuts entre les deux bords du volume.
                    start = round(
                        position_index
                        * maximum_start
                        / (number_of_positions - 1)
                    )
            elif self.random_crop and maximum_start > 0:
                start = int(
                    torch.randint(
                        low=0,
                        high=maximum_start + 1,
                        size=(1,),
                    ).item()
                )
            else:
                start = maximum_start // 2

            starts.append(int(start))

        return tuple(
            slice(start, start + crop_size)
            for start, crop_size in zip(starts, self.patch_size)
        )

    def __getitem__(self, index: int) -> dict[str, object]:
        # Chaque volume apparaît ``samples_per_volume`` fois par époque.
        sample_index = index // self.samples_per_volume
        patch_index = index % self.samples_per_volume
        paths = self.samples[sample_index]

        with h5py.File(paths["image"], "r") as image_h5, h5py.File(
            paths["label"], "r"
        ) as label_h5:
            # Accepte les deux conventions utilisées dans les fichiers HDF5 :
            # images : /image ou /volume
            # labels : /label ou /volume
            image_dataset = self._find_dataset(
                h5_file=image_h5,
                possible_names=("image", "volume"),
                file_path=paths["image"],
            )
            label_dataset = self._find_dataset(
                h5_file=label_h5,
                possible_names=("label", "volume"),
                file_path=paths["label"],
            )

            image_shape = tuple(image_dataset.shape)
            label_shape = tuple(label_dataset.shape)

            if image_shape != label_shape:
                raise RuntimeError(
                    f"Formes incompatibles pour {paths['image'].name}: "
                    f"image={image_shape}, label={label_shape}"
                )

            if len(image_shape) != 3:
                raise RuntimeError(
                    f"Le volume doit être 3D (D, H, W), reçu "
                    f"{image_shape} dans {paths['image']}"
                )

            crop_slices = self._choose_crop_slices(
                volume_shape=image_shape,
                patch_index=patch_index,
            )

            # Important : seule la région demandée est lue depuis le disque.
            image = torch.from_numpy(image_dataset[crop_slices]).float()
            label = torch.from_numpy(label_dataset[crop_slices]).long()

        # MONAI utilise le format channel-first :
        # (D, H, W) -> (C, D, H, W)
        image = image.unsqueeze(0)
        label = label.unsqueeze(0)

        sample = {
            "image": image,
            "label": label,
            "filename": paths["image"].name,
            "patch_index": patch_index,
            "crop_start": tuple(int(crop.start) for crop in crop_slices),
        }

        if self.transform is not None:
            sample = self.transform(sample)

        sample["image"] = sample["image"].contiguous()
        sample["label"] = sample["label"].contiguous()

        return sample


# ---------------------------------------------------------------------------
# Transformations d'entraînement
# Le crop est déjà effectué directement pendant la lecture HDF5.
# ---------------------------------------------------------------------------

train_transform = Compose(
    [
        EnsureTyped(keys=["image", "label"]),

        # Normalisation calculée sur le patch courant.
        NormalizeIntensityd(
            keys=["image"],
            nonzero=False,
            channel_wise=True,
        ),

        # Les transformations géométriques utilisent les mêmes paramètres
        # pour l'image et le masque.
        # Flip uniquement sur l'axe Z (D). Aucun flip sur X ou Y.
        RandFlipd(
            keys=["image", "label"],
            prob=0.5,
            spatial_axis=0,
        ),
        RandRotate90d(
            keys=["image", "label"],
            prob=0.5,
            max_k=3,
            spatial_axes=(1, 2),
        ),
        RandAffined(
            keys=["image", "label"],
            prob=0.3,
            rotate_range=(0.10, 0.10, 0.10),
            scale_range=(0.10, 0.10, 0.10),
            # Interpolation continue pour l'image et nearest pour les classes.
            mode=("bilinear", "nearest"),
            padding_mode="border",
        ),

        # Les transformations d'intensité ne concernent que l'image.
        RandGaussianNoised(
            keys=["image"],
            prob=0.2,
            mean=0.0,
            std=0.05,
        ),
        RandAdjustContrastd(
            keys=["image"],
            prob=0.2,
            gamma=(0.7, 1.5),
        ),
        RandScaleIntensityd(
            keys=["image"],
            factors=0.1,
            prob=0.2,
        ),
        RandShiftIntensityd(
            keys=["image"],
            offsets=0.1,
            prob=0.2,
        ),
    ]
)


# ---------------------------------------------------------------------------
# Transformations de validation
# Le dataset effectue plusieurs crops fixes répartis dans chaque volume.
# ---------------------------------------------------------------------------

val_transform = Compose(
    [
        EnsureTyped(keys=["image", "label"]),
        NormalizeIntensityd(
            keys=["image"],
            nonzero=False,
            channel_wise=True,
        ),
    ]
)


def create_dataloaders(
    train_images_dir: str,
    train_labels_dir: str,
    val_images_dir: str,
    val_labels_dir: str,
    patch_size: Sequence[int] = (64, 256, 256),
    train_patches_per_volume: int = 8,
    val_grid_shape: Sequence[int] = (3, 4, 4),
    batch_size: int = 1,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """
    Crée les DataLoader utilisés par train.py.

    En entraînement, chaque accès produit un crop aléatoire synchronisé de
    l'image et du masque. En validation, une grille fixe de crops couvre des
    régions différentes tout en restant identique à chaque époque.
    """

    train_dataset = HDF5SegmentationDataset(
        images_dir=train_images_dir,
        labels_dir=train_labels_dir,
        patch_size=patch_size,
        samples_per_volume=train_patches_per_volume,
        random_crop=True,
        grid_shape=None,
        transform=train_transform,
    )

    val_dataset = HDF5SegmentationDataset(
        images_dir=val_images_dir,
        labels_dir=val_labels_dir,
        patch_size=patch_size,
        samples_per_volume=1,  # remplacé automatiquement par le produit de la grille
        random_crop=False,
        grid_shape=val_grid_shape,
        transform=val_transform,
    )

    common_loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }

    # prefetch_factor n'est accepté que lorsque num_workers > 0.
    if num_workers > 0:
        common_loader_options["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=False,
        **common_loader_options,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        drop_last=False,
        **common_loader_options,
    )

    return train_loader, val_loader
