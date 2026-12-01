from __future__ import annotations

from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation
from monai.transforms import (
    Compose,
    EnsureTyped,
    NormalizeIntensityd,
    RandRotate90d,
    MapTransform,
    RandomizableTransform,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandBiasFieldd,
    RandAdjustContrastd,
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
    Optionnellement, un zoom aléatoire H/W est appliqué VIRTUELLEMENT au
    cerveau entier avant de choisir le crop (lecture seulement de la région
    HDF5 nécessaire, interpolation synchronisée image et masque).
    """

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        patch_size: Sequence[int] = (64, 768, 768),
        samples_per_volume: int = 1,
        random_crop: bool = True,
        grid_shape: Sequence[int] | None = None,
        transform=None,
        random_zoom_prob: float = 0.0,
        random_zoom_range: Sequence[float] = (0.95, 1.05),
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
        self.random_zoom_prob = float(random_zoom_prob)
        self.random_zoom_range = tuple(float(value) for value in random_zoom_range)

        if not 0.0 <= self.random_zoom_prob <= 1.0:
            raise ValueError("random_zoom_prob doit être compris entre 0 et 1.")
        if (len(self.random_zoom_range) != 2
                or self.random_zoom_range[0] <= 0
                or self.random_zoom_range[0] > self.random_zoom_range[1]):
            raise ValueError("random_zoom_range doit être (min > 0, max >= min).")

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

    @staticmethod
    def _read_zoomed_patch(
        image_dataset: h5py.Dataset,
        label_dataset: h5py.Dataset,
        crop_slices: tuple[slice, slice, slice],
        zoom_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zoom centré sur le VOLUME puis crop, sans charger le volume entier.

        Le volume virtuellement zoomé garde les dimensions d'origine. Le crop
        est choisi dans cet espace virtuel et les coordonnées sont remontées
        dans le HDF5 source. Seule la boîte nécessaire, avec marge pour
        interpolation, est lue. Zoom dans le plan H/W uniquement : D inchangé
        pour ne pas déformer les volumes anatomiques anisotropes.

        Image : ordre 1 (interpolation linéaire). Label : ordre 0 (nearest).
        L'extérieur du volume est rempli avec 0, jamais avec un miroir.
        mode='grid-constant' interpole correctement jusqu'au bord avec 0.
        """
        shape = tuple(int(value) for value in image_dataset.shape)
        patch_shape = tuple(s.stop - s.start for s in crop_slices)
        factors = (1.0, zoom_factor, zoom_factor)
        read_slices: list[slice] = []
        offsets: list[float] = []

        for size, crop, factor in zip(shape, crop_slices, factors):
            center = (size - 1) / 2.0
            # Coordonnées dans l'image originale après zoom du volume complet.
            src_first = (crop.start - center) / factor + center
            src_last = ((crop.stop - 1) - center) / factor + center
            # Marge d'un voxel, indispensable pour l'interpolation linéaire.
            read_start = max(0, int(np.floor(src_first)) - 1)
            read_stop = min(size, int(np.ceil(src_last)) + 2)
            if read_start >= read_stop:
                # Peut arriver avec un zoom de réduction extrême hors du volume.
                return (
                    torch.zeros(patch_shape, dtype=torch.float32),
                    torch.zeros(patch_shape, dtype=torch.long),
                )
            read_slices.append(slice(read_start, read_stop))
            offsets.append(src_first - read_start)

        source_slices = tuple(read_slices)
        matrix = np.diag([1.0, 1.0 / zoom_factor, 1.0 / zoom_factor])
        # Deux lectures distinctes : pas de chargement du volume HDF5 complet.
        image_roi = np.asarray(image_dataset[source_slices], dtype=np.float32)
        image = affine_transform(
            image_roi,
            matrix=matrix,
            offset=offsets,
            output_shape=patch_shape,
            order=1,
            mode="grid-constant",
            cval=0.0,
            prefilter=False,
            output=np.float32,
        )
        del image_roi

        label_roi = np.asarray(label_dataset[source_slices])
        label = affine_transform(
            label_roi,
            matrix=matrix,
            offset=offsets,
            output_shape=patch_shape,
            order=0,
            mode="grid-constant",
            cval=0,
            prefilter=False,
            output=np.int64,
        )
        return torch.from_numpy(image), torch.from_numpy(label)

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

            # Étape 1 : échantillonner le zoom AVANT de choisir le crop.
            # Le zoom agit virtuellement sur le volume entier (même grille D,H,W).
            # Jamais de zoom pendant la validation (grid_shape défini).
            zoom_factor = 1.0
            if (self.random_crop and self.grid_shape is None
                    and self.random_zoom_prob > 0
                    and torch.rand(()).item() < self.random_zoom_prob):
                zoom_factor = float(
                    torch.empty(()).uniform_(*self.random_zoom_range).item()
                )

            # Étape 2 : choisir le crop dans le volume virtuellement zoomé.
            crop_slices = self._choose_crop_slices(
                volume_shape=image_shape,
                patch_index=patch_index,
            )

            # Étape 3 : lire uniquement la région utile dans le HDF5 source.
            if zoom_factor == 1.0:
                image = torch.from_numpy(image_dataset[crop_slices]).float()
                label = torch.from_numpy(label_dataset[crop_slices]).long()
            else:
                image, label = self._read_zoomed_patch(
                    image_dataset, label_dataset, crop_slices, zoom_factor
                )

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
            "zoom_factor": zoom_factor,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        sample["image"] = sample["image"].contiguous()
        sample["label"] = sample["label"].contiguous()

        return sample



class RandFlipLRSwapLabelsd(RandomizableTransform, MapTransform):
    """Flip gauche-droite, avec échange anatomique simultané des labels.

    Format attendu : (C, D, H, W). Le sens gauche-droite est supposé
    correspondre à W (dernière dimension). Aucune interpolation.

    Correspondances : 1<->5, 2<->6, 3<->7, 8<->13, 9<->14,
                     10<->15, 11<->16, 12<->17.
    Les autres classes, dont 0 et 4, restent inchangées.
    """

    LABEL_PAIRS = (
        (1, 5), (2, 6), (3, 7), (8, 13),
        (9, 14), (10, 15), (11, 16), (12, 17),
    )

    def __init__(self, keys=("image", "label"), prob: float = 0.5):
        RandomizableTransform.__init__(self, prob=prob)
        MapTransform.__init__(self, keys=keys)
        if set(self.keys) != {"image", "label"}:
            raise ValueError("Les clés doivent être ('image', 'label').")

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        # Le même flip est appliqué à l'image et au masque.
        d["image"] = torch.flip(d["image"], dims=(-1,))
        label = torch.flip(d["label"], dims=(-1,))

        # Table de correspondance : évite les échanges successifs (1->5->1).
        # Les labels non mentionnés dans LABEL_PAIRS restent identiques.
        if label.numel() == 0:
            d["label"] = label
            return d
        if int(label.min().item()) < 0:
            raise ValueError("Les indices de classes doivent être >= 0.")
        max_label = max(17, int(label.max().item()))
        lut = torch.arange(max_label + 1, device=label.device, dtype=torch.long)
        for left, right in self.LABEL_PAIRS:
            lut[left] = right
            lut[right] = left
        d["label"] = lut[label.long()].to(dtype=label.dtype)
        return d




class RandRigidRotate3Dd(RandomizableTransform, MapTransform):
    """Rotation 3D RIGIDE, sans RandAffined, sans zoom/cisaillement/miroir.

    Applique une seule rotation orthogonale aux images et aux labels.
    Les voxels hors du volume source deviennent exactement 0.
    Par défaut, ordre 0 pour l'image ET les labels : aucune intensité
    intermédiaire créée par l'interpolation (mais bords plus crénelés).

    ``max_degrees_xyz`` donne l'amplitude des angles autour de X(W), Y(H),
    Z(D), en degrés. Par défaut, seul Z pivote car D=64 est très petit
    par rapport à H=W=768 : les rotations X/Y coupent le patch en profondeur.

    ``spacing_zyx`` est l'espacement PHYSIQUE des voxels en (D,H,W),
    dans une même unité. Indispensable pour une rotation physiquement
    rigide autour de X/Y lorsque les voxels sont anisotropes.
    Les valeurs (1,1,1) supposent des voxels isotropes ; à remplacer
    par les vraies valeurs mesurées si on active les axes X/Y.
    """

    def __init__(
        self,
        keys=("image", "label"),
        prob: float = 0.3,
        max_degrees_xyz: tuple[float, float, float] = (0.0, 0.0, 2.5),
        spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
        image_order: int = 0,
    ):
        RandomizableTransform.__init__(self, prob=prob)
        MapTransform.__init__(self, keys=keys)
        if set(self.keys) != {"image", "label"}:
            raise ValueError("keys doit être ('image', 'label').")
        if len(max_degrees_xyz) != 3 or any(x < 0 for x in max_degrees_xyz):
            raise ValueError("max_degrees_xyz doit être un triplet >= 0.")
        if len(spacing_zyx) != 3 or any(x <= 0 for x in spacing_zyx):
            raise ValueError("spacing_zyx doit être un triplet > 0.")
        if image_order not in (0, 1):
            raise ValueError("image_order doit être 0 (nearest) ou 1 (linéaire).")
        self.max_degrees_xyz = tuple(float(x) for x in max_degrees_xyz)
        self.spacing_zyx = tuple(float(x) for x in spacing_zyx)
        self.image_order = image_order
        self.last_angles_xyz = (0.0, 0.0, 0.0)

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            self.last_angles_xyz = (0.0, 0.0, 0.0)
            return d

        # Un seul tirage d'angles : exactement le même pour image + label.
        angles = tuple(
            float(self.R.uniform(-angle, angle)) if angle else 0.0
            for angle in self.max_degrees_xyz
        )
        self.last_angles_xyz = angles
        # scipy Rotation retourne la matrice en ordre physique X,Y,Z.
        # Conversion vers l'ordre du tableau numpy : Z,Y,X = D,H,W.
        rotation_zyx = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()[::-1, ::-1]
        # SciPy attend une matrice INVERSE : coordonnées sortie -> entrée.
        # L'échelle du voxel est prise en compte pour conserver les distances
        # dans l'espace physique (rotation, pas déformation).
        spacing = np.asarray(self.spacing_zyx, dtype=np.float64)
        matrix = (rotation_zyx.T * spacing[np.newaxis, :]) / spacing[:, np.newaxis]

        for key in self.key_iterator(d):
            tensor = d[key]
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
                raise ValueError(f"{key} doit être un tenseur (C,D,H,W).")
            if tensor.device.type != "cpu":
                raise ValueError("Exécuter RandRigidRotate3Dd sur CPU dans le DataLoader.")
            shape = tuple(int(v) for v in tensor.shape[-3:])
            center = (np.asarray(shape, dtype=np.float64) - 1) / 2
            offset = center - matrix @ center
            src = tensor.detach().numpy()
            order = self.image_order if key == "image" else 0
            dtype = np.float32 if key == "image" else np.int64
            result = np.empty(src.shape, dtype=dtype)
            for channel in range(src.shape[0]):
                affine_transform(
                    src[channel],
                    matrix=matrix,
                    offset=offset,
                    output_shape=shape,
                    output=result[channel],
                    order=order,
                    mode="constant",
                    cval=0.0,
                    prefilter=False,
                )
            d[key] = torch.from_numpy(result).to(dtype=tensor.dtype)
        return d


# ---------------------------------------------------------------------------
# Transformations d'entraînement
# Le crop est déjà effectué directement pendant la lecture HDF5.
# ---------------------------------------------------------------------------

train_transform = Compose(
    [
        EnsureTyped(
            keys=["image", "label"],
            track_meta=False,
        ),

        # PREMIÈRE augmentation : flip gauche-droite AVANT toute rotation.
        # Appliqué ensemble à l'image et au masque ; les classes anatomiques
        # gauche/droite sont échangées simultanément (1<->5, 2<->6, etc.).
        # Les rotations suivantes opèrent sur cette paire déjà corrigée.
        RandFlipLRSwapLabelsd(
            keys=["image", "label"],
            prob=0.5,
        ),

        NormalizeIntensityd(
            keys=["image"],
            nonzero=False,
            channel_wise=True,
        ),

        # ---------------------------------
        # Intensité / qualité d'acquisition
        # ---------------------------------

        RandGaussianNoised(
            keys=["image"],
            prob=0.15,
            mean=0.0,
            std=0.03,
        ),

        RandGaussianSmoothd(
            keys=["image"],
            prob=0.15,
            sigma_x=(0.3, 0.8),
            sigma_y=(0.3, 0.8),
            sigma_z=(0.1, 0.4),
        ),

        RandBiasFieldd(
            keys=["image"],
            prob=0.15,
            degree=3,
            coeff_range=(0.0, 0.15),
        ),

        RandAdjustContrastd(
            keys=["image"],
            prob=0.15,
            gamma=(0.8, 1.2),
        ),

        RandScaleIntensityd(
            keys=["image"],
            factors=0.1,
            prob=0.15,
        ),

        RandShiftIntensityd(
            keys=["image"],
            offsets=0.1,
            prob=0.15,
        ),

        # La rotation exacte ne crée pas de valeurs interpolées.
        # ---------------------------------
        # Géométrie
        # ---------------------------------

        # Rotations exactes de 90°, 180° ou 270° autour de l'axe D / Z.
        # spatial_axes=(1, 2) désigne le plan H/W (sans l'axe canal).
        # Les échanges de labels ont déjà été effectués AVANT la rotation.
        # Pour conserver la forme après 90°/270°, H et W doivent être égaux.
        RandRotate90d(
            keys=["image", "label"],
            prob=0.5,
            max_k=3,
            spatial_axes=(1, 2),
        ),

        # Rotation RIGIDE de ±2,5° autour de Z, aucune dilatation ou miroir.
        # Toujours après le flip + remapping anatomique, jamais avant.
        # Pour X/Y, renseigner les vrais spacing_zyx et augmenter les angles
        # avec prudence (ex. 0.3°, 0.3°, 2.5° pour les patches peu profonds).
        RandRigidRotate3Dd(
            keys=["image", "label"],
            prob=0.3,
            max_degrees_xyz=(0.0, 0.0, 2.5),
            spacing_zyx=(1.0, 1.0, 1.0),
            image_order=0,  # Nearest = zéro nouvelle intensité interpolée.
        ),
    ]
)


# ---------------------------------------------------------------------------
# Transformations de validation
# Le dataset effectue plusieurs crops fixes répartis dans chaque volume.
# ---------------------------------------------------------------------------

val_transform = Compose([
    EnsureTyped(
        keys=["image", "label"],
        track_meta=False,
    ),
    NormalizeIntensityd(
        keys=["image"],
        nonzero=False,
        channel_wise=True,
    ),
])


def create_dataloaders(
    train_images_dir: str,
    train_labels_dir: str,
    val_images_dir: str,
    val_labels_dir: str,
    patch_size: Sequence[int] = (64, 512, 512),
    train_patches_per_volume: int = 8,
    val_grid_shape: Sequence[int] = (3, 4, 4),
    batch_size: int = 1,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
    drop_last: bool = True,
    train_zoom_prob: float = 0.5,
    train_zoom_range: Sequence[float] = (0.95, 1.05),
) -> tuple[DataLoader, DataLoader]:
    """
    Crée les DataLoader utilisés par train.py.

    En entraînement, chaque accès peut d'abord simuler un petit zoom du volume
    complet, puis produit un crop aléatoire synchronisé de l'image et du masque.
    En validation, une grille fixe de crops couvre des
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
        random_zoom_prob=train_zoom_prob,
        random_zoom_range=train_zoom_range,
    )

    val_dataset = HDF5SegmentationDataset(
        images_dir=val_images_dir,
        labels_dir=val_labels_dir,
        patch_size=patch_size,
        samples_per_volume=1,  # remplacé automatiquement par le produit de la grille
        random_crop=False,
        grid_shape=val_grid_shape,
        transform=val_transform,
        random_zoom_prob=0.0,  # Validation strictement déterministe.
    )

    common_loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers and num_workers > 0,
    }

    if num_workers > 0:
        common_loader_options["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=drop_last,
        **common_loader_options,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        drop_last=False,
        **common_loader_options,
    )

    return train_loader, val_loader
