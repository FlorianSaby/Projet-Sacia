#!/usr/bin/env python3
"""Inférence 3D compilée pour le UNet MONAI entraîné par train.py.

Le script accepte :
  - un fichier HDF5 unique ;
  - un dossier contenant plusieurs fichiers HDF5, parcouru récursivement.

Les prédictions sont sauvegardées sous forme de piles TIFF 3D.
L'inférence est effectuée directement par patches depuis le disque et les
résultats sont écrits dans un TIFF mappé sur disque. Le volume complet et la
carte de logits complète ne sont donc jamais chargés en RAM.
Chaque patch est normalisé indépendamment, comme dans le dataloader utilisé
pendant l'entraînement.

Exemples
--------
Un fichier :
    python inference.py \
        --checkpoint outputs/best_model.pt \
        --input dataset/data/test/images/cerveau.h5 \
        --output-dir predictions

Un dossier complet :
    python inference.py \
        --checkpoint outputs/best_model.pt \
        --input dataset/data/test/images \
        --output-dir predictions \
        --patch-batch-size 2

Désactiver torch.compile pour diagnostiquer un problème :
    python inference.py ... --no-compile
"""

from __future__ import annotations

import argparse
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import h5py
import numpy as np
import torch
import tifffile
from monai.networks.nets import UNet
from torch import Tensor, nn


# ---------------------------------------------------------------------------
# Modèle : doit rester identique à build_model() dans train.py.
# ---------------------------------------------------------------------------


def build_model(in_channels: int, num_classes: int) -> nn.Module:
    """Construit le même UNet 3D MONAI que celui utilisé à l'entraînement."""
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=num_classes,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
        norm="INSTANCE",
    )


class NormalizePatchThenPredict(nn.Module):
    """Normalise chaque canal de chaque patch, puis applique le réseau.

    Le dataloader d'entraînement applique NormalizeIntensityd après avoir lu
    un patch. Cette enveloppe reproduit ce comportement au moment où les
    patches d'inférence entrent dans le modèle.
    """

    def __init__(self, model: nn.Module, eps: float = 1e-8) -> None:
        super().__init__()
        self.model = model
        self.eps = float(eps)

    def forward(self, images: Tensor) -> Tensor:
        spatial_dims = tuple(range(2, images.ndim))
        mean = images.mean(dim=spatial_dims, keepdim=True)
        variance = (images - mean).square().mean(dim=spatial_dims, keepdim=True)
        std = variance.sqrt()
        normalized = torch.where(
            std > self.eps,
            (images - mean) / std.clamp_min(self.eps),
            images - mean,
        )
        return self.model(normalized)


# ---------------------------------------------------------------------------
# Description des tuiles lues et écrites.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TileSpec:
    read_slices: tuple[slice, slice, slice]
    write_slices: tuple[slice, slice, slice]
    crop_slices: tuple[slice, slice, slice]
    pad_width: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class LoadedModel:
    model: nn.Module
    configuration: dict[str, Any]
    in_channels: int
    num_classes: int
    class_values: tuple[int, ...]
    patch_size: tuple[int, int, int]
    compiled: bool


def positive_triplet(values: Sequence[int], name: str) -> tuple[int, int, int]:
    result = tuple(int(value) for value in values)
    if len(result) != 3 or any(value <= 0 for value in result):
        raise ValueError(f"{name} doit contenir trois entiers strictement positifs.")
    return result  # type: ignore[return-value]


def make_axis_tile(
    dimension: int,
    patch_size: int,
    output_start: int,
    output_stop: int,
) -> tuple[slice, slice, tuple[int, int]]:
    """Calcule lecture, crop de prédiction et padding pour un axe."""
    output_length = output_stop - output_start

    if dimension >= patch_size:
        desired_start = output_start - (patch_size - output_length) // 2
        read_start = min(max(desired_start, 0), dimension - patch_size)
        read_stop = read_start + patch_size
        crop_start = output_start - read_start
        crop_stop = crop_start + output_length
        return (
            slice(read_start, read_stop),
            slice(crop_start, crop_stop),
            (0, 0),
        )

    total_padding = patch_size - dimension
    pad_before = total_padding // 2
    pad_after = total_padding - pad_before
    crop_start = pad_before + output_start
    crop_stop = pad_before + output_stop
    return (
        slice(0, dimension),
        slice(crop_start, crop_stop),
        (pad_before, pad_after),
    )


def iter_tiles(
    volume_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    overlap: float,
) -> Iterator[TileSpec]:
    """Produit des tuiles couvrant exactement le volume.

    La partie centrale de chaque prédiction est écrite une seule fois. Les
    marges du patch fournissent du contexte au réseau sans nécessiter une
    carte d'accumulation de logits de la taille du volume complet.
    """
    core_size = tuple(
        max(1, min(patch, int(round(patch * (1.0 - overlap)))))
        for patch in patch_size
    )

    write_step = tuple(
        dimension if dimension <= patch else core
        for dimension, patch, core in zip(volume_shape, patch_size, core_size)
    )
    starts_per_axis = [
        range(0, dimension, step)
        for dimension, step in zip(volume_shape, write_step)
    ]

    for start_d in starts_per_axis[0]:
        stop_d = min(start_d + write_step[0], volume_shape[0])
        for start_h in starts_per_axis[1]:
            stop_h = min(start_h + write_step[1], volume_shape[1])
            for start_w in starts_per_axis[2]:
                stop_w = min(start_w + write_step[2], volume_shape[2])

                output_bounds = (
                    (start_d, stop_d),
                    (start_h, stop_h),
                    (start_w, stop_w),
                )

                read_slices: list[slice] = []
                crop_slices: list[slice] = []
                pad_width: list[tuple[int, int]] = []

                for dimension, patch, (output_start, output_stop) in zip(
                    volume_shape,
                    patch_size,
                    output_bounds,
                ):
                    read_slice, crop_slice, axis_padding = make_axis_tile(
                        dimension=dimension,
                        patch_size=patch,
                        output_start=output_start,
                        output_stop=output_stop,
                    )
                    read_slices.append(read_slice)
                    crop_slices.append(crop_slice)
                    pad_width.append(axis_padding)

                yield TileSpec(
                    read_slices=tuple(read_slices),  # type: ignore[arg-type]
                    write_slices=(
                        slice(start_d, stop_d),
                        slice(start_h, stop_h),
                        slice(start_w, stop_w),
                    ),
                    crop_slices=tuple(crop_slices),  # type: ignore[arg-type]
                    pad_width=tuple(pad_width),  # type: ignore[arg-type]
                )


def count_tiles(
    volume_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    overlap: float,
) -> int:
    core_size = tuple(
        max(1, min(patch, int(round(patch * (1.0 - overlap)))))
        for patch in patch_size
    )
    return math.prod(
        1 if dimension <= patch else math.ceil(dimension / core)
        for dimension, patch, core in zip(volume_shape, patch_size, core_size)
    )


# ---------------------------------------------------------------------------
# Checkpoint et compilation.
# ---------------------------------------------------------------------------


def torch_load_checkpoint(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # Compatibilité avec les versions de PyTorch antérieures à weights_only.
        return torch.load(path, map_location="cpu")


def strip_common_state_dict_prefixes(
    state_dict: dict[str, Tensor],
) -> dict[str, Tensor]:
    """Retire les préfixes ajoutés par DDP ou torch.compile si nécessaire."""
    result = dict(state_dict)
    prefixes = ("module.", "_orig_mod.")

    changed = True
    while changed and result:
        changed = False
        for prefix in prefixes:
            if all(key.startswith(prefix) for key in result):
                result = {key[len(prefix):]: value for key, value in result.items()}
                changed = True

    return result


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA a été demandé, mais aucun GPU CUDA n'est disponible.")
    return device


def load_model(
    checkpoint_path: Path,
    device: torch.device,
    in_channels_override: int | None,
    num_classes_override: int | None,
    patch_size_override: Sequence[int] | None,
    compile_model: bool,
    compile_mode: str,
    strict_compile: bool,
) -> LoadedModel:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")

    checkpoint = torch_load_checkpoint(checkpoint_path)

    if not isinstance(checkpoint, dict):
        raise TypeError("Le checkpoint doit être un dictionnaire PyTorch.")

    configuration = checkpoint.get("configuration", {})
    if not isinstance(configuration, dict):
        configuration = {}

    in_channels_value = (
        in_channels_override
        if in_channels_override is not None
        else configuration.get("in_channels")
    )
    num_classes_value = (
        num_classes_override
        if num_classes_override is not None
        else configuration.get("num_classes")
    )
    patch_size_value = (
        patch_size_override
        if patch_size_override is not None
        else configuration.get("patch_size", (64, 256, 256))
    )

    if in_channels_value is None:
        raise ValueError(
            "in_channels est absent du checkpoint. Utilise --in-channels."
        )
    if num_classes_value is None:
        raise ValueError(
            "num_classes est absent du checkpoint. Utilise --num-classes."
        )

    in_channels = int(in_channels_value)
    num_classes = int(num_classes_value)
    patch_size = positive_triplet(patch_size_value, "patch_size")

    if in_channels != 1:
        raise ValueError(
            "Ce script lit actuellement des volumes HDF5 3D mono-canaux. "
            f"Le checkpoint demande in_channels={in_channels}."
        )
    if num_classes <= 1:
        raise ValueError(f"num_classes doit être supérieur à 1, reçu {num_classes}.")

    class_values_raw = configuration.get("class_values", list(range(num_classes)))
    class_values = tuple(int(value) for value in class_values_raw)
    if len(class_values) != num_classes:
        raise ValueError(
            "Le nombre de class_values du checkpoint ne correspond pas à "
            f"num_classes : {class_values} contre {num_classes}."
        )

    base_model = build_model(
        in_channels=in_channels,
        num_classes=num_classes,
    )

    state_dict_raw = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state_dict_raw, dict):
        raise TypeError("Aucun model_state_dict valide dans le checkpoint.")

    state_dict = strip_common_state_dict_prefixes(state_dict_raw)
    base_model.load_state_dict(state_dict, strict=True)
    base_model.eval()

    model: nn.Module = NormalizePatchThenPredict(base_model).to(device)
    model.eval()

    compiled = False
    if compile_model:
        if not hasattr(torch, "compile"):
            message = "Cette version de PyTorch ne fournit pas torch.compile."
            if strict_compile:
                raise RuntimeError(message)
            print(f"Avertissement : {message} Exécution en mode eager.")
        else:
            try:
                model = torch.compile(
                    model,
                    mode=compile_mode,
                    fullgraph=False,
                    dynamic=False,
                )
                compiled = True
            except Exception as error:
                if strict_compile:
                    raise RuntimeError("Échec de torch.compile.") from error
                print(
                    "Avertissement : torch.compile a échoué avant l'inférence ; "
                    f"mode eager utilisé. Détail : {error}"
                )

    return LoadedModel(
        model=model,
        configuration=configuration,
        in_channels=in_channels,
        num_classes=num_classes,
        class_values=class_values,
        patch_size=patch_size,
        compiled=compiled,
    )


# ---------------------------------------------------------------------------
# Lecture des entrées et écriture des prédictions.
# ---------------------------------------------------------------------------


def find_image_dataset(
    h5_file: h5py.File,
    file_path: Path,
    requested_key: str | None,
) -> h5py.Dataset:
    candidates = (requested_key,) if requested_key else ("image", "volume")

    for key in candidates:
        if key is None:
            continue
        if key in h5_file and isinstance(h5_file[key], h5py.Dataset):
            return h5_file[key]

    raise KeyError(
        f"Aucun dataset image parmi {candidates} dans {file_path}. "
        f"Clés disponibles : {list(h5_file.keys())}"
    )


def collect_input_files(input_path: Path) -> tuple[list[Path], Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in {".h5", ".hdf5"}:
            raise ValueError("Le fichier d'entrée doit être un fichier .h5 ou .hdf5.")
        return [input_path], input_path.parent

    if input_path.is_dir():
        files = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
        )
        if not files:
            raise RuntimeError(f"Aucun fichier HDF5 trouvé dans {input_path}")
        return files, input_path

    raise FileNotFoundError(f"Entrée introuvable : {input_path}")


def output_dtype_for_classes(class_values: Sequence[int]) -> np.dtype[Any]:
    minimum = min(class_values)
    maximum = max(class_values)
    if minimum >= 0 and maximum <= np.iinfo(np.uint8).max:
        return np.dtype(np.uint8)
    if minimum >= 0 and maximum <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    return np.dtype(np.int32)


def tiff_needs_bigtiff(
    shape: Sequence[int],
    dtype: np.dtype[Any],
) -> bool:
    """Retourne True lorsque le volume risque de dépasser la limite TIFF de 4 Gio."""
    size_bytes = math.prod(int(value) for value in shape) * dtype.itemsize
    return size_bytes >= (4 * 1024**3 - 32 * 1024**2)


def create_tiff_memmap(
    path: Path,
    shape: tuple[int, int, int],
    dtype: np.dtype[Any],
    metadata: dict[str, Any],
) -> np.memmap[Any, Any]:
    """Crée une pile TIFF 3D non compressée et directement modifiable sur disque."""
    return tifffile.memmap(
        path,
        shape=shape,
        dtype=dtype,
        photometric="minisblack",
        metadata={"axes": "ZYX", **metadata},
        bigtiff=tiff_needs_bigtiff(shape, dtype),
    )


def autocast_context(
    device: torch.device,
    enabled: bool,
    dtype: torch.dtype,
):
    if enabled:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return nullcontext()


def read_tile(
    image_dataset: h5py.Dataset,
    tile: TileSpec,
    expected_patch_size: tuple[int, int, int],
) -> Tensor:
    array = np.asarray(image_dataset[tile.read_slices], dtype=np.float32)

    if not np.all(np.isfinite(array)):
        raise ValueError("Le patch contient des valeurs NaN ou infinies.")

    if any(before or after for before, after in tile.pad_width):
        array = np.pad(array, tile.pad_width, mode="edge")

    if tuple(array.shape) != expected_patch_size:
        raise RuntimeError(
            f"Patch de forme {tuple(array.shape)}, attendu {expected_patch_size}."
        )

    # (D, H, W) -> (C=1, D, H, W)
    return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0)


def run_model_batch(
    model: nn.Module,
    patches: list[Tensor],
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    class_values_tensor: Tensor,
    save_confidence: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    real_batch_size = len(patches)
    if real_batch_size == 0:
        raise ValueError("Le batch de patches est vide.")

    # Garde une forme de batch constante pour éviter une recompilation du dernier
    # batch lorsque torch.compile est activé.
    while len(patches) < batch_size:
        patches.append(patches[-1])

    images = torch.stack(patches, dim=0).to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    with torch.inference_mode(), autocast_context(
        device=device,
        enabled=amp_enabled,
        dtype=amp_dtype,
    ):
        logits = model(images)
        class_indices = logits.argmax(dim=1)
        predictions = class_values_tensor[class_indices]

        confidence: Tensor | None = None
        if save_confidence:
            confidence = logits.softmax(dim=1).amax(dim=1)

    predictions_np = predictions[:real_batch_size].to("cpu").numpy()
    confidence_np = (
        None
        if confidence is None
        else confidence[:real_batch_size].float().to("cpu").numpy()
    )
    return predictions_np, confidence_np


def warm_up_model(
    model: nn.Module,
    patch_size: tuple[int, int, int],
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    """Déclenche la compilation avec la forme réellement utilisée ensuite."""
    dummy = torch.zeros(
        (batch_size, 1, *patch_size),
        device=device,
        dtype=torch.float32,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    with torch.inference_mode(), autocast_context(
        device=device,
        enabled=amp_enabled,
        dtype=amp_dtype,
    ):
        _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start


def predict_file(
    source_path: Path,
    output_path: Path,
    loaded_model: LoadedModel,
    device: torch.device,
    overlap: float,
    patch_batch_size: int,
    dataset_key: str | None,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    save_confidence: bool,
    overwrite: bool,
    checkpoint_path: Path,
) -> None:
    if output_path.resolve() == source_path.resolve():
        raise ValueError(
            "Le chemin de sortie est identique au fichier source. "
            "Choisis un autre --output-dir."
        )

    confidence_path = output_path.with_name(
        f"{output_path.stem}_confidence{output_path.suffix}"
    )

    if output_path.exists() and not overwrite:
        print(f"Ignoré, sortie déjà présente : {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f"{output_path.stem}.partial{output_path.suffix}"
    )
    temporary_confidence_path = confidence_path.with_name(
        f"{confidence_path.stem}.partial{confidence_path.suffix}"
    )

    for path in (temporary_path, temporary_confidence_path):
        if path.exists():
            path.unlink()

    class_values_tensor = torch.tensor(
        loaded_model.class_values,
        dtype=torch.long,
        device=device,
    )
    prediction_dtype = output_dtype_for_classes(loaded_model.class_values)

    prediction_memmap: np.memmap[Any, Any] | None = None
    confidence_memmap: np.memmap[Any, Any] | None = None
    start_time = time.perf_counter()

    try:
        with h5py.File(source_path, "r") as source_h5:
            image_dataset = find_image_dataset(
                source_h5,
                file_path=source_path,
                requested_key=dataset_key,
            )

            if image_dataset.ndim != 3:
                raise ValueError(
                    "Le volume doit être 3D avec la forme (D, H, W), reçu "
                    f"{tuple(image_dataset.shape)} dans {source_path}."
                )

            volume_shape = tuple(int(value) for value in image_dataset.shape)
            if any(value <= 0 for value in volume_shape):
                raise ValueError(f"Volume vide ou invalide : {volume_shape}")

            total_tiles = count_tiles(
                volume_shape=volume_shape,
                patch_size=loaded_model.patch_size,
                overlap=overlap,
            )

            print(
                f"\n{source_path}\n"
                f"  forme        : {volume_shape}\n"
                f"  patches      : {total_tiles}\n"
                f"  sortie       : {output_path}"
            )
            if save_confidence:
                print(f"  confiance    : {confidence_path}")

            common_metadata: dict[str, Any] = {
                "source_file": str(source_path.resolve()),
                "source_dataset": image_dataset.name,
                "checkpoint": str(checkpoint_path.resolve()),
                "model": "MONAI UNet 3D",
                "patch_size": list(loaded_model.patch_size),
                "overlap": float(overlap),
                "class_values": list(loaded_model.class_values),
                "torch_compile": bool(loaded_model.compiled),
            }

            prediction_memmap = create_tiff_memmap(
                temporary_path,
                shape=volume_shape,
                dtype=prediction_dtype,
                metadata={**common_metadata, "content": "prediction"},
            )

            if save_confidence:
                confidence_memmap = create_tiff_memmap(
                    temporary_confidence_path,
                    shape=volume_shape,
                    dtype=np.dtype(np.float16),
                    metadata={**common_metadata, "content": "confidence"},
                )

            pending_patches: list[Tensor] = []
            pending_tiles: list[TileSpec] = []
            processed_tiles = 0

            def flush_pending() -> None:
                nonlocal processed_tiles
                if not pending_patches:
                    return

                predictions, confidences = run_model_batch(
                    model=loaded_model.model,
                    patches=list(pending_patches),
                    batch_size=patch_batch_size,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    class_values_tensor=class_values_tensor,
                    save_confidence=save_confidence,
                )

                for index, tile in enumerate(pending_tiles):
                    prediction_core = predictions[index][tile.crop_slices]
                    prediction_memmap[tile.write_slices] = prediction_core

                    if confidence_memmap is not None and confidences is not None:
                        confidence_core = confidences[index][tile.crop_slices]
                        confidence_memmap[tile.write_slices] = confidence_core.astype(
                            np.float16,
                            copy=False,
                        )

                processed_tiles += len(pending_tiles)
                pending_patches.clear()
                pending_tiles.clear()

                if (
                    processed_tiles == total_tiles
                    or processed_tiles % max(1, total_tiles // 20) == 0
                ):
                    percentage = 100.0 * processed_tiles / total_tiles
                    print(
                        f"  progression  : {processed_tiles}/{total_tiles} "
                        f"({percentage:5.1f}%)",
                        flush=True,
                    )

            for tile in iter_tiles(
                volume_shape=volume_shape,
                patch_size=loaded_model.patch_size,
                overlap=overlap,
            ):
                try:
                    patch = read_tile(
                        image_dataset=image_dataset,
                        tile=tile,
                        expected_patch_size=loaded_model.patch_size,
                    )
                except Exception as error:
                    raise RuntimeError(
                        f"Erreur pendant la lecture d'un patch de {source_path}."
                    ) from error

                pending_patches.append(patch)
                pending_tiles.append(tile)

                if len(pending_patches) == patch_batch_size:
                    flush_pending()

            flush_pending()
            prediction_memmap.flush()
            if confidence_memmap is not None:
                confidence_memmap.flush()

        # Ferme explicitement les fichiers mappés avant leur renommage.
        del prediction_memmap
        prediction_memmap = None
        if confidence_memmap is not None:
            del confidence_memmap
            confidence_memmap = None

        # La prédiction principale est renommée en dernier : sa présence indique
        # que toutes les sorties demandées ont été correctement finalisées.
        if save_confidence:
            os.replace(temporary_confidence_path, confidence_path)
        elif overwrite and confidence_path.exists():
            confidence_path.unlink()

        os.replace(temporary_path, output_path)
        elapsed = time.perf_counter() - start_time
        print(f"  terminé      : {elapsed:.2f} s")

    except Exception:
        if prediction_memmap is not None:
            try:
                prediction_memmap.flush()
            except Exception:
                pass
            del prediction_memmap
        if confidence_memmap is not None:
            try:
                confidence_memmap.flush()
            except Exception:
                pass
            del confidence_memmap

        for path in (temporary_path, temporary_confidence_path):
            if path.exists():
                path.unlink()
        raise


# ---------------------------------------------------------------------------
# Interface en ligne de commande.
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inférence de segmentation 3D depuis HDF5 vers TIFF avec le UNet MONAI, "
            "torch.compile et traitement hors mémoire."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Checkpoint produit par train.py, par exemple outputs/best_model.pt.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Fichier HDF5 ou dossier de fichiers HDF5.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./predictions"),
        help="Dossier racine des prédictions.",
    )
    parser.add_argument(
        "--dataset-key",
        type=str,
        default=None,
        help="Clé HDF5 à lire. Par défaut : détection automatique image/volume.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        metavar=("D", "H", "W"),
        default=None,
        help="Remplace la taille de patch enregistrée dans le checkpoint.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.25,
        help=(
            "Fraction du patch conservée comme contexte autour de la zone écrite "
            "(défaut : 0.25)."
        ),
    )
    parser.add_argument(
        "--patch-batch-size",
        type=int,
        default=1,
        help="Nombre de patches inférés simultanément sur le GPU.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cpu, cuda ou cuda:N.",
    )
    parser.add_argument(
        "--in-channels",
        type=int,
        default=None,
        help="À utiliser seulement si cette valeur manque dans le checkpoint.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help="À utiliser seulement si cette valeur manque dans le checkpoint.",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Active torch.compile (activé par défaut).",
    )
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="reduce-overhead",
        help="Mode transmis à torch.compile.",
    )
    parser.add_argument(
        "--strict-compile",
        action="store_true",
        help="Arrête le programme au lieu de revenir en eager si la compilation échoue.",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Précision mixte CUDA, activée par défaut.",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("float16", "bfloat16"),
        default="float16",
        help="Type utilisé par l'autocast CUDA.",
    )
    parser.add_argument(
        "--save-confidence",
        action="store_true",
        help="Ajoute un TIFF séparé *_confidence.tif en float16.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remplace les prédictions déjà présentes.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.overlap < 1.0:
        raise ValueError("--overlap doit être compris entre 0 inclus et 1 exclu.")
    if args.patch_batch_size <= 0:
        raise ValueError("--patch-batch-size doit être strictement positif.")
    if args.in_channels is not None and args.in_channels <= 0:
        raise ValueError("--in-channels doit être strictement positif.")
    if args.num_classes is not None and args.num_classes <= 1:
        raise ValueError("--num-classes doit être supérieur à 1.")


def main() -> None:
    args = parse_args()
    validate_args(args)

    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    amp_dtype = (
        torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
    )

    input_files, input_root = collect_input_files(args.input)
    loaded_model = load_model(
        checkpoint_path=args.checkpoint,
        device=device,
        in_channels_override=args.in_channels,
        num_classes_override=args.num_classes,
        patch_size_override=args.patch_size,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        strict_compile=args.strict_compile,
    )

    print(f"Device             : {device}")
    print(f"Précision mixte    : {amp_enabled} ({args.amp_dtype})")
    print(f"torch.compile      : {loaded_model.compiled}")
    print(f"Taille des patches : {loaded_model.patch_size}")
    print(f"Nombre de classes  : {loaded_model.num_classes}")
    print(f"Valeurs de classes : {loaded_model.class_values}")
    print(f"Fichiers à traiter : {len(input_files)}")

    try:
        warmup_time = warm_up_model(
            model=loaded_model.model,
            patch_size=loaded_model.patch_size,
            batch_size=args.patch_batch_size,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
    except Exception as error:
        # La majorité des erreurs de torch.compile surviennent au premier appel,
        # et non pendant torch.compile(...) lui-même.
        if args.compile and not args.strict_compile:
            print(
                "Avertissement : la compilation a échoué pendant le warm-up ; "
                f"repli en mode eager. Détail : {error}"
            )
            loaded_model = load_model(
                checkpoint_path=args.checkpoint,
                device=device,
                in_channels_override=args.in_channels,
                num_classes_override=args.num_classes,
                patch_size_override=args.patch_size,
                compile_model=False,
                compile_mode=args.compile_mode,
                strict_compile=False,
            )
            warmup_time = warm_up_model(
                model=loaded_model.model,
                patch_size=loaded_model.patch_size,
                batch_size=args.patch_batch_size,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            print("torch.compile      : False (repli eager)")
        else:
            raise

    print(f"Warm-up/compilation: {warmup_time:.2f} s")

    global_start = time.perf_counter()
    failures: list[tuple[Path, str]] = []

    for source_path in input_files:
        relative_path = source_path.relative_to(input_root)
        output_path = args.output_dir / relative_path
        output_path = output_path.with_suffix(".tif")

        try:
            predict_file(
                source_path=source_path,
                output_path=output_path,
                loaded_model=loaded_model,
                device=device,
                overlap=args.overlap,
                patch_batch_size=args.patch_batch_size,
                dataset_key=args.dataset_key,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                save_confidence=args.save_confidence,
                overwrite=args.overwrite,
                checkpoint_path=args.checkpoint,
            )
        except Exception as error:
            failures.append((source_path, str(error)))
            print(f"ÉCHEC : {source_path} : {error}")

    total_time = time.perf_counter() - global_start
    print(f"\nInférence terminée en {total_time:.2f} s.")

    if failures:
        print(f"{len(failures)} fichier(s) en échec :")
        for path, message in failures:
            print(f"  - {path}: {message}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

