#!/usr/bin/env python3
"""Inférence 3D compilée pour le UNet MONAI entraîné par train.py.

Le script accepte :
  - un fichier HDF5 unique ;
  - un dossier contenant plusieurs fichiers HDF5, parcouru récursivement.

Les prédictions sont sauvegardées sous forme de piles TIFF 3D.
L'inférence est effectuée directement par patches depuis le disque, avec
fusion pondérée des logits sur les zones recouvrantes (overlap-add). Une
mémoire tampon circulaire limitée à une profondeur de patch évite de charger
la carte complète des logits ; si besoin, le tampon est stocké sur disque.
Sans --save-confidence, la somme des poids est éliminée car elle n'affecte
pas l'argmax. Prélecture asynchrone HDF5 avec mémoire contiguë optionnelle.
Chaque patch est normalisé indépendamment, comme à l'entraînement.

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
        --patch-batch-size 64

Désactiver torch.compile pour diagnostiquer un problème :
    python inference.py ... --no-compile
"""

from __future__ import annotations

import argparse
import math
import os
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor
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


def axis_windows(
    dimension: int,
    patch_size: int,
    overlap: float,
) -> list[tuple[slice, slice, slice, tuple[int, int]]]:
    """Fenêtres (lecture, écriture, crop valide, padding) d'un axe.

    Les fenêtres *se chevauchent réellement* : à la différence de la stratégie
    core-only, chaque voxel peut recevoir plusieurs prédictions à fusionner.
    """
    if dimension <= patch_size:
        padding = patch_size - dimension
        before = padding // 2
        after = padding - before
        return [(slice(0, dimension), slice(0, dimension),
                 slice(before, before + dimension), (before, after))]

    stride = max(1, int(round(patch_size * (1.0 - overlap))))
    last_start = dimension - patch_size
    starts = list(range(0, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)
    return [(slice(start, start + patch_size),
             slice(start, start + patch_size),
             slice(0, patch_size), (0, 0)) for start in starts]


def iter_tiles(
    volume_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    overlap: float,
) -> Iterator[TileSpec]:
    """Itère par couches Z, puis Y, puis X pour permettre la fusion en streaming."""
    d_windows, h_windows, w_windows = (
        axis_windows(dim, size, overlap)
        for dim, size in zip(volume_shape, patch_size)
    )
    for d in d_windows:
        for h in h_windows:
            for w in w_windows:
                yield TileSpec(
                    read_slices=(d[0], h[0], w[0]),
                    write_slices=(d[1], h[1], w[1]),
                    crop_slices=(d[2], h[2], w[2]),
                    pad_width=(d[3], h[3], w[3]),
                )


def count_tiles(
    volume_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    overlap: float,
) -> int:
    return math.prod(
        len(axis_windows(dimension, patch, overlap))
        for dimension, patch in zip(volume_shape, patch_size)
    )


def make_blend_kernel(
    patch_size: tuple[int, int, int],
    mode: str,
    sigma_scale: float,
) -> np.ndarray:
    """Pondération symétrique 3D ; jamais nulle même en bord de volume."""
    if mode == "constant":
        return np.ones(patch_size, dtype=np.float32)

    axes: list[np.ndarray] = []
    for size in patch_size:
        coordinates = np.arange(size, dtype=np.float32) - (size - 1) / 2
        sigma = max(sigma_scale * size, 1e-6)
        axes.append(np.exp(-0.5 * (coordinates / sigma) ** 2))
    kernel = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    # Evite les poids quasi-nuls aux limites globales de l'image.
    return np.maximum(kernel, 1e-3).astype(np.float32, copy=False)


def ring_segments(global_start: int, length: int, capacity: int) -> Iterator[tuple[slice, slice]]:
    """Convertit un segment Z global en 1 ou 2 segments du tampon circulaire."""
    offset = 0
    while offset < length:
        first = (global_start + offset) % capacity
        segment_length = min(capacity - first, length - offset)
        yield slice(first, first + segment_length), slice(offset, offset + segment_length)
        offset += segment_length


def allocate_blend_buffers(
    shape: tuple[int, int, int],
    channels: int,
    depth_capacity: int,
    memory_limit_mb: int,
    scratch_dir: Path,
    save_confidence: bool,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Réserve uniquement les scores nécessaires pour l'argmax.

    Sans carte de confiance, la somme des poids ne sert à rien pour l'argmax :
    diviser chaque classe par un même dénominateur positif ne change pas
    la classe gagnante. Pour le binaire, on ne stocke qu'un logit différentiel.
    """
    _, height, width = shape
    score_shape = (channels, depth_capacity, height, width)
    weight_shape = (depth_capacity, height, width)
    nbytes = math.prod(score_shape) * 4
    if save_confidence:
        nbytes += math.prod(weight_shape) * 4
    print(f"  tampon fusion  : {nbytes / 1024**2:.1f} Mio ", end="")

    if nbytes <= memory_limit_mb * 1024**2:
        scores = np.zeros(score_shape, dtype=np.float32)
        weights = np.zeros(weight_shape, dtype=np.float32) if save_confidence else None
        print("(RAM)")
        return scores, weights, False

    print("(disque temporaire / memmap)")
    scores = np.memmap(
        scratch_dir / "scores.raw", mode="w+", dtype=np.float32, shape=score_shape
    )
    scores[:] = 0
    weights = None
    if save_confidence:
        weights = np.memmap(
            scratch_dir / "weights.raw", mode="w+", dtype=np.float32,
            shape=weight_shape,
        )
        weights[:] = 0
    return scores, weights, True

def add_weighted_logits(
    scores_sum: np.ndarray,
    weights_sum: np.ndarray | None,
    tile: TileSpec,
    logits: np.ndarray,
    kernel: np.ndarray,
) -> None:
    """Accumule les logits pondérés en RAM ou memmap, en tranches Z."""
    valid_logits = logits[(slice(None),) + tile.crop_slices]
    valid_weights = kernel[tile.crop_slices]
    z, y, x = tile.write_slices
    capacity = scores_sum.shape[1]
    for ring_z, local_z in ring_segments(z.start, z.stop - z.start, capacity):
        local_weights = valid_weights[local_z]
        # Ce lot de logits CPU ne sera plus réutilisé : pondération en place.
        # Évite une grande allocation intermédiaire (C x D x H x W).
        block = valid_logits[:, local_z]
        np.multiply(block, local_weights[None], out=block)
        scores_sum[:, ring_z, y, x] += block
        if weights_sum is not None:
            weights_sum[ring_z, y, x] += local_weights

def finalize_depth_interval(
    scores_sum: np.ndarray,
    weights_sum: np.ndarray | None,
    start: int,
    stop: int,
    class_values: np.ndarray,
    prediction_memmap: np.memmap,
    confidence_memmap: np.memmap | None,
    chunk_size: int = 128,
) -> None:
    """Convertit en labels le Z terminé, puis remet les cases du ring à zéro.

    Sans confiance : aucune division, aucune carte de poids, aucun softmax.
    Avec confiance : moyenne des logits avant softmax, comme l'original.
    """
    height, width = prediction_memmap.shape[1:]
    capacity = scores_sum.shape[1]
    is_binary = len(class_values) == 2
    for ring_z, local_z in ring_segments(start, stop - start, capacity):
        global_z = slice(start + local_z.start, start + local_z.stop)
        for y0 in range(0, height, chunk_size):
            y = slice(y0, min(height, y0 + chunk_size))
            for x0 in range(0, width, chunk_size):
                x = slice(x0, min(width, x0 + chunk_size))
                scores = scores_sum[:, ring_z, y, x]

                if confidence_memmap is None:
                    if is_binary:
                        class_index = (scores[0] > 0).astype(np.uint8)
                    else:
                        class_index = np.argmax(scores, axis=0)
                else:
                    if weights_sum is None:
                        raise RuntimeError("Tampon de poids absent pour la confiance.")
                    weights = weights_sum[ring_z, y, x]
                    if np.any(weights <= 0):
                        raise RuntimeError(f"Voxels sans prédiction : {global_z}, {y}, {x}")
                    # Une seule copie des scores, réutilisée pendant le softmax.
                    avg_logits = np.array(scores, copy=True)
                    avg_logits /= weights[None]
                    if is_binary:
                        difference = avg_logits[0]
                        class_index = (difference > 0).astype(np.uint8)
                        confidence = 1 / (1 + np.exp(-np.abs(difference)))
                    else:
                        class_index = np.argmax(avg_logits, axis=0)
                        avg_logits -= np.max(avg_logits, axis=0, keepdims=True)
                        np.exp(avg_logits, out=avg_logits)
                        confidence = 1.0 / np.sum(avg_logits, axis=0)
                    confidence_memmap[global_z, y, x] = confidence.astype(np.float16)

                prediction_memmap[global_z, y, x] = class_values[class_index]
                # Remise à zéro seulement après que toutes les fenêtres voisines
                # en Z ont contribué (appel déclenché à la transition des Z).
                scores[:] = 0
                if weights_sum is not None:
                    weights_sum[ring_z, y, x] = 0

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


def iter_tile_batches(
    volume_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    overlap: float,
    batch_size: int,
) -> Iterator[tuple[int, list[TileSpec]]]:
    """Lots à Z constant afin de finaliser les anciens Z sans risque."""
    depths, heights, widths = (
        axis_windows(dim, patch, overlap)
        for dim, patch in zip(volume_shape, patch_size)
    )
    for depth in depths:
        pending: list[TileSpec] = []
        for height in heights:
            for width in widths:
                pending.append(TileSpec(
                    read_slices=(depth[0], height[0], width[0]),
                    write_slices=(depth[1], height[1], width[1]),
                    crop_slices=(depth[2], height[2], width[2]),
                    pad_width=(depth[3], height[3], width[3]),
                ))
                if len(pending) == batch_size:
                    yield depth[1].start, pending
                    pending = []
        if pending:
            yield depth[1].start, pending


def read_patch_batch(
    image_dataset: h5py.Dataset,
    tiles: list[TileSpec],
    patch_size: tuple[int, int, int],
    batch_size: int,
    pin_memory: bool,
    check_finite: bool,
) -> torch.Tensor:
    """HDF5 -> un batch contigu directement (sans stack ni copies de patches).

    read_direct effectue aussi la conversion éventuelle uint16 -> float32 dans
    HDF5. Le tableau numpy partage le stockage du Tensor, épinglé si demandé.
    """
    result = torch.empty(
        (batch_size, 1, *patch_size), dtype=torch.float32,
        pin_memory=pin_memory,
    )
    destination = result.numpy()
    for index, tile in enumerate(tiles):
        target = destination[index, 0]
        needs_padding = any(a or b for a, b in tile.pad_width)
        if needs_padding:
            target.fill(0)
        dest_slices = tuple(
            slice(before, before + (region.stop - region.start))
            for (before, _), region in zip(tile.pad_width, tile.read_slices)
        )
        image_dataset.read_direct(
            target, source_sel=tile.read_slices, dest_sel=dest_slices
        )
        if check_finite and not np.isfinite(target).all():
            raise ValueError(f"NaN ou infini dans le patch {tile.read_slices}")
    if len(tiles) < batch_size:
        # Taille GPU stable pour torch.compile (dernier patch dupliqué).
        for index in range(len(tiles), batch_size):
            destination[index] = destination[len(tiles) - 1]
    return result


def iter_loaded_batches(
    image_dataset: h5py.Dataset,
    volume_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    overlap: float,
    batch_size: int,
    prefetch: bool,
    pin_memory: bool,
    check_finite: bool,
) -> Iterator[tuple[int, list[TileSpec], torch.Tensor]]:
    """Une lecture HDF5 en avance pendant l'inférence / fusion du lot courant."""
    batches = iter(iter_tile_batches(volume_shape, patch_size, overlap, batch_size))

    def load(entry: tuple[int, list[TileSpec]]):
        depth, tiles = entry
        try:
            data = read_patch_batch(
                image_dataset, tiles, patch_size, batch_size, pin_memory, check_finite
            )
        except Exception as error:
            raise RuntimeError(
                f"Erreur HDF5 pendant la lecture des patches Z={depth}"
            ) from error
        return depth, tiles, data

    if not prefetch:
        for entry in batches:
            yield load(entry)
        return

    # Un seul worker est intentionnel : h5py sérialise les accès à HDF5.
    # Une seule tâche future est lancée à l'avance (RAM bornée à deux lots).
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hdf5-reader") as pool:
        entry = next(batches, None)
        if entry is None:
            return
        future = pool.submit(load, entry)
        while future is not None:
            current = future.result()
            entry = next(batches, None)
            future = pool.submit(load, entry) if entry is not None else None
            yield current


def run_model_batch(
    model: nn.Module,
    images_cpu: Tensor,
    actual_batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_classes: int,
) -> np.ndarray:
    """Une seule copie vers le GPU et retour du strict nécessaire en float32."""
    images = images_cpu.to(device=device, non_blocking=(device.type == "cuda"))
    with torch.inference_mode(), autocast_context(
        device=device, enabled=amp_enabled, dtype=amp_dtype,
    ):
        logits = model(images)
        if num_classes == 2:
            # Soustraction APRÈS conversion en float32 pour éviter l'arrondi
            # supplémentaire de la soustraction BF16/FP16.
            logits = logits[:, 1:2].float() - logits[:, 0:1].float()
        else:
            logits = logits.float()
    return logits[:actual_batch_size].cpu().numpy()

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


def prediction_is_complete(
    output_path: Path,
    *,
    save_confidence: bool,
    overwrite: bool,
) -> bool:
    """Permet la reprise fichier par fichier, sans considérer les .partial.

    Les fichiers définitifs sont publiés uniquement après un flush et un
    renommage atomique à la fin du traitement. Une sortie absente ou vide
    doit être recalculée. Si demandée, la confiance doit aussi être présente.
    """
    if overwrite or not output_path.is_file() or output_path.stat().st_size == 0:
        return False
    if save_confidence:
        confidence_path = output_path.with_name(
            f"{output_path.stem}_confidence{output_path.suffix}"
        )
        if not confidence_path.is_file() or confidence_path.stat().st_size == 0:
            return False
    return True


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
    blend_mode: str,
    sigma_scale: float,
    blend_memory_mb: int,
    prefetch: bool = True,
    pin_memory: bool = True,
    check_finite: bool = True,
    hdf5_cache_mb: int = 32,
    scratch_dir: Path | None = None,
) -> None:
    if output_path.resolve() == source_path.resolve():
        raise ValueError("La sortie doit être distincte du fichier source.")

    confidence_path = output_path.with_name(
        f"{output_path.stem}_confidence{output_path.suffix}"
    )
    if prediction_is_complete(
        output_path, save_confidence=save_confidence, overwrite=overwrite
    ):
        print(f"Ignoré (prédiction déjà terminée) : {output_path}")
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

    prediction_dtype = output_dtype_for_classes(loaded_model.class_values)
    class_values_np = np.asarray(loaded_model.class_values, dtype=prediction_dtype)
    prediction_memmap: np.memmap[Any, Any] | None = None
    confidence_memmap: np.memmap[Any, Any] | None = None
    start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        with h5py.File(source_path, "r", rdcc_nbytes=hdf5_cache_mb * 1024**2) as source_h5:
            image_dataset = find_image_dataset(
                source_h5, file_path=source_path, requested_key=dataset_key
            )
            if image_dataset.ndim != 3:
                raise ValueError(
                    f"Volume attendu en (D,H,W), reçu {tuple(image_dataset.shape)}"
                )
            volume_shape = tuple(int(value) for value in image_dataset.shape)
            if any(value <= 0 for value in volume_shape):
                raise ValueError(f"Volume vide ou invalide : {volume_shape}")
            total_tiles = count_tiles(volume_shape, loaded_model.patch_size, overlap)
            print(
                f"\n{source_path}\n"
                f"  forme         : {volume_shape}\n"
                f"  patches       : {total_tiles}\n"
                f"  HDF5 chunks   : {image_dataset.chunks}\n"
                f"  sortie        : {output_path}"
            )
            if save_confidence:
                print(f"  confiance     : {confidence_path}")

            common_metadata: dict[str, Any] = {
                "source_file": str(source_path.resolve()),
                "source_dataset": image_dataset.name,
                "checkpoint": str(checkpoint_path.resolve()),
                "model": "MONAI UNet 3D",
                "patch_size": list(loaded_model.patch_size),
                "overlap": float(overlap),
                "blend_mode": blend_mode,
                "sigma_scale": sigma_scale,
                "class_values": list(loaded_model.class_values),
                "torch_compile": bool(loaded_model.compiled),
            }
            prediction_memmap = create_tiff_memmap(
                temporary_path, volume_shape, prediction_dtype,
                {**common_metadata, "content": "prediction"},
            )
            if save_confidence:
                confidence_memmap = create_tiff_memmap(
                    temporary_confidence_path, volume_shape, np.dtype(np.float16),
                    {**common_metadata, "content": "confidence"},
                )

            kernel = make_blend_kernel(
                loaded_model.patch_size, blend_mode, sigma_scale
            )
            depth_capacity = min(volume_shape[0], loaded_model.patch_size[0])
            accumulator_channels = (
                1 if loaded_model.num_classes == 2 else loaded_model.num_classes
            )
            tmp_root = scratch_dir if scratch_dir is not None else output_path.parent
            tmp_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=f".{output_path.stem}.blend-", dir=tmp_root
            ) as scratch:
                scores_sum, weights_sum, on_disk = allocate_blend_buffers(
                    volume_shape, accumulator_channels, depth_capacity,
                    blend_memory_mb, Path(scratch), save_confidence,
                )
                if on_disk:
                    print(f"  scratch        : {scratch}")
                processed_tiles = 0
                current_depth_start: int | None = None
                next_progress = max(1, total_tiles // 20)
                for depth_start, tiles, images_cpu in iter_loaded_batches(
                    image_dataset=image_dataset,
                    volume_shape=volume_shape,
                    patch_size=loaded_model.patch_size,
                    overlap=overlap,
                    batch_size=patch_batch_size,
                    prefetch=prefetch,
                    pin_memory=pin_memory and device.type == "cuda",
                    check_finite=check_finite,
                ):
                    if current_depth_start is not None and depth_start != current_depth_start:
                        finalize_depth_interval(
                            scores_sum, weights_sum, current_depth_start, depth_start,
                            class_values_np, prediction_memmap, confidence_memmap,
                        )
                    current_depth_start = depth_start
                    logits_batch = run_model_batch(
                        model=loaded_model.model,
                        images_cpu=images_cpu,
                        actual_batch_size=len(tiles),
                        device=device,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                        num_classes=loaded_model.num_classes,
                    )
                    for index, tile in enumerate(tiles):
                        add_weighted_logits(
                            scores_sum, weights_sum, tile, logits_batch[index], kernel,
                        )
                    processed_tiles += len(tiles)
                    if processed_tiles >= next_progress or processed_tiles == total_tiles:
                        print(
                            f"  progression   : {processed_tiles}/{total_tiles} "
                            f"({100.0 * processed_tiles / total_tiles:.1f}%)",
                            flush=True,
                        )
                        next_progress = processed_tiles + max(1, total_tiles // 20)

                if current_depth_start is not None:
                    finalize_depth_interval(
                        scores_sum, weights_sum, current_depth_start, volume_shape[0],
                        class_values_np, prediction_memmap, confidence_memmap,
                    )
                if isinstance(scores_sum, np.memmap):
                    scores_sum.flush()
                if isinstance(weights_sum, np.memmap):
                    weights_sum.flush()
                del scores_sum, weights_sum

            prediction_memmap.flush()
            if confidence_memmap is not None:
                confidence_memmap.flush()

        del prediction_memmap
        prediction_memmap = None
        if confidence_memmap is not None:
            del confidence_memmap
            confidence_memmap = None

        if save_confidence:
            os.replace(temporary_confidence_path, confidence_path)
        elif overwrite and confidence_path.exists():
            confidence_path.unlink()
        os.replace(temporary_path, output_path)
        elapsed = time.perf_counter() - start_time
        print(f"  terminé       : {elapsed:.2f} s ({total_tiles / max(elapsed, 1e-9):.2f} patches/s)")
        if device.type == "cuda":
            allocated_gb = torch.cuda.max_memory_allocated(device) / 1024**3
            reserved_gb = torch.cuda.max_memory_reserved(device) / 1024**3
            print(f"  pic GPU       : {allocated_gb:.2f} Gio alloués, {reserved_gb:.2f} Gio réservés")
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
        default=0.5,
        help="Fraction de recouvrement réel des fenêtres sur chaque axe (défaut : 0.5).",
    )
    parser.add_argument(
        "--blend-mode",
        choices=("gaussian", "constant"),
        default="gaussian",
        help="Fusion des logits : gaussienne (conseillé) ou moyenne uniforme.",
    )
    parser.add_argument(
        "--sigma-scale",
        type=float,
        default=0.125,
        help="Écart-type gaussien relatif à la taille du patch (défaut : 0.125).",
    )
    parser.add_argument(
        "--blend-memory-mb",
        type=int,
        default=1024,
        help="RAM maximum du tampon de fusion en Mio (défaut : 1024).",
    )
    parser.add_argument(
        "--patch-batch-size",
        type=int,
        default=64,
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
        default="default",
        help="Mode torch.compile (default limite généralement la mémoire CUDA Graphs).",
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
        "--cudnn-benchmark", action="store_true",
        help="Cherche les meilleurs kernels cuDNN (peut augmenter le warm-up/VRAM).",
    )
    parser.add_argument(
        "--prefetch", action=argparse.BooleanOptionalAction, default=True,
        help="Prélecture HDF5 d'un batch en parallèle du calcul GPU (défaut : oui).",
    )
    parser.add_argument(
        "--pin-memory", action=argparse.BooleanOptionalAction, default=True,
        help="Lecture HDF5 dans une mémoire épinglée CUDA (défaut : oui).",
    )
    parser.add_argument(
        "--check-finite", action=argparse.BooleanOptionalAction, default=True,
        help="Vérification des NaN et Inf des patches (désactivable si données saines).",
    )
    parser.add_argument(
        "--hdf5-cache-mb", type=int, default=32,
        help="Cache de chunks HDF5 en Mio (défaut : 32).",
    )
    parser.add_argument(
        "--scratch-dir", type=Path, default=None,
        help="Dossier des tampons temporaires, si memmap nécessaire.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force le recalcul des prédictions existantes (sinon reprise automatique).",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.overlap < 1.0:
        raise ValueError("--overlap doit être compris entre 0 inclus et 1 exclu.")
    if args.sigma_scale <= 0:
        raise ValueError("--sigma-scale doit être strictement positif.")
    if args.blend_memory_mb < 0:
        raise ValueError("--blend-memory-mb doit être positif ou nul.")
    if args.patch_batch_size <= 0:
        raise ValueError("--patch-batch-size doit être strictement positif.")
    if args.hdf5_cache_mb < 0:
        raise ValueError("--hdf5-cache-mb ne doit pas être négatif.")
    if args.in_channels is not None and args.in_channels <= 0:
        raise ValueError("--in-channels doit être strictement positif.")
    if args.num_classes is not None and args.num_classes <= 1:
        raise ValueError("--num-classes doit être supérieur à 1.")


def main() -> None:
    args = parse_args()
    validate_args(args)

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = args.cudnn_benchmark
        torch.set_float32_matmul_precision("high")
    amp_enabled = bool(args.amp and device.type == "cuda")
    amp_dtype = (
        torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
    )

    input_files, input_root = collect_input_files(args.input)

    # Recherche des sorties déjà calculées AVANT de charger le checkpoint ou
    # de déclencher torch.compile. Un job totalement fini se termine vite.
    model_name = args.checkpoint.parent.name
    output_dir = args.output_dir
    if model_name and output_dir.name != model_name:
        output_dir = output_dir / model_name
    pending_files: list[tuple[Path, Path]] = []
    skipped = 0
    for source_path in input_files:
        output_path = (output_dir / source_path.relative_to(input_root)).with_suffix(".tif")
        if prediction_is_complete(
            output_path, save_confidence=args.save_confidence,
            overwrite=args.overwrite,
        ):
            print(f"Ignoré (prédiction déjà terminée) : {output_path}")
            skipped += 1
        else:
            pending_files.append((source_path, output_path))

    print(f"Fichiers trouvés    : {len(input_files)}")
    print(f"Déjà terminés       : {skipped}")
    print(f"À calculer          : {len(pending_files)}")
    print(f"Dossier de sortie   : {output_dir}")
    if not pending_files:
        print("Toutes les prédictions existent déjà : aucun calcul GPU nécessaire.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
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

    for source_path, output_path in pending_files:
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
                blend_mode=args.blend_mode,
                sigma_scale=args.sigma_scale,
                blend_memory_mb=args.blend_memory_mb,
                prefetch=args.prefetch,
                pin_memory=args.pin_memory,
                check_finite=args.check_finite,
                hdf5_cache_mb=args.hdf5_cache_mb,
                scratch_dir=args.scratch_dir,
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

