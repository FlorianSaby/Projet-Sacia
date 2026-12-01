#!/usr/bin/env python3

from __future__ import annotations

import inspect
import json
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
import time
import numpy as np
import torch
from monai.networks.nets import UNet
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
import os
from dataloader import (
    analyze_label_distribution,
    create_dataloaders,
    detect_label_classes,
)


# ============================================================
# CONFIGURATION À MODIFIER
# ============================================================

# Répertoires contenant les fichiers HDF5.
TRAIN_IMAGES_DIR = "./dataset/data_label_4/train/images"
TRAIN_LABELS_DIR = "./dataset/data_label_4/train/labels"
VAL_IMAGES_DIR = "./dataset/data_label_4/val/images"
VAL_LABELS_DIR = "./dataset/data_label_4/val/labels"

# Modèle.
IN_CHANNELS = 1
# Détecté automatiquement à partir des masques d'entraînement.
NUM_CLASSES: int | None = None

# Entraînement.
EPOCHS = 1000
BATCH_SIZE = 4            # Réduit pour conserver une VRAM comparable avec des patches plus grands.
NUM_WORKERS = 10          # 4 auparavant : le job SLURM réserve 64 CPU.
PREFETCH_FACTOR = 2       # Limite la RAM avec des patches plus volumineux.
PERSISTENT_WORKERS = True  # Évite de reforker les workers à chaque époque.
DROP_LAST_TRAIN = True    # Formes constantes -> pas de recompilation Inductor.
PATCH_SIZE = (64, 512, 512)  # (D, H, W) : conserve les grands patches.
# Zoom virtuel du volume AVANT le crop : uniquement H/W, profondeur D inchangée.
TRAIN_ZOOM_PROB = 0.5
TRAIN_ZOOM_RANGE = (0.95, 1.05)  # +/- 5 %, pas de miroir, pas de zoom en Z.
TRAIN_PATCHES_PER_VOLUME = 8
VAL_GRID_SHAPE = (3, 4, 4)
LEARNING_RATE = 1e-4  # Learning rate maximal atteint par OneCycleLR
ONE_CYCLE_PCT_START = 0.30
ONE_CYCLE_DIV_FACTOR = 25.0
ONE_CYCLE_FINAL_DIV_FACTOR = 100.0
WEIGHT_DECAY = 1e-5
SEED = 42
USE_AMP = True

# Arrêt anticipé : interrompt l'entraînement lorsque la loss de validation
# ne s'améliore plus suffisamment pendant plusieurs époques consécutives.
EARLY_STOPPING_PATIENCE = 20
EARLY_STOPPING_MIN_DELTA = 1e-4

# Précision mixte.
# "bfloat16" : recommandé sur H100. Même plage dynamique que le float32,
#              donc aucun GradScaler n'est nécessaire (= aucune synchronisation
#              GPU->CPU dans la boucle d'entraînement).
# "float16"  : conservé pour compatibilité. Réactive le GradScaler, qui
#              synchronise implicitement à chaque optimizer.step().
AMP_DTYPE = "bfloat16"

# Recouvrement des copies hôte->GPU avec le calcul, via un stream CUDA dédié.
# Nécessite pin_memory=True côté DataLoader pour avoir un effet.
USE_CUDA_PREFETCHER = True

# Optimisations backend.
USE_CUDNN_BENCHMARK = True   # Formes fixes -> autotuning cuDNN rentable.
USE_TF32 = True
USE_CHANNELS_LAST = False    # channels_last_3d : à mesurer, gain variable
                             # selon l'InstanceNorm. Voir README ci-dessous.

# Détection des synchronisations GPU->CPU résiduelles.
# Mettre "warn" (ou "error") le temps d'un run de debug, puis repasser à None.
SYNC_DEBUG_MODE: str | None = None

# Compilation TorchInductor.
USE_TORCH_COMPILE = True
TORCH_COMPILE_MODE = "reduce-overhead"
COMPILE_LOSS = True  # La focal loss est memory-bound : Inductor la fusionne bien.

# Focal loss et équilibrage automatique des classes.
FOCAL_GAMMA = 2.0
CLASS_WEIGHT_METHOD = "inverse_sqrt"  # "inverse", "inverse_sqrt" ou "none"
MIN_CLASS_WEIGHT = 0.1
MAX_CLASS_WEIGHT = 10.0

# Sorties.
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./outputs")

# Mettre le chemin d'un checkpoint pour reprendre l'entraînement.
# Exemple : "./outputs/best_model.pt"
# Laisser à None pour commencer un nouvel entraînement.
RESUME_CHECKPOINT: str | None = None


CONFIG: dict[str, Any] = {
    "train_images_dir": TRAIN_IMAGES_DIR,
    "train_labels_dir": TRAIN_LABELS_DIR,
    "val_images_dir": VAL_IMAGES_DIR,
    "val_labels_dir": VAL_LABELS_DIR,
    "in_channels": IN_CHANNELS,
    "num_classes": NUM_CLASSES,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "num_workers": NUM_WORKERS,
    "prefetch_factor": PREFETCH_FACTOR,
    "persistent_workers": PERSISTENT_WORKERS,
    "drop_last_train": DROP_LAST_TRAIN,
    "patch_size": PATCH_SIZE,
    "train_zoom_prob": TRAIN_ZOOM_PROB,
    "train_zoom_range": TRAIN_ZOOM_RANGE,
    "train_patches_per_volume": TRAIN_PATCHES_PER_VOLUME,
    "val_grid_shape": VAL_GRID_SHAPE,
    "learning_rate": LEARNING_RATE,
    "scheduler": "OneCycleLR",
    "one_cycle_pct_start": ONE_CYCLE_PCT_START,
    "one_cycle_div_factor": ONE_CYCLE_DIV_FACTOR,
    "one_cycle_final_div_factor": ONE_CYCLE_FINAL_DIV_FACTOR,
    "weight_decay": WEIGHT_DECAY,
    "seed": SEED,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
    "use_amp": USE_AMP,
    "amp_dtype": AMP_DTYPE,
    "use_cuda_prefetcher": USE_CUDA_PREFETCHER,
    "use_cudnn_benchmark": USE_CUDNN_BENCHMARK,
    "use_tf32": USE_TF32,
    "use_channels_last": USE_CHANNELS_LAST,
    "use_torch_compile": USE_TORCH_COMPILE,
    "torch_compile_mode": TORCH_COMPILE_MODE,
    "compile_loss": COMPILE_LOSS,
    "focal_gamma": FOCAL_GAMMA,
    "class_weight_method": CLASS_WEIGHT_METHOD,
    "min_class_weight": MIN_CLASS_WEIGHT,
    "max_class_weight": MAX_CLASS_WEIGHT,
    "output_dir": OUTPUT_DIR,
    "resume_checkpoint": RESUME_CHECKPOINT,
}




class MulticlassFocalLoss(nn.Module):
    """Focal loss multi-classe pour une segmentation 3D."""

    def __init__(
        self,
        alpha: Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()

        if gamma < 0:
            raise ValueError("gamma doit être positif ou nul.")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(f"Réduction non supportée : {reduction}")

        self.gamma = float(gamma)
        self.reduction = reduction

        if alpha is None:
            self.register_buffer("alpha", None)
        else:
            if alpha.ndim != 1:
                raise ValueError("alpha doit être un vecteur de poids par classe.")
            self.register_buffer("alpha", alpha.detach().float().clone())

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        # CE non pondérée : exp(-CE) correspond alors à la probabilité p_t.
        cross_entropy = F.cross_entropy(logits, targets, reduction="none")
        probability_true_class = torch.exp(-cross_entropy)
        loss = (1.0 - probability_true_class).pow(self.gamma) * cross_entropy

        if self.alpha is not None:
            if logits.shape[1] != self.alpha.numel():
                raise ValueError(
                    f"Le modèle produit {logits.shape[1]} classes mais alpha "
                    f"contient {self.alpha.numel()} poids."
                )
            loss = loss * self.alpha[targets]

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def compute_class_weights(
    class_counts: Tensor,
    method: str = "inverse_sqrt",
    min_weight: float = 0.1,
    max_weight: float = 10.0,
) -> Tensor:
    """Calcule des poids alpha à partir du nombre de voxels par classe."""
    counts = class_counts.to(dtype=torch.float64)

    if counts.ndim != 1 or counts.numel() == 0:
        raise ValueError("class_counts doit être un vecteur non vide.")
    if torch.any(counts <= 0):
        raise ValueError(f"Tous les comptes doivent être > 0, reçu : {counts}")

    frequencies = counts / counts.sum()

    if method == "inverse":
        raw_weights = frequencies.reciprocal()
    elif method == "inverse_sqrt":
        # Plus stable que 1/f pour les segmentations avec énormément de fond.
        raw_weights = frequencies.rsqrt()
    elif method == "none":
        raw_weights = torch.ones_like(frequencies)
    else:
        raise ValueError(
            "CLASS_WEIGHT_METHOD doit être 'inverse', 'inverse_sqrt' ou 'none', "
            f"reçu : {method!r}."
        )

    # Une moyenne proche de 1 garde une échelle de loss raisonnable.
    weights = raw_weights / raw_weights.mean()
    weights = weights.clamp(min=min_weight, max=max_weight)
    return weights.to(dtype=torch.float32)

def set_seed(seed: int) -> None:
    """Initialise les générateurs pseudo-aléatoires."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(in_channels: int, num_classes: int) -> nn.Module:
    """
    Construit un UNet 3D MONAI.

    Pour des volumes complets très grands, il est préférable que
    `dataloader.py` retourne des patches 3D plutôt que le volume entier.
    """
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=num_classes,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
        norm="INSTANCE",
    )


def prepare_batch(
    batch: dict[str, Any],
    device: torch.device,
    channels_last: bool = False,
) -> tuple[Tensor, Tensor]:
    """
    Déplace les données sur le device et normalise la forme du masque.

    Aucune opération de cette fonction ne lit une valeur de tenseur :
    tout reste asynchrone par rapport au CPU.
    """
    if "image" not in batch or "label" not in batch:
        raise KeyError(
            "Chaque batch doit contenir les clés 'image' et 'label'."
        )

    images = batch["image"].to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last_3d)

    labels = batch["label"].to(
        device=device,
        non_blocking=True,
    )

    # Accepte :
    #   (B, 1, D, H, W) -> (B, D, H, W)
    #   (B, D, H, W)    -> inchangé
    if labels.ndim == 5:
        if labels.shape[1] != 1:
            raise ValueError(
                "Pour CrossEntropyLoss, un masque 5D doit avoir exactement "
                f"un canal. Forme reçue : {tuple(labels.shape)}"
            )
        labels = labels.squeeze(1)

    if labels.ndim != 4:
        raise ValueError(
            "Le masque doit avoir la forme (B, D, H, W) ou "
            f"(B, 1, D, H, W). Forme reçue : {tuple(labels.shape)}"
        )

    labels = labels.long()

    return images, labels


class CudaDataPrefetcher:
    """
    Recouvre les copies hôte->GPU avec le calcul, via un stream CUDA dédié.

    Sans prefetcher, la copie du batch n+1 est émise sur le stream par défaut,
    donc **derrière** tous les kernels du batch n : `non_blocking=True` rend la
    copie asynchrone vis-à-vis du CPU, mais pas vis-à-vis du calcul GPU.
    Ici la copie part sur un stream séparé pendant que le forward/backward du
    batch courant s'exécute, et les deux se recouvrent réellement.

    Conditions pour que le gain existe :
      - le DataLoader doit avoir `pin_memory=True` (sinon la copie depuis une
        mémoire paginable est synchrone, quoi qu'on fasse) ;
      - il faut du calcul à recouvrir : sur des patches 64x768x768 le transfert
        représente quelques millisecondes, donc le gain est modeste mais réel.

    Le prefetcher ne remplace pas les workers du DataLoader : il masque le
    transfert PCIe, pas la lecture HDF5 ni l'extraction des patches, qui
    relèvent de `num_workers` et `prefetch_factor`.
    """

    def __init__(
        self,
        loader: DataLoader,
        device: torch.device,
        channels_last: bool = False,
        enabled: bool = True,
    ) -> None:
        self.loader = loader
        self.device = device
        self.channels_last = channels_last
        self.enabled = enabled and device.type == "cuda"

        if self.enabled and not getattr(loader, "pin_memory", False):
            print(
                "Avertissement : le prefetcher CUDA est actif mais le "
                "DataLoader n'utilise pas pin_memory=True. Les copies "
                "hôte->GPU resteront synchrones."
            )

        # Un seul stream réutilisé pour toutes les époques : le créer à chaque
        # itération coûterait cher et fragmenterait le pool de streams.
        self.stream = torch.cuda.Stream(device=device) if self.enabled else None

    def __len__(self) -> int:
        return len(self.loader)

    def _preload(
        self,
        iterator: Iterator[dict[str, Any]],
    ) -> tuple[Tensor, Tensor] | None:
        """Émet la copie du prochain batch sur le stream secondaire."""
        try:
            batch = next(iterator)
        except StopIteration:
            return None

        with torch.cuda.stream(self.stream):
            return prepare_batch(batch, self.device, channels_last=self.channels_last)

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        if not self.enabled:
            for batch in self.loader:
                yield prepare_batch(
                    batch,
                    self.device,
                    channels_last=self.channels_last,
                )
            return

        compute_stream = torch.cuda.current_stream(self.device)
        iterator = iter(self.loader)
        current = self._preload(iterator)

        while current is not None:
            # Le stream de calcul attend la fin de la copie du batch courant.
            compute_stream.wait_stream(self.stream)

            images, labels = current

            # Ces tenseurs ont été alloués sur le stream de copie mais sont
            # consommés sur le stream de calcul. record_stream empêche
            # l'allocateur cache de recycler leur mémoire tant que le calcul
            # n'est pas terminé. Sans cela : corruption silencieuse des données.
            images.record_stream(compute_stream)
            labels.record_stream(compute_stream)

            # La copie du batch suivant est émise MAINTENANT, avant de rendre
            # la main : elle se recouvre avec le forward/backward du batch
            # courant. C'est tout l'intérêt du prefetcher.
            following = self._preload(iterator)

            yield images, labels

            current = following


def check_output_shapes(
    logits: Tensor,
    labels: Tensor,
    num_classes: int,
) -> None:
    """Produit une erreur claire en cas d'incompatibilité modèle/masque."""
    if logits.ndim != 5:
        raise ValueError(
            "La sortie du modèle doit être de forme "
            f"(B, C, D, H, W), reçu : {tuple(logits.shape)}"
        )

    if logits.shape[1] != num_classes:
        raise ValueError(
            f"Le modèle produit {logits.shape[1]} classes, "
            f"mais num_classes={num_classes}."
        )

    if logits.shape[0] != labels.shape[0] or logits.shape[2:] != labels.shape[1:]:
        raise ValueError(
            "Les dimensions spatiales des prédictions et des labels "
            f"ne correspondent pas : logits={tuple(logits.shape)}, "
            f"labels={tuple(labels.shape)}."
        )


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: OneCycleLR,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    num_classes: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    model.train()

    # Accumulateur sur le GPU : aucun transfert GPU->CPU dans la boucle.
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_samples = 0

    for batch_index, (images, labels) in enumerate(loader, start=1):
        batch_size = images.shape[0]  # .shape est une métadonnée : pas de synchro.

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            logits = model(images)

            if batch_index == 1:
                check_output_shapes(logits, labels, num_classes)

            loss = criterion(logits, labels)

        if scaler is None:
            # Chemin bfloat16 / float32 : aucune synchronisation implicite.
            loss.backward()
            optimizer.step()
        else:
            # Chemin float16. Attention : scaler.step() lit found_inf côté CPU
            # et synchronise donc à chaque itération. On évite au moins les deux
            # get_scale() supplémentaires de la version initiale.
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # Un pas de scheduler par itération, systématiquement : OneCycleLR
        # parcourt ainsi exactement epochs * steps_per_epoch pas.
        scheduler.step()

        # loss.detach() * batch_size matérialise immédiatement un nouveau
        # tenseur : sûr même avec les CUDA graphs de "reduce-overhead",
        # dont les sorties vivent dans un buffer statique réutilisé.
        total_loss += loss.detach().float() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Le DataLoader d'entraînement est vide.")

    # Une seule synchronisation GPU->CPU, en fin d'époque.
    return (total_loss / total_samples).item()


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    model.eval()

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_samples = 0

    for batch_index, (images, labels) in enumerate(loader, start=1):
        batch_size = images.shape[0]

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            logits = model(images)

            if batch_index == 1:
                check_output_shapes(logits, labels, num_classes)

            loss = criterion(logits, labels)

        total_loss += loss.detach().float() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Le DataLoader de validation est vide.")

    return (total_loss / total_samples).item()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: OneCycleLR,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    best_val_loss: float,
    config: dict[str, Any],
) -> None:
    checkpoint = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": None if scaler is None else scaler.state_dict(),
        "configuration": config,
    }

    torch.save(checkpoint, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: OneCycleLR,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
) -> tuple[int, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {path}")

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    # Un checkpoint float16 rechargé en bfloat16 (scaler=None) reste valide :
    # l'état du scaler est simplement ignoré.
    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler is not None and scaler_state:
        scaler.load_state_dict(scaler_state)

    start_epoch = int(checkpoint["epoch"]) + 1
    best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))

    return start_epoch, best_val_loss


def configure_backend() -> None:
    """Active les optimisations backend indépendantes du modèle."""
    if not torch.cuda.is_available():
        return

    if USE_CUDNN_BENCHMARK:
        # Rentable uniquement si les formes d'entrée sont constantes,
        # d'où DROP_LAST_TRAIN=True.
        torch.backends.cudnn.benchmark = True

    if USE_TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if SYNC_DEBUG_MODE is not None:
        # "warn" affiche une stack trace pour toute synchronisation implicite
        # restante (.item(), .cpu(), print(tensor), if tensor > x, ...).
        torch.cuda.set_sync_debug_mode(SYNC_DEBUG_MODE)


def resolve_amp_dtype(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """
    Retourne (amp_enabled, dtype, besoin_d_un_GradScaler).

    Le bfloat16 couvre la même plage dynamique que le float32 : le
    GradScaler devient inutile, ce qui supprime la synchronisation
    GPU->CPU cachée dans scaler.step().
    """
    amp_enabled = device.type == "cuda" and USE_AMP

    if not amp_enabled:
        return False, torch.float32, False

    if AMP_DTYPE == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            print(
                "Avertissement : bfloat16 non supporté par ce GPU, "
                "repli sur float16 + GradScaler."
            )
            return True, torch.float16, True
        return True, torch.bfloat16, False

    if AMP_DTYPE == "float16":
        return True, torch.float16, True

    raise ValueError(
        f"AMP_DTYPE doit valoir 'bfloat16' ou 'float16', reçu : {AMP_DTYPE!r}."
    )


def build_dataloaders(pin_memory: bool) -> tuple[DataLoader, DataLoader]:
    """
    Appelle create_dataloaders en lui passant les options de performance
    qu'il accepte réellement.

    persistent_workers, prefetch_factor et drop_last doivent être fixés à la
    construction du DataLoader : ils ne peuvent pas être modifiés après coup.
    Si votre dataloader.py ne les expose pas encore, un avertissement indique
    précisément ce qu'il reste à ajouter.
    """
    arguments: dict[str, Any] = {
        "train_images_dir": TRAIN_IMAGES_DIR,
        "train_labels_dir": TRAIN_LABELS_DIR,
        "val_images_dir": VAL_IMAGES_DIR,
        "val_labels_dir": VAL_LABELS_DIR,
        "patch_size": PATCH_SIZE,
        "train_patches_per_volume": TRAIN_PATCHES_PER_VOLUME,
        "val_grid_shape": VAL_GRID_SHAPE,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": pin_memory,
    }

    optional_arguments: dict[str, Any] = {
        "persistent_workers": PERSISTENT_WORKERS and NUM_WORKERS > 0,
        "prefetch_factor": PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        "drop_last": DROP_LAST_TRAIN,
        "train_zoom_prob": TRAIN_ZOOM_PROB,
        "train_zoom_range": TRAIN_ZOOM_RANGE,
    }

    supported = set(inspect.signature(create_dataloaders).parameters)
    missing = []

    for name, value in optional_arguments.items():
        if value is None:
            continue
        if name in supported:
            arguments[name] = value
        else:
            missing.append(name)

    if missing:
        print(
            "Avertissement : create_dataloaders n'accepte pas "
            f"{missing}. Ajoutez ces paramètres dans dataloader.py et "
            "transmettez-les aux DataLoader pour bénéficier du gain "
            "(workers persistants, préchargement, formes constantes)."
        )

    return create_dataloaders(**arguments)


def main() -> None:
    set_seed(SEED)
    configure_backend()

    # Détection des classes et comptage automatique des voxels d'entraînement.
    train_classes, train_class_counts_list = analyze_label_distribution(
        TRAIN_LABELS_DIR
    )
    num_classes = len(train_classes)
    train_class_counts = torch.tensor(train_class_counts_list, dtype=torch.float64)
    train_class_frequencies = train_class_counts / train_class_counts.sum()
    class_weights = compute_class_weights(
        class_counts=train_class_counts,
        method=CLASS_WEIGHT_METHOD,
        min_weight=MIN_CLASS_WEIGHT,
        max_weight=MAX_CLASS_WEIGHT,
    )

    # La validation ne doit pas contenir une classe absente de l'entraînement.
    val_classes = detect_label_classes(VAL_LABELS_DIR, require_contiguous=False)
    unknown_val_classes = sorted(set(val_classes) - set(train_classes))
    if unknown_val_classes:
        raise ValueError(
            "Le jeu de validation contient des classes absentes du jeu "
            f"d'entraînement : {unknown_val_classes}. "
            f"Train={train_classes}, validation={val_classes}."
        )

    CONFIG["num_classes"] = num_classes
    CONFIG["class_values"] = train_classes
    CONFIG["class_counts"] = [int(value) for value in train_class_counts_list]
    CONFIG["class_frequencies"] = train_class_frequencies.tolist()
    CONFIG["class_weights"] = class_weights.tolist()

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "training_config.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(CONFIG, file, indent=2, ensure_ascii=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, needs_scaler = resolve_amp_dtype(device)

    print(f"Device             : {device}")
    print(f"Précision mixte    : {amp_enabled} ({amp_dtype})")
    print(f"GradScaler         : {needs_scaler}")
    print(f"Classes détectées  : {train_classes}")
    print(f"Nombre de classes  : {num_classes}")
    print("Distribution des classes (train) :")
    for class_id, count, frequency, weight in zip(
        train_classes,
        train_class_counts_list,
        train_class_frequencies.tolist(),
        class_weights.tolist(),
    ):
        print(
            f"  classe {class_id}: voxels={count:,} | "
            f"fréquence={100.0 * frequency:.6f}% | alpha={weight:.4f}"
        )

    train_loader, val_loader = build_dataloaders(pin_memory=device.type == "cuda")

    print(f"Taille des patches : {PATCH_SIZE}")
    print(f"Zoom avant crop : p={TRAIN_ZOOM_PROB}, plage={TRAIN_ZOOM_RANGE} (H/W)")
    print(f"Grille validation  : {VAL_GRID_SHAPE}")
    print(f"Patches train/époque : {len(train_loader.dataset)}")
    print(f"Patches validation   : {len(val_loader.dataset)}")
    print(f"Prefetcher CUDA      : {USE_CUDA_PREFETCHER and device.type == 'cuda'}")

    train_batches = CudaDataPrefetcher(
        loader=train_loader,
        device=device,
        channels_last=USE_CHANNELS_LAST,
        enabled=USE_CUDA_PREFETCHER,
    )
    val_batches = CudaDataPrefetcher(
        loader=val_loader,
        device=device,
        channels_last=USE_CHANNELS_LAST,
        enabled=USE_CUDA_PREFETCHER,
    )

    model = build_model(
        in_channels=IN_CHANNELS,
        num_classes=num_classes,
    ).to(device)

    if USE_CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last_3d)

    # Focal loss multi-classe :
    # logits : (B, nombre_classes, D, H, W)
    # labels : (B, D, H, W), avec des indices de classes entiers.
    criterion = MulticlassFocalLoss(
        alpha=class_weights,
        gamma=FOCAL_GAMMA,
        reduction="mean",
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        fused=True,
    )

    scheduler = OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=ONE_CYCLE_PCT_START,
        anneal_strategy="cos",
        cycle_momentum=True,
        div_factor=ONE_CYCLE_DIV_FACTOR,
        final_div_factor=ONE_CYCLE_FINAL_DIV_FACTOR,
        three_phase=False,
    )

    # En bfloat16, scaler vaut None : plus aucune synchronisation implicite
    # dans la boucle d'entraînement.
    scaler = torch.amp.GradScaler("cuda") if needs_scaler else None

    start_epoch = 1
    best_val_loss = float("inf")

    if RESUME_CHECKPOINT is not None:
        start_epoch, best_val_loss = load_checkpoint(
            path=Path(RESUME_CHECKPOINT),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
        )
        print(
            f"Reprise à l'époque {start_epoch}; "
            f"meilleure validation={best_val_loss:.6f}"
        )

    early_stopping_reference_loss = best_val_loss
    epochs_without_improvement = 0

    # Compile le modèle une seule fois avant l'entraînement.
    # nn.Module.compile() compile __call__ en place : le modèle garde donc
    # sa structure, ce qui simplifie les checkpoints et l'optimizer.
    if USE_TORCH_COMPILE:
        print(f"Torch compile       : {TORCH_COMPILE_MODE}")
        model.compile(mode=TORCH_COMPILE_MODE)

        if COMPILE_LOSS:
            # Mode par défaut ici : "reduce-overhead" (CUDA graphs) n'apporte
            # rien sur une loss purement élémentaire et complique le débogage.
            criterion.compile()

    history: list[dict[str, float | int]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_start_time = time.perf_counter()

    epoch_durations: list[float] = []

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start_time = time.perf_counter()

        train_loss = train_one_epoch(
            model=model,
            loader=train_batches,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            num_classes=num_classes,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        val_loss = validate(
            model=model,
            loader=val_batches,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )

        learning_rate = optimizer.param_groups[0]["lr"]

        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_duration = time.perf_counter() - epoch_start_time
        epoch_durations.append(epoch_duration)

        print(
            f"Epoch {epoch:03d}/{EPOCHS:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"lr={learning_rate:.3e} | "
            f"temps={epoch_duration:.1f}s"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": learning_rate,
                "epoch_seconds": epoch_duration,
            }
        )

        with (output_dir / "history.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history, file, indent=2)

        # Sauvegarde uniquement si la validation s'améliore.
        if val_loss < best_val_loss:
            previous_best = best_val_loss
            best_val_loss = val_loss

            save_checkpoint(
                path=output_dir / "best_model.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                config=CONFIG,
            )

            if previous_best == float("inf"):
                print(
                    f"  Premier meilleur modèle sauvegardé "
                    f"(val_loss={best_val_loss:.6f})."
                )
            else:
                print(
                    f"  Validation améliorée : "
                    f"{previous_best:.6f} -> {best_val_loss:.6f}. "
                    f"Modèle sauvegardé."
                )
        else:
            print(
                f"  Pas d'amélioration "
                f"(meilleure val_loss={best_val_loss:.6f}), "
                f"aucune sauvegarde."
            )

        # Une amélioration doit dépasser min_delta pour remettre la patience
        # à zéro. Les améliorations plus faibles restent sauvegardées si elles
        # constituent malgré tout une nouvelle meilleure val_loss.
        if (
            val_loss
            < early_stopping_reference_loss - EARLY_STOPPING_MIN_DELTA
        ):
            early_stopping_reference_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            print(
                f"  Early stopping : {epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE} époque(s) sans amélioration "
                f"d'au moins {EARLY_STOPPING_MIN_DELTA:g}."
            )

            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(
                    f"\nArrêt anticipé à l'époque {epoch} : "
                    f"aucune progression significative depuis "
                    f"{EARLY_STOPPING_PATIENCE} époques."
                )
                break

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_training_time = time.perf_counter() - training_start_time
    epochs_completed = len(epoch_durations)
    average_epoch_time = total_training_time / epochs_completed

    print("\nEntraînement terminé")
    print(f"Temps total : {total_training_time:.2f} secondes")
    print(
        f"Temps moyen par époque : "
        f"{average_epoch_time:.2f} secondes "
        f"({average_epoch_time / 60:.2f} minutes)"
    )

    # La première époque inclut la compilation Inductor et l'autotuning cuDNN :
    # c'est la moyenne des suivantes qui reflète le régime permanent.
    if len(epoch_durations) > 1:
        steady_state = epoch_durations[1:]
        steady_average = sum(steady_state) / len(steady_state)
        print(
            f"Temps moyen hors 1re époque : {steady_average:.2f} secondes "
            f"(première époque : {epoch_durations[0]:.2f} s)"
        )


if __name__ == "__main__":
    main()
