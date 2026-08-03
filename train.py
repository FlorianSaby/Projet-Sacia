#!/usr/bin/env python3

from __future__ import annotations

import json
import random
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

from dataloader import (
    analyze_label_distribution,
    create_dataloaders,
    detect_label_classes,
)


# ============================================================
# CONFIGURATION À MODIFIER
# ============================================================

# Répertoires contenant les fichiers HDF5.
TRAIN_IMAGES_DIR = "./dataset/data/train/images"
TRAIN_LABELS_DIR = "./dataset/data/train/labels"
VAL_IMAGES_DIR = "./dataset/data/val/images"
VAL_LABELS_DIR = "./dataset/data/val/labels"

# Modèle.
IN_CHANNELS = 1
# Détecté automatiquement à partir des masques d'entraînement.
NUM_CLASSES: int | None = None

# Entraînement.
EPOCHS = 1000
BATCH_SIZE = 4
NUM_WORKERS = 4
PATCH_SIZE = (64, 256, 256)
TRAIN_PATCHES_PER_VOLUME = 8
VAL_GRID_SHAPE = (3, 4, 4)
LEARNING_RATE = 1e-4  # Learning rate maximal atteint par OneCycleLR
ONE_CYCLE_PCT_START = 0.30
ONE_CYCLE_DIV_FACTOR = 25.0
ONE_CYCLE_FINAL_DIV_FACTOR = 100.0
WEIGHT_DECAY = 1e-5
SEED = 42
USE_AMP = True

# Focal loss et équilibrage automatique des classes.
FOCAL_GAMMA = 2.0
CLASS_WEIGHT_METHOD = "inverse_sqrt"  # "inverse", "inverse_sqrt" ou "none"
MIN_CLASS_WEIGHT = 0.1
MAX_CLASS_WEIGHT = 10.0

# Sorties.
OUTPUT_DIR = "./outputs"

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
    "patch_size": PATCH_SIZE,
    "train_patches_per_volume": TRAIN_PATCHES_PER_VOLUME,
    "val_grid_shape": VAL_GRID_SHAPE,
    "learning_rate": LEARNING_RATE,
    "scheduler": "OneCycleLR",
    "one_cycle_pct_start": ONE_CYCLE_PCT_START,
    "one_cycle_div_factor": ONE_CYCLE_DIV_FACTOR,
    "one_cycle_final_div_factor": ONE_CYCLE_FINAL_DIV_FACTOR,
    "weight_decay": WEIGHT_DECAY,
    "seed": SEED,
    "use_amp": USE_AMP,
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
) -> tuple[Tensor, Tensor]:
    """Déplace les données sur le device et normalise la forme du masque."""
    if "image" not in batch or "label" not in batch:
        raise KeyError(
            "Chaque batch doit contenir les clés 'image' et 'label'."
        )

    images = batch["image"].to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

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
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: OneCycleLR,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    num_classes: int,
    amp_enabled: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch_index, batch in enumerate(loader, start=1):
        images, labels = prepare_batch(batch, device)
        batch_size = images.shape[0]

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(images)

            if batch_index == 1:
                check_output_shapes(logits, labels, num_classes)

            loss = criterion(logits, labels)

        scaler.scale(loss).backward()

        # OneCycleLR évolue après chaque mise à jour des poids.
        # Si GradScaler détecte un overflow et saute optimizer.step(),
        # on ne fait pas avancer le scheduler.
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale()

        if scale_after >= scale_before:
            scheduler.step()

        total_loss += loss.detach().item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Le DataLoader d'entraînement est vide.")

    return total_loss / total_samples


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    amp_enabled: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    for batch_index, batch in enumerate(loader, start=1):
        images, labels = prepare_batch(batch, device)
        batch_size = images.shape[0]

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(images)

            if batch_index == 1:
                check_output_shapes(logits, labels, num_classes)

            loss = criterion(logits, labels)

        total_loss += loss.detach().item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Le DataLoader de validation est vide.")

    return total_loss / total_samples


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: OneCycleLR,
    scaler: torch.amp.GradScaler,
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
        "scaler_state_dict": scaler.state_dict(),
        "configuration": config,
    }

    torch.save(checkpoint, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: OneCycleLR,
    scaler: torch.amp.GradScaler,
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

    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler_state:
        scaler.load_state_dict(scaler_state)

    start_epoch = int(checkpoint["epoch"]) + 1
    best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))

    return start_epoch, best_val_loss


def main() -> None:
    set_seed(SEED)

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
    amp_enabled = device.type == "cuda" and USE_AMP

    print(f"Device             : {device}")
    print(f"Précision mixte    : {amp_enabled}")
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

    train_loader, val_loader = create_dataloaders(
        train_images_dir=TRAIN_IMAGES_DIR,
        train_labels_dir=TRAIN_LABELS_DIR,
        val_images_dir=VAL_IMAGES_DIR,
        val_labels_dir=VAL_LABELS_DIR,
        patch_size=PATCH_SIZE,
        train_patches_per_volume=TRAIN_PATCHES_PER_VOLUME,
        val_grid_shape=VAL_GRID_SHAPE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    print(f"Taille des patches : {PATCH_SIZE}")
    print(f"Grille validation  : {VAL_GRID_SHAPE}")
    print(f"Patches train/époque : {len(train_loader.dataset)}")
    print(f"Patches validation   : {len(val_loader.dataset)}")

    model = build_model(
        in_channels=IN_CHANNELS,
        num_classes=num_classes,
    ).to(device)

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

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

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

    history: list[dict[str, float | int]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_start_time = time.perf_counter()

    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            num_classes=num_classes,
            amp_enabled=amp_enabled,
        )
        val_loss = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            amp_enabled=amp_enabled,
        )

        learning_rate = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d}/{EPOCHS:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"lr={learning_rate:.3e}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": learning_rate,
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
    if device.type == "cuda":
        torch.cuda.synchronize()

    total_training_time = time.perf_counter() - training_start_time
    epochs_completed = EPOCHS - start_epoch + 1
    average_epoch_time = total_training_time / epochs_completed

    print("\nEntraînement terminé")
    print(f"Temps total : {total_training_time:.2f} secondes")
    print(
        f"Temps moyen par époque : "
        f"{average_epoch_time:.2f} secondes "
        f"({average_epoch_time / 60:.2f} minutes)"
    )


if __name__ == "__main__":
    main()
