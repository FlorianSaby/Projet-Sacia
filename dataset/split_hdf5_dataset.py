#!/usr/bin/env python3
"""Split paired HDF5 images and labels into train/validation datasets.

The generated image and label always receive exactly the same relative filename:

    data/train/images/sample.h5
    data/train/labels/sample.h5
    data/val/images/sample.h5
    data/val/labels/sample.h5

Pairing modes
-------------
auto (default)
    Match exact names and common variants such as ``sample.Labels.h5``,
    ``sample_label.h5``, ``sample-image.h5`` / ``sample-mask.h5``, etc.

sorted
    Pair the first sorted image with the first sorted label, and so on.
    Use this only when filenames have no common sample identifier but both
    directories are known to have the same ordering.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import h5py

HDF5_SUFFIXES = {".h5", ".hdf5"}

# Tokens commonly added to image and label filenames. They are removed only
# when separated by punctuation (underscore, dash, dot, or space), or when they
# occur as a final suffix such as ``sampleLabels``.
IMAGE_TOKENS = {
    "image",
    "images",
    "img",
    "input",
    "inputs",
    "volume",
    "volumes",
}
LABEL_TOKENS = {
    "label",
    "labels",
    "mask",
    "masks",
    "seg",
    "segment",
    "segmentation",
    "groundtruth",
    "ground-truth",
    "ground_truth",
    "gt",
}
ALL_ROLE_TOKENS = IMAGE_TOKENS | LABEL_TOKENS


@dataclass(frozen=True)
class Pair:
    relative_output_path: Path
    image_path: Path
    label_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split paired HDF5 image and label files into train and validation sets."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("brut/input_hdf5"),
        help="Directory containing image HDF5 files.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path("brut/label_hdf5"),
        help="Directory containing label HDF5 files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Output directory (default: data).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.20,
        help="Fraction assigned to validation (default: 0.20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for shuffling (default: 42).",
    )
    parser.add_argument(
        "--mode",
        choices=("copy", "symlink", "move"),
        default="copy",
        help="How files are transferred to the output directory.",
    )
    parser.add_argument(
        "--pairing",
        choices=("auto", "sorted"),
        default="auto",
        help="How image/label files are paired (default: auto).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing non-empty output directory.",
    )
    return parser.parse_args()


def validate_arguments(args: argparse.Namespace) -> None:
    args.images_dir = args.images_dir.expanduser()
    args.labels_dir = args.labels_dir.expanduser()
    args.output_dir = args.output_dir.expanduser()

    if not args.images_dir.is_dir():
        raise NotADirectoryError(
            f"Image directory not found: {args.images_dir.resolve()}"
        )
    if not args.labels_dir.is_dir():
        raise NotADirectoryError(
            f"Label directory not found: {args.labels_dir.resolve()}"
        )
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be strictly between 0 and 1.")

    output_resolved = args.output_dir.resolve()
    for source_dir in (args.images_dir, args.labels_dir):
        source_resolved = source_dir.resolve()
        if output_resolved == source_resolved or source_resolved in output_resolved.parents:
            raise ValueError(
                f"The output directory ({args.output_dir}) cannot be inside "
                f"a source directory ({source_dir})."
            )

    if args.mode == "move":
        print(
            "Warning: --mode move removes source files. Prefer copy until the split is verified.",
            file=sys.stderr,
        )


def is_hdf5_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in HDF5_SUFFIXES


def collect_hdf5_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.rglob("*") if is_hdf5_file(path)),
        key=lambda path: path.relative_to(directory).as_posix().lower(),
    )


def strip_role_tokens(stem: str) -> str:
    """Normalize a filename stem to a probable sample identifier."""
    normalized = stem.casefold().strip()

    # Split punctuation-delimited names, e.g. patient_01_label -> patient, 01.
    parts = [part for part in re.split(r"[\s._-]+", normalized) if part]
    parts = [part for part in parts if part not in ALL_ROLE_TOKENS]
    normalized = "_".join(parts)

    # Also support concatenated final tokens, e.g. patient01Labels.
    token_pattern = "|".join(
        sorted((re.escape(token.replace("-", "").replace("_", "")) for token in ALL_ROLE_TOKENS), key=len, reverse=True)
    )
    compact = re.sub(r"[^a-z0-9]+", "", normalized)
    compact = re.sub(rf"(?:{token_pattern})$", "", compact)

    return compact


def pairing_key(path: Path, root: Path) -> tuple[str, str]:
    relative = path.relative_to(root)
    parent = relative.parent.as_posix().casefold()
    return parent, strip_role_tokens(relative.stem)


def build_unique_label_index(labels: list[Path], labels_dir: Path) -> dict[tuple[str, str], Path]:
    index: dict[tuple[str, str], Path] = {}
    duplicates: dict[tuple[str, str], list[Path]] = {}

    for label_path in labels:
        key = pairing_key(label_path, labels_dir)
        if not key[1]:
            raise ValueError(
                f"Could not derive a sample identifier from label: "
                f"{label_path.relative_to(labels_dir)}"
            )
        if key in index:
            duplicates.setdefault(key, [index[key]]).append(label_path)
        else:
            index[key] = label_path

    if duplicates:
        details = []
        for key, paths in list(duplicates.items())[:10]:
            names = ", ".join(str(path.relative_to(labels_dir)) for path in paths)
            details.append(f"- key {key!r}: {names}")
        raise ValueError(
            "Several labels normalize to the same sample identifier:\n"
            + "\n".join(details)
            + "\nRename ambiguous files or use --pairing sorted only if ordering is reliable."
        )

    return index


def collect_pairs_auto(images_dir: Path, labels_dir: Path) -> list[Pair]:
    images = collect_hdf5_files(images_dir)
    labels = collect_hdf5_files(labels_dir)

    if not images:
        raise RuntimeError(f"No HDF5 image found in {images_dir.resolve()}.")
    if not labels:
        raise RuntimeError(f"No HDF5 label found in {labels_dir.resolve()}.")

    label_index = build_unique_label_index(labels, labels_dir)
    used_labels: set[Path] = set()
    pairs: list[Pair] = []
    unmatched_images: list[tuple[Path, tuple[str, str]]] = []

    for image_path in images:
        relative_image = image_path.relative_to(images_dir)
        key = pairing_key(image_path, images_dir)
        label_path = label_index.get(key)
        if label_path is None:
            unmatched_images.append((relative_image, key))
            continue

        pairs.append(Pair(relative_image, image_path, label_path))
        used_labels.add(label_path.resolve())

    unused_labels = [
        label.relative_to(labels_dir)
        for label in labels
        if label.resolve() not in used_labels
    ]

    if unmatched_images or unused_labels:
        lines = [
            "Automatic pairing failed. No files have been written.",
            "The image and label names must share a sample identifier after removing",
            "tokens such as image/img/input and label/mask/segmentation.",
        ]
        if unmatched_images:
            lines.append("\nUnmatched images:")
            for relative, key in unmatched_images[:20]:
                lines.append(f"- {relative} -> normalized key {key!r}")
        if unused_labels:
            lines.append("\nUnused labels:")
            lines.extend(f"- {path}" for path in unused_labels[:20])
        lines.append(
            "\nIf correspondence is strictly based on sorted order, rerun with --pairing sorted."
        )
        raise FileNotFoundError("\n".join(lines))

    return pairs


def collect_pairs_sorted(images_dir: Path, labels_dir: Path) -> list[Pair]:
    images = collect_hdf5_files(images_dir)
    labels = collect_hdf5_files(labels_dir)

    if len(images) != len(labels):
        raise RuntimeError(
            "--pairing sorted requires exactly the same number of images and labels: "
            f"{len(images)} image(s), {len(labels)} label(s)."
        )
    if len(images) < 2:
        raise RuntimeError("At least two image/label pairs are required.")

    print(
        "Warning: pairing by sorted order. Verify split_manifest.json carefully.",
        file=sys.stderr,
    )
    return [
        Pair(image.relative_to(images_dir), image, label)
        for image, label in zip(images, labels, strict=True)
    ]


def collect_pairs(images_dir: Path, labels_dir: Path, pairing: str) -> list[Pair]:
    if pairing == "sorted":
        pairs = collect_pairs_sorted(images_dir, labels_dir)
    else:
        pairs = collect_pairs_auto(images_dir, labels_dir)

    if len(pairs) < 2:
        raise RuntimeError(
            f"Only {len(pairs)} pair(s) found. At least two are required "
            "to create train and validation sets."
        )
    return pairs


def split_pairs(pairs: list[Pair], val_ratio: float, seed: int) -> tuple[list[Pair], list[Pair]]:
    shuffled = pairs.copy()
    random.Random(seed).shuffle(shuffled)

    number_of_val_samples = round(len(shuffled) * val_ratio)
    number_of_val_samples = max(1, number_of_val_samples)
    number_of_val_samples = min(number_of_val_samples, len(shuffled) - 1)

    val_pairs = shuffled[:number_of_val_samples]
    train_pairs = shuffled[number_of_val_samples:]
    return train_pairs, val_pairs


def copy_file(source: Path, destination: Path) -> None:
    shutil.copy2(source, destination)


def move_file(source: Path, destination: Path) -> None:
    shutil.move(str(source), str(destination))


def symlink_file(source: Path, destination: Path) -> None:
    destination.symlink_to(source.resolve())


def create_output_directories(output_dir: Path) -> None:
    for split_name in ("train", "val"):
        for data_type in ("images", "labels"):
            (output_dir / split_name / data_type).mkdir(parents=True, exist_ok=True)


def write_split(
    pairs: list[Pair],
    split_name: str,
    staging_dir: Path,
    operation: Callable[[Path, Path], None],
) -> list[dict[str, str]]:
    manifest_entries: list[dict[str, str]] = []

    for pair in pairs:
        # The same relative path is deliberately used for image and label.
        destination_image = staging_dir / split_name / "images" / pair.relative_output_path
        destination_label = staging_dir / split_name / "labels" / pair.relative_output_path
        destination_image.parent.mkdir(parents=True, exist_ok=True)
        destination_label.parent.mkdir(parents=True, exist_ok=True)

        operation(pair.image_path, destination_image)
        operation(pair.label_path, destination_label)

        manifest_entries.append(
            {
                "output_name": pair.relative_output_path.as_posix(),
                "source_image": str(pair.image_path.resolve()),
                "source_label": str(pair.label_path.resolve()),
            }
        )

    return manifest_entries



def normalize_label_dataset_keys(labels_dir: Path) -> None:
    """Rename a top-level HDF5 dataset named 'image' to 'label' in label files."""
    for label_path in collect_hdf5_files(labels_dir):
        with h5py.File(label_path, "r+") as h5_file:
            available_keys = list(h5_file.keys())

            if "label" in h5_file or "volume" in h5_file:
                print(f"Label key OK : {label_path}")
                continue

            if "image" in h5_file:
                h5_file.move("image", "label")
                print(f"Renamed HDF5 key: {label_path}: image -> label")
                continue

            raise KeyError(
                f"No label dataset found in {label_path}. "
                f"Available keys: {available_keys}"
            )


def verify_output(output_dir: Path, expected_train: int, expected_val: int) -> None:
    counts: dict[str, tuple[int, int]] = {}

    for split_name, expected in (("train", expected_train), ("val", expected_val)):
        image_root = output_dir / split_name / "images"
        label_root = output_dir / split_name / "labels"

        image_names = {
            path.relative_to(image_root).as_posix()
            for path in collect_hdf5_files(image_root)
        }
        label_names = {
            path.relative_to(label_root).as_posix()
            for path in collect_hdf5_files(label_root)
        }
        counts[split_name] = (len(image_names), len(label_names))

        if image_names != label_names:
            only_images = sorted(image_names - label_names)
            only_labels = sorted(label_names - image_names)
            raise RuntimeError(
                f"Output verification failed for {split_name}.\n"
                f"Only in images: {only_images[:20]}\n"
                f"Only in labels: {only_labels[:20]}"
            )
        if len(image_names) != expected:
            raise RuntimeError(
                f"Output verification failed for {split_name}: expected {expected} "
                f"pair(s), found {len(image_names)}."
            )

    if counts["val"][0] < 1:
        raise RuntimeError("Output verification failed: validation set is empty.")


def commit_staging_directory(staging_dir: Path, output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() or output_dir.is_symlink():
        is_non_empty_directory = output_dir.is_dir() and any(output_dir.iterdir())
        if is_non_empty_directory and not overwrite:
            raise FileExistsError(
                f"Output directory already exists and is not empty: {output_dir.resolve()}\n"
                "Use --overwrite to replace it. The existing directory was not modified."
            )
        if output_dir.is_dir() and not output_dir.is_symlink():
            shutil.rmtree(output_dir)
        else:
            output_dir.unlink()

    staging_dir.rename(output_dir)


def main() -> None:
    args = parse_args()
    validate_arguments(args)

    operations: dict[str, Callable[[Path, Path], None]] = {
        "copy": copy_file,
        "move": move_file,
        "symlink": symlink_file,
    }

    pairs = collect_pairs(args.images_dir, args.labels_dir, args.pairing)
    train_pairs, val_pairs = split_pairs(pairs, args.val_ratio, args.seed)

    output_parent = args.output_dir.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_parent / f".{args.output_dir.name}.staging-{uuid.uuid4().hex}"

    # Fail before transferring files when an existing output would block commit.
    if args.output_dir.exists() and args.output_dir.is_dir():
        if any(args.output_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists and is not empty: {args.output_dir.resolve()}\n"
                "Rerun with --overwrite. No source or output file has been modified."
            )

    print(f"Total pairs : {len(pairs)}")
    print(f"Training    : {len(train_pairs)}")
    print(f"Validation  : {len(val_pairs)}")
    print(f"Pairing     : {args.pairing}")
    print(f"Mode        : {args.mode}")
    print(f"Output      : {args.output_dir.resolve()}")

    try:
        create_output_directories(staging_dir)
        operation = operations[args.mode]

        train_entries = write_split(train_pairs, "train", staging_dir, operation)
        val_entries = write_split(val_pairs, "val", staging_dir, operation)

        # Standardize label HDF5 files so the DataLoader can find /label.
        # With --mode symlink, this also modifies the source label files.
        normalize_label_dataset_keys(staging_dir / "train" / "labels")
        normalize_label_dataset_keys(staging_dir / "val" / "labels")

        manifest = {
            "images_dir": str(args.images_dir.resolve()),
            "labels_dir": str(args.labels_dir.resolve()),
            "output_dir": str(args.output_dir.resolve()),
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "pairing": args.pairing,
            "mode": args.mode,
            "number_of_pairs": len(pairs),
            "number_of_train_samples": len(train_pairs),
            "number_of_val_samples": len(val_pairs),
            "train": train_entries,
            "val": val_entries,
        }
        with (staging_dir / "split_manifest.json").open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2, ensure_ascii=False)

        verify_output(staging_dir, len(train_pairs), len(val_pairs))
        commit_staging_directory(staging_dir, args.output_dir, args.overwrite)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    print("\nSplit completed and verified.")
    print("Image and label filenames are identical in every split.")
    print(f"Manifest: {(args.output_dir / 'split_manifest.json').resolve()}")
    print("\nPaths for train.py:")
    print(f'TRAIN_IMAGES_DIR = "{args.output_dir / "train" / "images"}"')
    print(f'TRAIN_LABELS_DIR = "{args.output_dir / "train" / "labels"}"')
    print(f'VAL_IMAGES_DIR = "{args.output_dir / "val" / "images"}"')
    print(f'VAL_LABELS_DIR = "{args.output_dir / "val" / "labels"}"')


if __name__ == "__main__":
    main()
