#!/usr/bin/env python3
"""Affiche les dimensions des images et labels stockés dans des fichiers HDF5."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import h5py


HDF5_SUFFIXES = {".h5", ".hdf5"}

IMAGE_TOKENS = {
    "image", "images", "img", "input", "inputs", "volume", "volumes", "scan", "stitch"
}
LABEL_TOKENS = {
    "label", "labels", "mask", "masks", "seg", "segment",
    "segmentation", "groundtruth", "ground-truth", "ground_truth", "gt", "brain"
}
ALL_ROLE_TOKENS = IMAGE_TOKENS | LABEL_TOKENS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Affiche les shapes, dtypes et tailles des images/labels HDF5."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("brut/input_hdf5"),
        help="Dossier contenant les images HDF5.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path("brut/label_hdf5"),
        help="Dossier contenant les labels HDF5.",
    )
    parser.add_argument(
        "--pairing",
        choices=("auto", "sorted"),
        default="auto",
        help="Méthode d'association images/labels.",
    )
    return parser.parse_args()


def collect_hdf5_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise NotADirectoryError(f"Dossier introuvable : {directory.resolve()}")

    return sorted(
        (
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in HDF5_SUFFIXES
        ),
        key=lambda path: path.relative_to(directory).as_posix().lower(),
    )


def normalize_sample_name(path: Path, root: Path) -> tuple[str, str]:
    """Construit une clé commune à une image et son label."""
    relative = path.relative_to(root)
    parent = relative.parent.as_posix().casefold()

    parts = [
        part
        for part in re.split(r"[\s._-]+", relative.stem.casefold())
        if part and part not in ALL_ROLE_TOKENS
    ]
    sample_name = "_".join(parts)

    return parent, sample_name


def pair_files(
    images: list[Path],
    labels: list[Path],
    images_dir: Path,
    labels_dir: Path,
    pairing: str,
) -> list[tuple[Path, Path]]:
    if pairing == "sorted":
        if len(images) != len(labels):
            raise RuntimeError(
                "Le mode sorted exige le même nombre d'images et de labels : "
                f"{len(images)} images, {len(labels)} labels."
            )
        return list(zip(images, labels, strict=True))

    label_index: dict[tuple[str, str], Path] = {}
    for label_path in labels:
        key = normalize_sample_name(label_path, labels_dir)
        if key in label_index:
            raise RuntimeError(
                f"Plusieurs labels correspondent à la clé {key!r} : "
                f"{label_index[key].name} et {label_path.name}"
            )
        label_index[key] = label_path

    pairs: list[tuple[Path, Path]] = []
    unmatched: list[Path] = []

    for image_path in images:
        key = normalize_sample_name(image_path, images_dir)
        label_path = label_index.get(key)
        if label_path is None:
            unmatched.append(image_path)
        else:
            pairs.append((image_path, label_path))

    if unmatched:
        names = "\n".join(f"  - {path.name}" for path in unmatched[:20])
        raise RuntimeError(
            "Certaines images n'ont pas de label correspondant :\n"
            f"{names}\n"
            "Essaie éventuellement --pairing sorted si les fichiers sont dans "
            "exactement le même ordre."
        )

    return pairs


def inspect_hdf5(path: Path) -> list[tuple[str, tuple[int, ...], str, int]]:
    """Retourne nom, shape, dtype et mémoire non compressée de chaque dataset."""
    datasets: list[tuple[str, tuple[int, ...], str, int]] = []

    with h5py.File(path, "r") as h5_file:

        def visitor(name: str, obj: h5py.Dataset | h5py.Group) -> None:
            if isinstance(obj, h5py.Dataset):
                datasets.append(
                    (
                        f"/{name}",
                        tuple(obj.shape),
                        str(obj.dtype),
                        int(obj.size * obj.dtype.itemsize),
                    )
                )

        h5_file.visititems(visitor)

    return datasets


def human_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ("o", "Ko", "Mo", "Go", "To"):
        if value < 1024 or unit == "To":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{size_bytes} o"


def format_datasets(
    datasets: list[tuple[str, tuple[int, ...], str, int]]
) -> str:
    if not datasets:
        return "aucun dataset"

    return " ; ".join(
        f"{name}: shape={shape}, dtype={dtype}, mémoire={human_size(nbytes)}"
        for name, shape, dtype, nbytes in datasets
    )


def main() -> None:
    args = parse_args()

    images_dir = args.images_dir.expanduser()
    labels_dir = args.labels_dir.expanduser()

    images = collect_hdf5_files(images_dir)
    labels = collect_hdf5_files(labels_dir)

    print(f"Images trouvées : {len(images)}")
    print(f"Labels trouvés  : {len(labels)}")

    pairs = pair_files(
        images,
        labels,
        images_dir,
        labels_dir,
        args.pairing,
    )

    print(f"Paires trouvées : {len(pairs)}\n")

    error_count = 0
    # Répertorie les shapes des datasets images (sans charger leurs données).
    image_shapes: dict[int, list[tuple[int, ...]]] = {}

    for index, (image_path, label_path) in enumerate(pairs, start=1):
        print("=" * 100)
        print(f"Paire {index}/{len(pairs)}")
        print(f"Image : {image_path.relative_to(images_dir)}")
        print(f"Label : {label_path.relative_to(labels_dir)}")

        try:
            image_datasets = inspect_hdf5(image_path)
            for _name, shape, _dtype, _nbytes in image_datasets:
                image_shapes.setdefault(len(shape), []).append(shape)
            print(f"  IMAGE -> {format_datasets(image_datasets)}")
            print(f"  Taille du fichier : {human_size(image_path.stat().st_size)}")
        except (OSError, RuntimeError, ValueError) as error:
            error_count += 1
            print(f"  ERREUR image : {error}")

        try:
            label_datasets = inspect_hdf5(label_path)
            print(f"  LABEL -> {format_datasets(label_datasets)}")
            print(f"  Taille du fichier : {human_size(label_path.stat().st_size)}")
        except (OSError, RuntimeError, ValueError) as error:
            error_count += 1
            print(f"  ERREUR label : {error}")

    print("\n" + "=" * 100)
    print(f"Inspection terminée : {len(pairs)} paire(s), {error_count} erreur(s).")

    print("\n" + "=" * 100)
    print("RANGE DES DIMENSIONS DES IMAGES (min / max par axe)")
    if not image_shapes:
        print("Aucun dataset image valide trouvé.")
    else:
        # Les volumes 3D et 4D sont affichés séparément pour ne pas mélanger les axes.
        for ndim, shapes in sorted(image_shapes.items()):
            minima = tuple(min(shape[axis] for shape in shapes) for axis in range(ndim))
            maxima = tuple(max(shape[axis] for shape in shapes) for axis in range(ndim))
            print(f"  {ndim}D : {len(shapes)} dataset(s) image")
            print(f"    Dimensions min par axe : {minima}")
            print(f"    Dimensions max par axe : {maxima}")
            for axis, (minimum, maximum) in enumerate(zip(minima, maxima)):
                print(f"    Axe {axis} : {minimum} -> {maximum}")



if __name__ == "__main__":
    main()
