#!/usr/bin/env python3
"""Transforme les masques d'un dataset en segmentation binaire.

0 -> 0 (fond)
4 -> 1 (classe conservee)
Tout autre label -> 0

Les images brutes et les autres fichiers sont copies sans modification.

Utilisation :
    python keep_label_4.py            # data -> data_label_4
    python keep_label_4.py data
    python keep_label_4.py /chemin/vers/dataset

Formats de masques : HDF5, TIFF, NPY, NPZ.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import h5py
import numpy as np
import tifffile
from tqdm import tqdm

FORMATS = {".h5", ".hdf5", ".tif", ".tiff", ".npy", ".npz"}
MOT_LABEL = re.compile(
    r"(^|[_\-.])(labels?|masks?|seg|segmentation|annotations?|ground_?truth|gt)([_\-.]|$)",
    re.IGNORECASE,
)
TAILLE_BLOC = 32 * 1024 * 1024  # ~32 Mio de donnees brutes par bloc HDF5


def contient_label(chemin: Path) -> bool:
    return any(MOT_LABEL.search(partie) for partie in chemin.parts)


def est_image_brute(rel: Path) -> bool:
    return "images" in (p.lower() for p in rel.parts[:-1])


def selectionne(rel: Path, jeu_h5: str | None, tout: bool) -> bool:
    if tout:
        return True
    if est_image_brute(rel):
        return False
    return contient_label(rel) or (
        jeu_h5 is not None and contient_label(Path(jeu_h5))
    )


def tranches_h5(ds: h5py.Dataset):
    """Lit un volume HDF5 par blocs plutot que tout charger en RAM."""
    if ds.ndim == 0:
        yield ()
        return
    if not all(ds.shape):
        return
    octets_plan = int(np.prod(ds.shape[1:], dtype=np.int64)) * ds.dtype.itemsize
    taille = max(1, TAILLE_BLOC // max(1, octets_plan))
    if ds.chunks:
        chunk = ds.chunks[0]
        taille = max(chunk, (taille // chunk) * chunk)
    taille = min(taille, ds.shape[0])
    for debut in range(0, ds.shape[0], taille):
        yield (slice(debut, min(debut + taille, ds.shape[0])),) + (
            slice(None),
        ) * (ds.ndim - 1)


def binariser(tableau: np.ndarray) -> np.ndarray:
    """Conserve uniquement les voxels de label 4 en les passant a 1."""
    a = np.asarray(tableau)
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"Masque non entier : dtype={a.dtype}")
    return np.equal(a, 4).astype(a.dtype)  # 4 -> 1, tout le reste -> 0


def traiter_fichier(src: Path, dest: Path, rel: Path, tout: bool) -> bool:
    """Retourne True si au moins un masque du fichier a ete transforme."""
    ext = src.suffix.lower()
    if ext not in FORMATS or (est_image_brute(rel) and not tout):
        shutil.copy2(src, dest)
        return False

    if ext in {".h5", ".hdf5"}:
        # La copie conserve les attributs, les chunks et la compression HDF5.
        shutil.copy2(src, dest)
        modifie = False
        with h5py.File(dest, "r+") as f:
            def visite(nom: str, ds) -> None:
                nonlocal modifie
                if not isinstance(ds, h5py.Dataset) or not selectionne(rel, nom, tout):
                    return
                if not np.issubdtype(ds.dtype, np.integer):
                    raise TypeError(f"Masque HDF5 non entier : {rel}::{nom} ({ds.dtype})")
                modifie = True
                for sl in tranches_h5(ds):
                    ds[sl] = binariser(ds[sl])
            f.visititems(visite)
        return modifie

    if not selectionne(rel, None, tout):
        shutil.copy2(src, dest)
        return False

    if ext in {".tif", ".tiff"}:
        tifffile.imwrite(dest, binariser(tifffile.imread(src)))
    elif ext == ".npy":
        np.save(dest, binariser(np.load(src, mmap_mode="r", allow_pickle=False)))
    elif ext == ".npz":
        with np.load(src, allow_pickle=False) as archive:
            tableaux = {nom: binariser(archive[nom]) for nom in archive.files}
        np.savez_compressed(dest, **tableaux)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ne garder que le label 4 (converti en 1) ; tous les autres deviennent 0."
    )
    parser.add_argument("input_dir", nargs="?", default="data", help="Dossier source (defaut : data)")
    parser.add_argument(
        "--all", action="store_true",
        help="Traiter meme les images brutes : A EVITER si le dataset contient des images !",
    )
    args = parser.parse_args()

    source = Path(args.input_dir).expanduser().resolve()
    if not source.is_dir():
        parser.error(f"Dossier introuvable : {source}")
    sortie = source.with_name(source.name + "_label_4")
    if sortie.exists():
        parser.error(f"Le dossier de sortie existe deja : {sortie}")

    fichiers = sorted(p for p in source.rglob("*") if p.is_file())
    sortie.mkdir(parents=True)
    (sortie / "label_mapping.json").write_text(
        json.dumps({
            "source": str(source),
            "rule": "original == 4 -> 1 ; all other values -> 0",
            "original_to_final": {"0": 0, "4": 1, "other": 0},
            "num_classes": 2,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    nb_masques = 0
    for fichier in tqdm(fichiers, desc="Creation du dataset binaire", unit="fichier"):
        rel = fichier.relative_to(source)
        dest = sortie / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        nb_masques += traiter_fichier(fichier, dest, rel, args.all)

    print(f"Dataset cree : {sortie}")
    print(f"Fichiers de masques transformes : {nb_masques}")
    print("Classes finales : [0, 1] (ancien label 4 -> 1, tous les autres -> 0)")
    if nb_masques == 0:
        print("ATTENTION : Aucun masque detecte. Verifiez les noms 'labels', 'mask', etc.")


if __name__ == "__main__":
    main()
