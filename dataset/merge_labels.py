#!/usr/bin/env python3
"""Fusion et renumerotation GLOBALE des labels d'un dataset de segmentation.

Utilisation :
    python merge_labels_optimized.py data
    python merge_labels_optimized.py dataset/data

Le dossier de sortie est toujours <dossier>_label_merge.
Ne pas utiliser --all si le dataset contient des images brutes.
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

FUSIONS = {5: 1, 6: 2, 7: 3, 13: 8, 14: 9, 15: 10, 16: 11, 17: 12}
FORMATS = {".h5", ".hdf5", ".tif", ".tiff", ".npy", ".npz"}
MOT_LABEL = re.compile(
    r"(^|[_\-.])(labels?|masks?|seg|segmentation|annotations?|ground_?truth|gt)([_\-.]|$)",
    re.IGNORECASE,
)
# On utilise un histogramme compact au lieu de np.unique pour les labels usuels.
SEUIL_BINCOUT = 4096
# Lecture HDF5 par blocs de ~32 Mio, au lieu d'un trop grand nombre de petites tranches.
TAILLE_BLOC = 32 * 1024 * 1024


def contient_label(chemin: Path) -> bool:
    return any(MOT_LABEL.search(partie) for partie in chemin.parts)


def est_image_brute(chemin_relatif: Path) -> bool:
    """Le dossier images/ est explicitement exclu sauf avec --all."""
    return "images" in (p.lower() for p in chemin_relatif.parts[:-1])


def selectionne(chemin_relatif: Path, jeu_h5: str | None, tout: bool) -> bool:
    if tout:
        return True
    if est_image_brute(chemin_relatif):
        return False
    return contient_label(chemin_relatif) or (
        jeu_h5 is not None and contient_label(Path(jeu_h5))
    )


def tranches_h5(ds: h5py.Dataset):
    """Blocs contenant au plus ~32 Mio, alignes sur les chunks HDF5 si possible."""
    if ds.ndim == 0:
        yield ()
        return
    if not all(ds.shape):
        return
    octets_plan = int(np.prod(ds.shape[1:], dtype=np.int64)) * ds.dtype.itemsize
    taille = max(1, TAILLE_BLOC // max(1, octets_plan))
    if ds.chunks:
        profondeur_chunk = ds.chunks[0]
        taille = max(profondeur_chunk, (taille // profondeur_chunk) * profondeur_chunk)
    taille = min(taille, ds.shape[0])
    for debut in range(0, ds.shape[0], taille):
        yield (slice(debut, min(debut + taille, ds.shape[0])),) + (
            slice(None),
        ) * (ds.ndim - 1)


def classes_dans(tableau: np.ndarray) -> set[int]:
    """Trouve les labels en O(N), sans trier des millions de voxels."""
    a = np.asarray(tableau)
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"Masque non entier : dtype={a.dtype}")
    if a.size == 0:
        return set()
    vmin = int(a.min())
    vmax = int(a.max())
    if 0 <= vmin and vmax <= SEUIL_BINCOUT:
        # Rapide pour les volumes dont les labels sont 0..17 (par exemple).
        histogramme = np.bincount(a.reshape(-1))
        return set(map(int, np.flatnonzero(histogramme)))
    # Fallback pour des valeurs negatives ou de tres grands identifiants.
    return set(map(int, np.unique(a)))


def analyse_fichier(src: Path, rel: Path, tout: bool) -> set[int]:
    ext = src.suffix.lower()
    if ext not in FORMATS or (est_image_brute(rel) and not tout):
        return set()
    classes: set[int] = set()
    if ext in {".h5", ".hdf5"}:
        with h5py.File(src, "r") as f:
            def visite(nom, ds):
                if not isinstance(ds, h5py.Dataset) or not selectionne(rel, nom, tout):
                    return
                for sl in tranches_h5(ds):
                    classes.update(classes_dans(ds[sl]))
            f.visititems(visite)
    elif selectionne(rel, None, tout):
        if ext in {".tif", ".tiff"}:
            try:
                a = tifffile.memmap(src)  # Pas de chargement complet si TIFF non compresse.
            except (ValueError, TypeError):
                a = tifffile.imread(src)
            classes.update(classes_dans(a))
        elif ext == ".npy":
            classes.update(classes_dans(np.load(src, mmap_mode="r", allow_pickle=False)))
        elif ext == ".npz":
            with np.load(src, allow_pickle=False) as archive:
                for cle in archive.files:
                    classes.update(classes_dans(archive[cle]))
    return classes


def construire_lut(conversion: dict[int, int], dtype: np.dtype, taille: int) -> np.ndarray:
    """Table de correspondance O(1) par voxel (sans boucle de masques booleens)."""
    lut = np.arange(taille, dtype=dtype)
    for ancien, nouveau in conversion.items():
        if 0 <= ancien < taille:
            lut[ancien] = nouveau
    return lut


def transformer(tableau: np.ndarray, conversion: dict[int, int],
                cache_lut: dict[str, np.ndarray], taille_lut: int) -> np.ndarray:
    a = np.asarray(tableau)
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"Masque non entier : dtype={a.dtype}")
    if a.size == 0:
        return a.copy()
    if int(a.min()) >= 0 and int(a.max()) < taille_lut:
        cle = a.dtype.str
        if cle not in cache_lut:
            cache_lut[cle] = construire_lut(conversion, a.dtype, taille_lut)
        return cache_lut[cle][a]  # Une seule passe vectorisee.
    # Cas rare : indices negatifs ou valeurs hors de la table.
    resultat = a.copy()
    for ancien, nouveau in conversion.items():
        resultat[a == ancien] = nouveau
    return resultat


def traiter_fichier(src: Path, dest: Path, rel: Path, tout: bool,
                   conversion: dict[int, int], cache_lut: dict[str, np.ndarray],
                   taille_lut: int) -> None:
    ext = src.suffix.lower()
    if ext not in FORMATS or (est_image_brute(rel) and not tout):
        shutil.copy2(src, dest)
        return
    if ext in {".h5", ".hdf5"}:
        # Copie HDF5 pour conserver compression, chunks, attributs et metadonnees.
        shutil.copy2(src, dest)
        with h5py.File(dest, "r+") as f:
            def visite(nom, ds):
                if not isinstance(ds, h5py.Dataset) or not selectionne(rel, nom, tout):
                    return
                for sl in tranches_h5(ds):
                    ds[sl] = transformer(ds[sl], conversion, cache_lut, taille_lut)
            f.visititems(visite)
    elif not selectionne(rel, None, tout):
        shutil.copy2(src, dest)
    elif ext in {".tif", ".tiff"}:
        tifffile.imwrite(dest, transformer(tifffile.imread(src), conversion, cache_lut, taille_lut))
    elif ext == ".npy":
        a = np.load(src, mmap_mode="r", allow_pickle=False)
        np.save(dest, transformer(a, conversion, cache_lut, taille_lut))
    elif ext == ".npz":
        with np.load(src, allow_pickle=False) as archive:
            tableaux = {
                nom: transformer(archive[nom], conversion, cache_lut, taille_lut)
                for nom in archive.files
            }
        np.savez_compressed(dest, **tableaux)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fusionner et renumeroter les labels globalement")
    parser.add_argument("input_dir", nargs="?", default="data", help="Dossier source (defaut : data)")
    parser.add_argument("--all", action="store_true", help="Traiter TOUS les fichiers, y compris les images brutes (attention)")
    args = parser.parse_args()

    source = Path(args.input_dir).expanduser().resolve()
    if not source.is_dir():
        parser.error(f"Dossier introuvable : {source}")
    sortie = source.with_name(source.name + "_label_merge")
    if sortie.exists():
        parser.error(f"Le dossier de sortie existe deja : {sortie}")

    fichiers = sorted(p for p in source.rglob("*") if p.is_file())
    presents: set[int] = set()
    train_bruts: set[int] = set()
    for fichier in tqdm(fichiers, desc="Analyse des labels", unit="fichier"):
        rel = fichier.relative_to(source)
        valeurs = analyse_fichier(fichier, rel, args.all)
        presents.update(valeurs)
        if rel.parts and rel.parts[0] == "train":
            train_bruts.update(valeurs)

    if not presents:
        parser.error("Aucun masque reconnu. Verifier l'arborescence et les noms 'labels' / 'mask'.")
    fusionnees = sorted({FUSIONS.get(x, x) for x in presents})
    compact = {x: i for i, x in enumerate(fusionnees)}
    conversion = {x: compact[FUSIONS.get(x, x)] for x in presents}

    if (source / "train").is_dir():
        train_fusionnees = {FUSIONS.get(x, x) for x in train_bruts}
        manquantes = sorted(set(fusionnees) - train_fusionnees)
        if manquantes:
            parser.error(
                f"Classes fusionnees absentes du train (mais presentes ailleurs) : {manquantes}. "
                "Il faut verifier le decoupage train/val."
            )

    print("Correspondance originale -> finale :", dict(sorted(conversion.items())))
    print("Classes finales :", list(range(len(fusionnees))))
    taille_lut = max(presents) + 1 if min(presents) >= 0 and max(presents) <= 65535 else 0
    cache_lut: dict[str, np.ndarray] = {}

    sortie.mkdir(parents=True)
    # Ecrit la correspondance pour tracer les annotations de la sortie.
    (sortie / "label_mapping.json").write_text(
        json.dumps({
            "source": str(source),
            "original_to_final": {str(k): v for k, v in sorted(conversion.items())},
            "fused_to_final": {str(k): v for k, v in compact.items()},
            "num_classes": len(fusionnees),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for fichier in tqdm(fichiers, desc="Creation du dataset", unit="fichier"):
        rel = fichier.relative_to(source)
        dest = sortie / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        traiter_fichier(fichier, dest, rel, args.all, conversion, cache_lut, taille_lut)
    print(f"Dataset cree : {sortie}")


if __name__ == "__main__":
    main()
