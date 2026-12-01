#!/usr/bin/env python3
"""Prévisualise les data augmentations MONAI sur les VOLUMES 3D ENTIERS.

À déposer dans projet_MindBug/, à côté de dataloader.py.
Le script importe train_transform et RandFlipLRSwapLabelsd depuis dataloader.py.
Avec au moins 3 échantillons, le troisième montre spécifiquement le flip
horizontal et le remappage des labels (sans les autres augmentations).

L'image ET son label entiers sont transformés (aucun crop et aucun resize
avant l'augmentation). Les résultats sont *seulement* sous-échantillonnés
APRÈS augmentation pour la prévisualisation, afin de limiter la RAM.

Exemples :
    python test_data_augmentations.py --id 756
    python test_data_augmentations.py --id 756 --samples 4
    python test_data_augmentations.py --id 722 --species striatula --axe Y
    python test_data_augmentations.py --split val --id 757
    python test_data_augmentations.py --id 756 --preview-max-side 384
    python test_data_augmentations.py --id 756 --show

En SSH sans affichage graphique, un PNG est toujours enregistré.
Attention : les volumes 3D entiers peuvent demander plusieurs dizaines de Go
sur un nœud de calcul. Ne pas lancer sur le nœud de connexion Jean-Zay.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import math
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm.auto import tqdm


def importer_dataloader(chemin: Path):
    if not chemin.is_file():
        raise FileNotFoundError(f"Dataloader introuvable : {chemin}")
    spec = importlib.util.spec_from_file_location("mindbug_dataloader_preview", chemin)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Impossible d'importer : {chemin}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "train_transform"):
        raise AttributeError(f"{chemin} ne définit pas de train_transform")
    return module


def dossiers_de_donnees(racine: Path, split: str) -> tuple[Path, Path]:
    if split == "brut":
        base = racine / "dataset" / "brut"
        return base / "input_hdf5", base / "label_hdf5"
    base = racine / "dataset" / "data" / split
    return base / "images", base / "labels"


def selectionner_paire(
    racine: Path, split: str, identifiant: str | None, espece: str | None
) -> tuple[Path, Path]:
    images_dir, labels_dir = dossiers_de_donnees(racine, split)
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Dossiers introuvables :\n  {images_dir}\n  {labels_dir}\n"
            "Place le script à la racine projet_MindBug ou utilise --root."
        )
    candidats = []
    for image_path in sorted(images_dir.rglob("*.h5")):
        relative_path = image_path.relative_to(images_dir)
        label_path = labels_dir / relative_path
        if not label_path.is_file():
            continue
        if identifiant and image_path.stem != identifiant.removesuffix(".h5"):
            continue
        if espece and espece.casefold().replace(" ", "-") not in relative_path.parent.as_posix().casefold().replace(" ", "-"):
            continue
        candidats.append((image_path, label_path))
    if not candidats:
        raise FileNotFoundError(
            f"Aucune paire trouvée : split={split}, id={identifiant}, species={espece}."
        )
    if identifiant is None and espece is None:
        candidats.sort(key=lambda paire: (paire[0].stem != "756", str(paire[0])))
    return candidats[0]


def trouver_dataset(h5_file: h5py.File, noms: tuple[str, ...], chemin: Path):
    for nom in noms:
        if nom in h5_file and isinstance(h5_file[nom], h5py.Dataset):
            return h5_file[nom]
    raise KeyError(
        f"Dataset {noms} absent de {chemin}; clés : {list(h5_file.keys())}"
    )


def infos_hdf5(image_path: Path, label_path: Path):
    with h5py.File(image_path, "r") as fh_i, h5py.File(label_path, "r") as fh_l:
        ds_i = trouver_dataset(fh_i, ("image", "volume"), image_path)
        ds_l = trouver_dataset(fh_l, ("label", "volume"), label_path)
        forme_i, forme_l = tuple(ds_i.shape), tuple(ds_l.shape)
        if len(forme_i) != 3 or forme_i != forme_l:
            raise ValueError(f"Les volumes doivent être 3D et identiques : {forme_i} / {forme_l}")
        return forme_i, ds_i.dtype, ds_l.dtype


def lire_paire(image_path: Path, label_path: Path):
    """Charge image et masque COMPLETS, sans découpe ni réduction."""
    exts = (image_path.suffix.lower(), label_path.suffix.lower())
    if all(ext in (".h5", ".hdf5") for ext in exts):
        with h5py.File(image_path, "r") as fh_i, h5py.File(label_path, "r") as fh_l:
            ds_i = trouver_dataset(fh_i, ("image", "volume"), image_path)
            ds_l = trouver_dataset(fh_l, ("label", "volume"), label_path)
            if len(ds_i.shape) != 3 or ds_i.shape != ds_l.shape:
                raise ValueError(f"Formes image/label invalides : {ds_i.shape} / {ds_l.shape}")
            image = ds_i[...]
            label = ds_l[...]
    elif all(ext in (".tif", ".tiff") for ext in exts):
        import tifffile
        image = tifffile.imread(image_path)
        label = tifffile.imread(label_path)
        if image.ndim != 3 or image.shape != label.shape:
            raise ValueError(f"Formes image/label invalides : {image.shape} / {label.shape}")
    else:
        raise ValueError("Utilise deux fichiers .h5/.hdf5 ou deux fichiers .tif/.tiff")
    return image, label


def en_numpy(tensor):
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def mini_volume(tensor, max_side: int):
    """Réduit la COPIE DE VISUALISATION, jamais les données à augmenter."""
    volume = en_numpy(tensor)
    if volume.ndim == 4 and volume.shape[0] == 1:
        volume = volume[0]  # canal MONAI
    if volume.ndim != 3:
        raise ValueError(f"Attendu volume (D,H,W), obtenu {volume.shape}")
    pas = max(1, math.ceil(max(volume.shape) / max_side))
    # Le pas commun aux 3 axes préserve les proportions du cerveau.
    return np.ascontiguousarray(volume[::pas, ::pas, ::pas]), pas


def ajouter_ligne_de_visualisation(images, labels, titres, image, label, titre, max_side):
    apercu_image, pas_i = mini_volume(image, max_side)
    apercu_label, pas_l = mini_volume(label, max_side)
    if pas_i != pas_l or apercu_image.shape != apercu_label.shape:
        raise ValueError(
            f"Aperçus désalignés image={apercu_image.shape}, label={apercu_label.shape}"
        )
    images.append(apercu_image.astype(np.float32, copy=False))
    labels.append(apercu_label.astype(np.int32, copy=False))
    titres.append(titre)
    return pas_i


def verifier_memoire(forme):
    voxels = math.prod(forme)
    gib_image = voxels * 4 / 2**30
    gib_label = voxels * 8 / 2**30
    print(
        f"Volume complet : {forme} ({voxels:,} voxels)\n"
        f"Mémoire minimale image float32 + label int64 : "
        f"{gib_image + gib_label:.2f} Gio, sans compter copies et MONAI."
    )
    if voxels > 100_000_000:
        print(
            "ATTENTION : les transformations MONAI 3D sur le volume entier "
            "peuvent consommer plusieurs dizaines de Gio supplémentaires.\n"
            "Lancer sur un nœud de calcul disposant de RAM suffisante, pas sur un login node."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Appliquer train_transform au volume 3D ENTIER, sans crop, puis visualiser."
    )
    parser.add_argument("image", nargs="?", type=Path, help="Chemin image .h5 ou .tif (avec LABEL)")
    parser.add_argument("label", nargs="?", type=Path, help="Chemin label correspondant")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Racine du projet MindBug (défaut : dossier du script)")
    parser.add_argument("--split", choices=("train", "val", "brut"), default="train")
    parser.add_argument("--id", type=str, default=None, help="Exemple : 756 ou 722")
    parser.add_argument("--species", "--espece", type=str, default=None,
                        help="Exemple : flavolineata, striatula")
    parser.add_argument("--dataloader", type=Path, default=Path("dataloader.py"),
                        help="Module à tester, relatif à --root")
    parser.add_argument("--samples", "-n", type=int, default=3,
                        help="Nombre de tirages indépendants (défaut : 3)")
    parser.add_argument("--axe", "--axis", choices=("Z", "Y", "X"), default="Z")
    parser.add_argument("--preview-max-side", type=int, default=512,
                        help="Taille max de l'aperçu (réduction APRÈS les transformations, défaut 512)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random-third", action="store_true",
                        help="Tirage 3 aléatoire ordinaire au lieu du flip gauche/droite isolé")
    parser.add_argument("--save", type=Path, default=None, help="PNG de sortie")
    parser.add_argument("--show", action="store_true",
                        help="Afficher une fenêtre interactive avec curseur de coupe")
    parser.add_argument("--no-show", action="store_true", help="Compatibilité ancienne CLI")
    args = parser.parse_args()

    if (args.image is None) != (args.label is None):
        parser.error("Fournis IMAGE et LABEL ensemble, ou aucun des deux.")
    if args.samples <= 0 or args.preview_max_side <= 0:
        parser.error("--samples et --preview-max-side doivent être > 0")
    if args.show and args.no_show:
        parser.error("--show et --no-show sont incompatibles")
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.widgets import Slider
    from monai.transforms import NormalizeIntensityd

    racine = args.root.expanduser().resolve()
    if args.image is None:
        image_path, label_path = selectionner_paire(racine, args.split, args.id, args.species)
    else:
        image_path, label_path = args.image.expanduser().resolve(), args.label.expanduser().resolve()

    dataloader_path = args.dataloader.expanduser()
    if not dataloader_path.is_absolute():
        dataloader_path = racine / dataloader_path
    dataloader = importer_dataloader(dataloader_path)
    transform = dataloader.train_transform

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if hasattr(transform, "set_random_state"):
            transform.set_random_state(seed=args.seed)

    if image_path.suffix.lower() in (".h5", ".hdf5"):
        forme, _, _ = infos_hdf5(image_path, label_path)
        verifier_memoire(forme)

    print(f"Image      : {image_path}")
    print(f"Label      : {label_path}")
    print(f"Dataloader : {dataloader_path}")
    print("Mode       : augmentation de l'INTÉGRALITÉ du volume 3D (aucun crop)")

    image, label = lire_paire(image_path, label_path)
    if not np.issubdtype(label.dtype, np.integer):
        if not np.all(np.isfinite(label)) or not np.array_equal(label, np.rint(label)):
            raise ValueError("Le label contient des valeurs non entières ou non finies")
    image_t = torch.from_numpy(np.ascontiguousarray(image)).float().unsqueeze(0)
    label_t = torch.from_numpy(np.ascontiguousarray(label)).long().unsqueeze(0)
    del image, label
    gc.collect()

    images, labels, titres = [], [], []
    # L'original est normalisé comme dans train_transform, sans augmentation.
    ref = NormalizeIntensityd(keys=["image"], nonzero=False, channel_wise=True)(
        {"image": image_t}
    )
    pas_ref = ajouter_ligne_de_visualisation(
        images, labels, titres, ref["image"], label_t, "Original normalisé",
        args.preview_max_side,
    )
    print(f"Aperçu uniquement : pas d'affichage = 1 voxel sur {pas_ref} par axe")
    del ref
    gc.collect()

    for i in tqdm(range(1, args.samples + 1), desc="Data augmentations 3D", unit="volume"):
        # Le même volume ENTIER est utilisé pour chacun des tirages.
        # Tirage 3 : test contrôlé du flip seul, pour vérifier les permutations.
        flip_seul = i == 3 and not args.random_third
        if flip_seul:
            flip = dataloader.RandFlipLRSwapLabelsd(prob=1.0)
            base_image = NormalizeIntensityd(
                keys=["image"], nonzero=False, channel_wise=True
            )({"image": image_t.clone()})["image"]
            resultat = flip({"image": base_image, "label": label_t.clone()})
            del base_image
        else:
            resultat = transform({"image": image_t.clone(), "label": label_t.clone()})
        out_image, out_label = resultat["image"], resultat["label"]
        forme_i = tuple(out_image.shape[-3:])
        forme_l = tuple(out_label.shape[-3:])
        if forme_i != forme_l:
            raise ValueError(f"Tirage {i} : image/label désalignés : {forme_i} / {forme_l}")
        # Si H != W, RandRotate90d échange H et W pour les rotations 90/270°.
        if forme_i != tuple(image_t.shape[-3:]):
            tqdm.write(f"Tirage {i} : dimensions après rotation : {forme_i}")
        pas = ajouter_ligne_de_visualisation(
            images, labels, titres, out_image, out_label,
            "Augmentation 3 — Flip G/D + échange labels" if flip_seul else f"Augmentation {i}",
            args.preview_max_side,
        )
        actifs = (["RandFlipLRSwapLabelsd (flip seul forcé)"] if flip_seul else [
            type(t).__name__ for t in getattr(transform, "transforms", [])
            if getattr(t, "_do_transform", False)
        ])
        tqdm.write(
            f"Tirage {i}/{args.samples} : "
            f"{', '.join(actifs) if actifs else 'aucune augmentation aléatoire détectée'} "
            f"| aperçu pas={pas}"
        )
        del resultat, out_image, out_label
        gc.collect()

    # Seuls les aperçus sous-échantillonnés sont conservés en mémoire.
    del image_t, label_t
    gc.collect()
    toutes_classes = sorted(set().union(*(set(np.unique(lab).tolist()) for lab in labels)))
    couleurs = plt.get_cmap("turbo")(np.linspace(0, 1, max(2, len(toutes_classes))))
    cmap = ListedColormap(couleurs)
    norme = BoundaryNorm(np.arange(len(toutes_classes) + 1) - .5, cmap.N)

    def labels_visibles(coupe_2d):
        indices = np.searchsorted(toutes_classes, coupe_2d)
        return np.ma.masked_where(coupe_2d == 0, indices)

    axe = {"Z": 0, "Y": 1, "X": 2}[args.axe]
    vmin, vmax = np.percentile(images[0], (1, 99))
    if vmax <= vmin:
        vmin, vmax = float(images[0].min()), float(images[0].max() + 1)

    fig, axes = plt.subplots(len(images), 2, figsize=(12, 3.2 * len(images)), squeeze=False)
    fig.subplots_adjust(bottom=0.12, hspace=0.4)
    artistes = []

    def position_coupe(volume, pourcentage: float):
        # Pour les volumes non carrés pivotés 90/270°, les dimensions changent.
        # Le curseur contrôle la position RELATIVE dans chaque volume.
        return int(round(pourcentage * (volume.shape[axe] - 1) / 100))

    for j, (im_3d, lab_3d) in enumerate(zip(images, labels)):
        ax_im, ax_lab = axes[j]
        pos = position_coupe(im_3d, 50)
        plan_i = np.take(im_3d, pos, axis=axe)
        plan_l = labels_visibles(np.take(lab_3d, pos, axis=axe))
        h1 = ax_im.imshow(plan_i, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        h2 = ax_lab.imshow(plan_i, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        h3 = ax_lab.imshow(plan_l, cmap=cmap, norm=norme, alpha=.5, interpolation="nearest")
        ax_im.set_title(f"{titres[j]} — image")
        ax_lab.set_title(f"{titres[j]} — image + labels")
        ax_im.axis("off")
        ax_lab.axis("off")
        artistes.append((h1, h2, h3))

    slider_ax = fig.add_axes((.15, .035, .70, .025))
    slider = Slider(slider_ax, f"Coupe {args.axe} (%)", 0, 100,
                    valinit=50, valstep=1)

    def mise_a_jour(_):
        pourcentage = float(slider.val)
        for im, lab, (h1, h2, h3) in zip(images, labels, artistes):
            pos = position_coupe(im, pourcentage)
            plan_i = np.take(im, pos, axis=axe)
            h1.set_data(plan_i)
            h2.set_data(plan_i)
            h3.set_data(labels_visibles(np.take(lab, pos, axis=axe)))
            # Important pour les rotations 90/270° qui changent H/W.
            h1.axes.set_xlim(-.5, plan_i.shape[1] - .5)
            h1.axes.set_ylim(plan_i.shape[0] - .5, -.5)
            h2.axes.set_xlim(-.5, plan_i.shape[1] - .5)
            h2.axes.set_ylim(plan_i.shape[0] - .5, -.5)
        fig.canvas.draw_idle()

    slider.on_changed(mise_a_jour)
    fig.suptitle(
        f"MindBug — {image_path.parent.name}/{image_path.stem} — "
        "augmentation du volume ENTIER (sans crop)", fontsize=12,
    )

    if args.save is None:
        sortie = racine / "outputs" / "augmentations_test" / (
            f"{args.split}_{image_path.parent.name}_{image_path.stem}_full_volume.png"
        )
    else:
        sortie = args.save.expanduser()
        if not sortie.is_absolute():
            sortie = racine / sortie
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=140, bbox_inches="tight")
    print(f"PNG enregistré : {sortie}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
