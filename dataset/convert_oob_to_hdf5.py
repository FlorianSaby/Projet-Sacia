from pathlib import Path
import argparse
import re
import zlib

import h5py
import numpy as np
import tifffile
from PIL import Image


DEFAULT_SOURCE = Path("data/test_brut")
DEFAULT_OUTPUT = Path("data/test")

SUPPORTED_EXTENSIONS = {
    ".lsm",
    ".czi",
    ".tif",
    ".tiff",
    ".am",
    ".npy",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
}


AMIRA_DTYPES = {
    "byte": np.uint8,
    "ubyte": np.uint8,
    "char": np.int8,
    "short": np.int16,
    "ushort": np.uint16,
    "int": np.int32,
    "uint": np.uint32,
    "long": np.int32,
    "float": np.float32,
    "double": np.float64,
}

def sanitize_name(name: str) -> str:
    """
    Remplace un ou plusieurs espaces par un tiret.

    Exemple :
        "image test 01.lsm" -> "image-test-01.lsm"
    """
    return re.sub(r"\s+", "-", name.strip())

def sanitize_relative_path(relative_path: Path) -> Path:
    """
    Remplace les espaces par des tirets dans le nom du fichier
    et dans les éventuels sous-dossiers.
    """
    return Path(
        *(sanitize_name(part) for part in relative_path.parts)
    )

def decode_hxbyterle(
    compressed_data: bytes,
    expected_size: int,
) -> bytes:
    """Décompresse un bloc AmiraMesh HxByteRLE."""

    output = bytearray()
    position = 0

    while len(output) < expected_size:
        if position >= len(compressed_data):
            raise ValueError(
                "Bloc HxByteRLE tronqué avant la fin des données."
            )

        control = compressed_data[position]
        position += 1

        if control == 0:
            raise ValueError(
                "Bloc HxByteRLE invalide : octet de contrôle nul."
            )

        if control > 0x7F:
            # 129..255 représentent un bloc littéral de 1..127 octets.
            literal_length = control - 0x80
            end_position = position + literal_length

            if end_position > len(compressed_data):
                raise ValueError(
                    "Bloc littéral HxByteRLE tronqué."
                )

            output.extend(compressed_data[position:end_position])
            position = end_position

        else:
            # 1..127 : répéter l'octet suivant `control` fois.
            if position >= len(compressed_data):
                raise ValueError(
                    "Bloc répété HxByteRLE tronqué."
                )

            output.extend(
                bytes([compressed_data[position]]) * control
            )
            position += 1

        if len(output) > expected_size:
            raise ValueError(
                "Le bloc HxByteRLE produit plus de données "
                "que la taille attendue."
            )

    return bytes(output)


def decompress_hxzip(compressed_data: bytes) -> bytes:
    """Décompresse un bloc HxZip (zlib/gzip, avec secours raw DEFLATE)."""

    errors = []

    # 47 détecte automatiquement un flux zlib ou gzip.
    for window_bits in (zlib.MAX_WBITS | 32, zlib.MAX_WBITS, -zlib.MAX_WBITS):
        try:
            return zlib.decompress(
                compressed_data,
                wbits=window_bits,
            )
        except zlib.error as error:
            errors.append(str(error))

    raise ValueError(
        "Impossible de décompresser le bloc HxZip : "
        + " | ".join(errors)
    )


def read_amira_mesh(file_path: Path) -> tuple[np.ndarray, dict]:
    """
    Lit un fichier AmiraMesh binaire.

    Encodages pris en charge :
        - bloc binaire brut ;
        - HxZip ;
        - HxByteRLE.

    Le tableau retourné a généralement la forme (Z, Y, X) ou
    (Z, Y, X, C).
    """

    with open(file_path, "rb") as file:
        content = file.read()

    marker_match = re.search(rb"\r?\n@1\s*\r?\n", content)

    if marker_match is None:
        raise ValueError(
            "Impossible de trouver le début des données '@1'. "
            "Le fichier utilise peut-être une structure AmiraMesh "
            "non prise en charge."
        )

    header_bytes = content[:marker_match.start()]
    stored_data = content[marker_match.end():]
    header = header_bytes.decode("latin-1", errors="replace")

    dimensions_match = re.search(
        r"define\s+Lattice\s+(\d+)\s+(\d+)\s+(\d+)",
        header,
        flags=re.IGNORECASE,
    )

    if dimensions_match is None:
        raise ValueError(
            "Dimensions AmiraMesh introuvables dans l'en-tête."
        )

    x_size, y_size, z_size = map(
        int,
        dimensions_match.groups(),
    )

    lattice_match = re.search(
        r"Lattice\s*\{\s*"
        r"(byte|ubyte|char|short|ushort|int|uint|long|float|double)"
        r"(?:\[(\d+)\])?"
        r"\s+[^}]+\}\s*=*\s*@1"
        r"(?:\(\s*(HxZip|HxByteRLE)\s*,\s*(\d+)\s*\))?",
        header,
        flags=re.IGNORECASE,
    )

    if lattice_match is None:
        raise ValueError(
            "Description du bloc Lattice introuvable dans l'en-tête."
        )

    amira_type = lattice_match.group(1).lower()
    number_of_components = int(lattice_match.group(2) or 1)
    compression = (
        lattice_match.group(3).lower()
        if lattice_match.group(3)
        else "raw"
    )
    compressed_length = (
        int(lattice_match.group(4))
        if lattice_match.group(4)
        else None
    )

    dtype = np.dtype(AMIRA_DTYPES[amira_type])

    if "BINARY-BIG-ENDIAN" in header.upper():
        dtype = dtype.newbyteorder(">")
    elif "BINARY-LITTLE-ENDIAN" in header.upper():
        dtype = dtype.newbyteorder("<")
    else:
        raise ValueError(
            "Seuls les fichiers AmiraMesh binaires sont pris en charge."
        )

    expected_values = (
        x_size
        * y_size
        * z_size
        * number_of_components
    )
    expected_bytes = expected_values * dtype.itemsize

    if compressed_length is not None:
        if len(stored_data) < compressed_length:
            raise ValueError(
                f"Bloc {compression} tronqué : "
                f"{len(stored_data)} octets disponibles, "
                f"{compressed_length} annoncés."
            )
        encoded_data = stored_data[:compressed_length]
    else:
        encoded_data = stored_data

    if compression == "hxzip":
        raw_data = decompress_hxzip(encoded_data)
    elif compression == "hxbyterle":
        raw_data = decode_hxbyterle(
            encoded_data,
            expected_size=expected_bytes,
        )
    else:
        raw_data = encoded_data

    if len(raw_data) < expected_bytes:
        raise ValueError(
            f"Données AmiraMesh insuffisantes après décodage : "
            f"{len(raw_data)} octets disponibles, "
            f"{expected_bytes} attendus. "
            f"Encodage détecté : {compression}."
        )

    # On ignore les éventuels octets de fin après le bloc attendu.
    raw_data = raw_data[:expected_bytes]

    array = np.frombuffer(
        raw_data,
        dtype=dtype,
        count=expected_values,
    )

    # Amira indique les dimensions en X Y Z.
    # En NumPy, on utilise généralement Z Y X.
    if number_of_components == 1:
        array = array.reshape(
            z_size,
            y_size,
            x_size,
        )
    else:
        array = array.reshape(
            z_size,
            y_size,
            x_size,
            number_of_components,
        )

    metadata = {
        "format": "AmiraMesh",
        "dimensions_xyz": (x_size, y_size, z_size),
        "number_of_components": number_of_components,
        "amira_type": amira_type,
        "compression": compression,
    }

    if compressed_length is not None:
        metadata["compressed_length"] = compressed_length

    bounding_box_match = re.search(
        r"BoundingBox\s+"
        r"([-+eE0-9.]+)\s+([-+eE0-9.]+)\s+"
        r"([-+eE0-9.]+)\s+([-+eE0-9.]+)\s+"
        r"([-+eE0-9.]+)\s+([-+eE0-9.]+)",
        header,
    )

    if bounding_box_match:
        metadata["bounding_box"] = tuple(
            float(value)
            for value in bounding_box_match.groups()
        )

    return array, metadata


def read_microscopy_image(
    file_path: Path,
) -> tuple[np.ndarray, dict]:
    """
    Lit une image ou un volume 3D et retourne :
        - un tableau NumPy ;
        - un dictionnaire de métadonnées.
    """

    extension = file_path.suffix.lower()
    metadata = {}

    if extension in {".lsm", ".tif", ".tiff"}:
        with tifffile.TiffFile(file_path) as tif:
            series = tif.series[0]
            array = series.asarray()

            metadata["format"] = extension.removeprefix(".")
            metadata["axes"] = getattr(series, "axes", "")
            metadata["series_shape"] = series.shape

            if tif.is_lsm:
                metadata["format"] = "Zeiss LSM"

    elif extension == ".czi":
        try:
            import czifile
        except ImportError as error:
            raise ImportError(
                "La lecture des fichiers .czi nécessite le module czifile. "
                "Installez-le avec : python -m pip install czifile imagecodecs"
            ) from error

        # CZI peut contenir plusieurs axes (scène, temps, canaux, Z, Y, X).
        # On retire UNIQUEMENT les axes de taille 1 : aucun canal/voxel n'est
        # supprimé si sa dimension a une taille supérieure à 1.
        array = czifile.imread(str(file_path))
        metadata["format"] = "Zeiss CZI"
        metadata["original_shape"] = np.shape(array)
        array = np.squeeze(array)

    elif extension == ".am":
        array, metadata = read_amira_mesh(file_path)

    elif extension == ".npy":
        array = np.load(file_path)
        metadata["format"] = "NumPy"

    elif extension in {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp",
    }:
        with Image.open(file_path) as image:
            array = np.asarray(image)

        metadata["format"] = extension.removeprefix(".")

    else:
        raise ValueError(
            f"Extension non prise en charge : {extension}"
        )

    return np.asarray(array), metadata


def convert_to_hdf5(source_path: Path, output_path: Path) -> None:
    array, metadata = read_microscopy_image(source_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Écriture atomique : si la conversion échoue, le fichier final
    # n'est pas remplacé par un HDF5 incomplet.
    temporary_path = output_path.with_suffix(".h5.partial")
    try:
        with h5py.File(temporary_path, "w") as h5_file:
            dataset = h5_file.create_dataset(
                "image",
                data=array,
                compression="gzip",
                compression_opts=4,
                chunks=True,
            )

            dataset.attrs["original_filename"] = source_path.name
            dataset.attrs["original_extension"] = source_path.suffix
            dataset.attrs["shape"] = array.shape
            dataset.attrs["dtype"] = str(array.dtype)
            dataset.attrs["ndim"] = array.ndim

            for key, value in metadata.items():
                try:
                    dataset.attrs[key] = value
                except TypeError:
                    dataset.attrs[key] = str(value)

        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def print_shape_ranges(
    shapes_by_ndim: dict[int, list[tuple[int, ...]]],
    source_directory: Path,
) -> None:
    """
    Affiche les valeurs minimale et maximale de chaque dimension.

    Les tableaux ayant des nombres de dimensions différents sont
    affichés séparément.
    """

    print(f"\nPlage des shapes pour {source_directory} :")

    if not shapes_by_ndim:
        print("  Aucune shape disponible.")
        return

    for ndim, shapes in sorted(shapes_by_ndim.items()):
        shapes_array = np.asarray(
            shapes,
            dtype=np.int64,
        )

        minimum_shape = shapes_array.min(axis=0)
        maximum_shape = shapes_array.max(axis=0)

        print(
            f"\n  Tableaux {ndim}D "
            f"({len(shapes)} fichier(s)) :"
        )

        for dimension_index, (
            minimum_value,
            maximum_value,
        ) in enumerate(
            zip(minimum_shape, maximum_shape)
        ):
            print(
                f"    Dimension {dimension_index} : "
                f"min={minimum_value}, "
                f"max={maximum_value}"
            )

        print(
            "    Shape minimale par dimension : "
            f"{tuple(minimum_shape)}"
        )

        print(
            "    Shape maximale par dimension : "
            f"{tuple(maximum_shape)}"
        )

def convert_directory(
    source_directory: Path,
    output_directory: Path,
    overwrite: bool = False,
) -> None:

    if not source_directory.exists():
        print(f"[ERREUR] Dossier introuvable : {source_directory}")
        return

    files = sorted(
        file_path
        for file_path in source_directory.rglob("*")
        if (
            file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    )

    print(
        f"\n{len(files)} fichier(s) trouvé(s) "
        f"dans {source_directory}"
    )

    converted_count = 0
    skipped_count = 0
    error_count = 0
    seen_outputs = set()

    # Les shapes sont regroupées selon leur nombre de dimensions.
    #
    # Exemple :
    # {
    #     3: [(30, 512, 512), (45, 256, 256)],
    #     4: [(2, 30, 512, 512)]
    # }
    shapes_by_ndim: dict[int, list[tuple[int, ...]]] = {}

    for source_path in files:
        relative_path = source_path.relative_to(source_directory)

        # Remplacement des espaces dans le nom du fichier
        # et dans les sous-dossiers.
        sanitized_relative_path = sanitize_relative_path(
            relative_path
        )

        # On conserve l'extension dans le nom pour éviter les collisions :
        # Apis-mellifera-01-Stitch.{am,czi,tif} -> trois fichiers distincts.
        output_path = (
            output_directory
            / sanitized_relative_path.parent
            / f"{sanitized_relative_path.stem}__{source_path.suffix.lower().lstrip('.')}.h5"
        )

        if output_path in seen_outputs:
            error_count += 1
            print(f"[ERREUR] Nom de sortie en collision : {output_path}")
            continue
        seen_outputs.add(output_path)

        if output_path.exists() and not overwrite:
            skipped_count += 1
            print(f"[IGNORÉ] Déjà présent : {output_path}")
            continue

        try:
            convert_to_hdf5(
                source_path,
                output_path,
            )

            with h5py.File(output_path, "r") as h5_file:
                dataset = h5_file["image"]
                current_shape = tuple(dataset.shape)

            converted_count += 1

            shapes_by_ndim.setdefault(
                len(current_shape),
                [],
            ).append(current_shape)

            print(
                f"[OK] {source_path} "
                f"-> {output_path} "
                f"| shape={current_shape}"
            )

        except Exception as error:
            error_count += 1

            print(
                f"[ERREUR] {source_path} : "
                f"{type(error).__name__}: {error}"
            )

    print(
        f"\nConversion terminée pour {source_directory} : "
        f"{converted_count} fichier(s) converti(s), "
        f"{skipped_count} déjà présent(s), "
        f"{error_count} erreur(s)."
    )

    print_shape_ranges(
        shapes_by_ndim=shapes_by_ndim,
        source_directory=source_directory,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convertit récursivement les fichiers du dossier test_OOB en HDF5."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Reconvertit les fichiers HDF5 déjà présents.",
    )
    args = parser.parse_args()
    convert_directory(args.source, args.output, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
