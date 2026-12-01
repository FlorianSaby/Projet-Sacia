#!/usr/bin/env python3
"""Memory-conscious post-processing of 3D multiclass label TIFFs (ZYX).

Dependencies: numpy scipy tifffile tqdm (imagecodecs may be needed for some inputs).
Recursively mirrors visible input TIFF paths into a separate output directory.
Hidden files and directories (names beginning with a dot) are ignored.
All spatial distances are expressed in the units of --spacing (default voxels).
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import ctypes
import math
import hashlib
import json
import shutil
import sys
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage as ndi
import tifffile
from tqdm import tqdm


def ellipsoid(radius, spacing):
    """Spherical footprint in physical space, ellipsoidal in voxel space."""
    ext = tuple(int(math.floor(radius / s + 1e-9)) for s in spacing)
    grid = np.ogrid[tuple(slice(-n, n + 1) for n in ext)]
    d2 = sum((g * s) ** 2 for g, s in zip(grid, spacing))
    return d2 <= radius**2 + 1e-9, ext


def remove_components(mask, structure, min_size, largest=False,
                      keep_top_k=0, min_relative_size=0.0):
    """Filter a single class; relative size is measured against its largest CC.

    All active criteria are combined. K=0 means unlimited, and largest=True
    overrides K to 1. Equal-size components are resolved by scan order.
    """
    k = 1 if largest else keep_top_k
    if k == 0 and min_size <= 1 and min_relative_size == 0:
        return mask
    components, n = ndi.label(mask, structure=structure, output=np.int32)
    if n == 0:
        return mask
    if n == 1:
        if min_size > 1 and np.count_nonzero(mask) < min_size:
            mask.fill(False)
        return mask
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    # Integer size >= relative_size * largest size (round up).
    cutoff = max(1, min_size, math.ceil(min_relative_size * int(sizes.max())))
    keep = sizes >= cutoff
    if k:
        eligible = np.flatnonzero(keep)
        if eligible.size > k:
            # Linear-time selection of the kth size; deterministic ties.
            values = sizes[eligible]
            boundary = np.partition(values, eligible.size - k)[eligible.size - k]
            above = eligible[values > boundary]
            tied = eligible[values == boundary][:k - above.size]
            keep.fill(False)
            keep[above] = True
            keep[tied] = True
    return keep[components]


def filter_class_components(mask, structure, args, largest):
    return remove_components(mask, structure, args.min_size, largest,
                             args.keep_top_k, args.min_relative_size)


def fill_holes(mask, structure, max_size):
    filled = ndi.binary_fill_holes(mask, structure=structure)
    if max_size <= 0:
        return filled
    holes = filled & ~mask
    del filled
    components, n = ndi.label(holes, structure=structure, output=np.int32)
    del holes
    if n == 0:
        return mask
    sizes = np.bincount(components.ravel())
    keep = sizes <= max_size
    keep[0] = False
    mask |= keep[components]
    return mask


def padded_box(box, shape, halo):
    return tuple(slice(max(0, b.start - h), min(n, b.stop + h))
                 for b, n, h in zip(box, shape, halo))


def label_boxes(volume):
    """Find all bounding boxes in one scan for ordinary dense label IDs."""
    largest = int(volume.max())
    if volume.dtype.kind == 'i' and int(volume.min()) < 0:
        raise ValueError('Labels must be nonnegative; background is 0.')
    if largest <= 65535:
        return [(i, box) for i, box in enumerate(ndi.find_objects(volume, max_label=largest), 1)
                if box is not None] if largest else []
    # Sparse, large numeric IDs: avoid allocating an array indexed by max ID.
    result = []
    for value in np.unique(volume):
        if value:
            mask = volume == value
            box = ndi.find_objects(mask, max_label=1)[0]
            result.append((int(value), box))
            del mask
    return result


def morphology(mask, operation, footprint, ext, roi, shape):
    if not any(ext):
        return mask
    # Replicate the actual image edges so closing does not erase truncated
    # objects. At interior ROI boundaries, the precomputed halo is sufficient.
    pad = tuple((2 * r if b.start == 0 else 0,
                 2 * r if b.stop == n else 0)
                for r, b, n in zip(ext, roi, shape))
    if any(a or b for a, b in pad):
        padded = np.pad(mask, pad, mode='edge')
        result = operation(padded, structure=footprint)
        crop = tuple(slice(a, result.shape[i] - b if b else None)
                     for i, (a, b) in enumerate(pad))
        return result[crop].copy()
    return operation(mask, structure=footprint)


def alloc(shape, dtype, temp, name, disk_backed):
    if disk_backed:
        arr = np.memmap(Path(temp) / name, mode='w+', dtype=dtype, shape=shape)
        arr.fill(0)
        return arr
    return np.zeros(shape, dtype=dtype)


def compute_class(original, label, args, fg, bg, sigma, open_fp, open_ext,
                  close_fp, close_ext, roi, shape, largest):
    mask = original == label
    # 1. Connected component analysis
    mask = filter_class_components(mask, fg, args, largest)
    if not mask.any():
        return None
    # 2. Hole filling
    if not args.no_fill:
        mask = fill_holes(mask, bg, args.max_hole_size)
    # 3. Gaussian smoothing of the binary class mask, never of label IDs.
    if args.sigma > 0:
        smooth = ndi.gaussian_filter(mask, sigma=sigma, output=np.float32,
                                     mode='nearest', truncate=4.0)
        mask = smooth >= args.threshold
        # Quantized confidence, 1..254. Zero means unassigned, 255 means
        # an original voxel retained by its own class.
        smooth *= 253.0
        np.rint(smooth, out=smooth)
        smooth += 1.0
        confidence = smooth.astype(np.uint8)
        del smooth
    else:
        confidence = mask.astype(np.uint8)
        confidence *= 253
        confidence += 1
    # 4. Opening / closing in 3D.
    mask = morphology(mask, ndi.binary_opening, open_fp, open_ext, roi, shape)
    mask = morphology(mask, ndi.binary_closing, close_fp, close_ext, roi, shape)
    # Opening can split components; optionally repeat the CCA afterwards.
    if args.final_components:
        mask = filter_class_components(mask, fg, args, largest)
    if not mask.any():
        return None
    # Zero denotes voxels not claimed by this class. Store only one byte per
    # ROI voxel; no separate mask or full-volume probability tensor is needed.
    confidence[original == label] = 255
    confidence[~mask] = 0
    return confidence


def fsync_dir(path):
    # Persist rename/directory entries on POSIX filesystems that support it.
    if os.name == 'posix':
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_save(path, writer):
    tmp = path.with_name(path.name + '.tmp')
    try:
        with open(tmp, 'wb') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def prepare_checkpoint(source, dest, args):
    if args.no_checkpoint:
        return None
    # The source identity and all options affecting the class result must match.
    keys = ('min_size', 'largest_only', 'largest_labels', 'connectivity',
            'no_fill', 'max_hole_size', 'sigma', 'threshold', 'opening',
            'closing', 'spacing', 'final_components', 'keep_top_k',
            'min_relative_size', 'post_merge_components')
    stat = source.stat()
    signature = dict(version=2, source=str(source.resolve()), size=stat.st_size,
                     mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns,
                     parameters={k: getattr(args, k) for k in keys})
    signature = json.loads(json.dumps(signature, sort_keys=True))
    key = hashlib.sha256(dest.name.encode()).hexdigest()[:24]
    root = dest.parent / '.checkpoints' / key
    manifest = root / 'manifest.json'
    try:
        previous = json.loads(manifest.read_text())
    except (OSError, ValueError):
        previous = None
    if args.restart or previous != signature:
        if root.exists():
            shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        atomic_save(manifest, lambda f: f.write(json.dumps(signature).encode()))
    return root


def trim_memory():
    """Best-effort release of free allocator pages on glibc/Linux."""
    if not sys.platform.startswith('linux'):
        return
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError):
        return
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    trim(0)


def postprocess(volume, args, temp, checkpoint):
    if volume.ndim != 3 or volume.dtype.kind not in 'bui':
        raise ValueError(f'Expected a 3D integer label volume, got {volume.shape}, {volume.dtype}')
    if any(n == 0 for n in volume.shape):
        raise ValueError('Empty volume')
    spacing = tuple(args.spacing)
    sigma = tuple(args.sigma / s for s in spacing)
    open_fp, open_ext = ellipsoid(args.opening, spacing)
    close_fp, close_ext = ellipsoid(args.closing, spacing)
    # Account for the finite Gaussian kernel and both morphological passes.
    halo = tuple(int(4 * s + 0.5) + 2 * (a + b) + 1
                 for s, a, b in zip(sigma, open_ext, close_ext))
    fg = ndi.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[args.connectivity])
    bg = ndi.generate_binary_structure(3, 3 if args.connectivity == 6 else 1)
    boxes = label_boxes(volume)
    out = alloc(volume.shape, volume.dtype, temp, 'labels.bin', args.disk_backed)
    best = alloc(volume.shape, np.uint8, temp, 'scores.bin', args.disk_backed)
    largest_labels = set(args.largest_labels or [])
    show_classes = args.workers == 1 and not args.no_progress
    class_iter = tqdm(boxes, desc=args.current_file, unit="class",
                      position=1, leave=False, disable=not show_classes,
                      mininterval=0.5, dynamic_ncols=True)
    for index, (label, box) in enumerate(class_iter, 1):
        roi = padded_box(box, volume.shape, halo)
        original = volume[roi]
        largest = args.largest_only or label in largest_labels
        saved = checkpoint / f'{label}.npy' if checkpoint is not None else None
        resumed = False
        confidence = None
        if saved is not None and saved.exists():
            data = None
            try:
                data = np.load(saved, mmap_mode='r', allow_pickle=False)
                if data.dtype != np.uint8 or data.shape not in (original.shape, (0,)):
                    raise ValueError('Invalid checkpoint shape or dtype')
                confidence = data if data.size else None
                resumed = True
            except (OSError, ValueError, EOFError):
                saved.unlink(missing_ok=True)
            finally:
                del data
        if not resumed:
            confidence = compute_class(original, label, args, fg, bg, sigma,
                                       open_fp, open_ext, close_fp, close_ext,
                                       roi, volume.shape, largest)
            if saved is not None:
                data = confidence if confidence is not None else np.empty(0, dtype=np.uint8)
                atomic_save(saved, lambda f: np.save(f, data, allow_pickle=False))
                del data
        if show_classes:
            class_iter.set_postfix_str(f'label {label}: {"resumed" if resumed else "processed"}', refresh=False)
        elif args.no_progress or not sys.stderr.isatty():
            print(f'  [{index}/{len(boxes)}] {args.current_file}: label {label} '
                  f'{"resumed" if resumed else "processed"}', flush=True)
        # Drop the input view even when the class was completely removed.
        del original
        if confidence is not None:
            # Rebuild global output from immutable per-class results. If interrupted
            # during merge, replaying this merge is safe and deterministic.
            best_roi = best[roi]
            update = confidence > best_roi
            out_roi = out[roi]
            out_roi[update] = label
            # Avoid the temporary packed array created by confidence[update].
            np.copyto(best_roi, confidence, where=update)
            del update, best_roi, out_roi
        del confidence
        if args.trim_memory:
            trim_memory()
    # No ROI view may keep the global score buffer alive after this point.
    del best
    if args.trim_memory:
        trim_memory()
    if args.post_merge_components:
        # Conflicts can split objects. Filter the actual final label map,
        # independently per label. Removed voxels become background; no new
        # overlap is possible. Reuse the original padded ROIs (all writes
        # for each label were restricted to these ROIs in the merge above).
        print(f'  {args.current_file}: post-merge component cleanup', flush=True)
        for label, box in boxes:
            roi = padded_box(box, volume.shape, halo)
            out_roi = out[roi]
            mask = out_roi == label
            largest = args.largest_only or label in largest_labels
            kept = filter_class_components(mask, fg, args, largest)
            # Recompute membership from out_roi: the filter may mutate mask.
            out_roi[(out_roi == label) & ~kept] = 0
            del mask, kept, out_roi
            if args.trim_memory:
                trim_memory()
    if isinstance(out, np.memmap):
        out.flush()
    return out, len(boxes)


def read_info(path):
    """Read layout and selected calibration fields, not old label metadata."""
    kwargs = {}
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        if len(series.shape) != 3 or series.axes not in ('ZYX', 'QYX', 'IYX'):
            raise ValueError(f'Expected one ZYX stack; found {series.shape}, axes={series.axes}. '
                             'Export the segmentation as a single 3D label stack first.')
        page = tif.pages[0]
        xres, yres = page.tags.get('XResolution'), page.tags.get('YResolution')
        if xres is not None and yres is not None:
            kwargs['resolution'] = (xres.value, yres.value)
            unit = page.tags.get('ResolutionUnit')
            if unit is not None:
                kwargs['resolutionunit'] = unit.value
        metadata = {'axes': 'ZYX'}
        if tif.is_ome and tif.ome_metadata:
            root = ET.fromstring(tif.ome_metadata)
            pixels = root.find('.//{*}Pixels')
            if pixels is not None:
                for axis in 'XYZ':
                    key = 'PhysicalSize' + axis
                    if key in pixels.attrib:
                        metadata[key] = float(pixels.attrib[key])
                    if key + 'Unit' in pixels.attrib:
                        metadata[key + 'Unit'] = pixels.attrib[key + 'Unit']
            kwargs['ome'] = True
        elif tif.is_imagej:
            ij = tif.imagej_metadata or {}
            for key in ('spacing', 'unit'):
                if key in ij:
                    metadata[key] = ij[key]
            # ImageJ hyperstack TIFF supports a limited set of dtypes and sizes.
            if (series.dtype in (np.dtype('uint8'), np.dtype('uint16'), np.dtype('int16'))
                    and math.prod(series.shape) * series.dtype.itemsize < 2**32 - 2**25):
                kwargs['imagej'] = True
        kwargs['metadata'] = metadata
    return kwargs


def process_file(source, dest, args):
    meta = read_info(source)
    args.current_file = str(source.relative_to(args.input_dir))
    dest.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = prepare_checkpoint(source, dest, args)
    with tempfile.TemporaryDirectory(prefix='seg3d_', dir=args.temp_dir) as temp:
        try:
            volume = tifffile.memmap(source, mode='r', series=0)
        except (ValueError, OSError, TypeError):
            volume = tifffile.imread(source, series=0,
                                     out=str(Path(temp) / 'input.bin') if args.disk_backed else None)
        out, nclasses = postprocess(volume, args, temp, checkpoint)
        # The output is independent of the input; release it before TIFF encoding.
        del volume
        if args.trim_memory:
            trim_memory()
        big = out.nbytes >= 2**32 - 2**25
        tmp_output = dest.with_name('.' + dest.name + '.postprocess.tmp')
        try:
            tifffile.imwrite(tmp_output, out, bigtiff=big,
                             compression=None if args.compression == 'none' else 'zlib',
                             photometric='minisblack', **meta)
            with open(tmp_output, 'rb') as f:
                os.fsync(f.fileno())
            os.replace(tmp_output, dest)
            fsync_dir(dest.parent)
        finally:
            if os.path.exists(tmp_output):
                os.unlink(tmp_output)
        del out
    if checkpoint is not None:
        shutil.rmtree(checkpoint)
    return f'{args.current_file}: {nclasses} classes processed'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('input_dir', type=Path)
    p.add_argument('output_dir', type=Path, nargs='?',
                   help='Output directory (default: sibling of input with _post suffix)')
    p.add_argument('--min-size', type=int, default=32, help='Minimum component volume in voxels (0 disables)')
    p.add_argument('--keep-top-k', type=int, default=0,
                   help='Keep at most K largest components per class; 0 disables')
    p.add_argument('--min-relative-size', type=float, default=0.0,
                   help='Minimum fraction of the largest component of each class (0 to 1; 0 disables)')
    p.add_argument('--largest-only', action='store_true', help='Keep at most one component per class')
    p.add_argument('--largest-labels', type=int, nargs='+', help='Keep at most one component for these IDs only')
    p.add_argument('--connectivity', type=int, choices=(6, 18, 26), default=26)
    p.add_argument('--no-fill', action='store_true', help='Disable hole filling')
    p.add_argument('--max-hole-size', type=int, default=0, help='Max cavity size in voxels; 0 fills all enclosed cavities')
    p.add_argument('--sigma', type=float, default=0.8, help='Gaussian standard deviation; 0 disables')
    p.add_argument('--threshold', type=float, default=0.5, help='Threshold for the smoothed binary mask')
    p.add_argument('--opening', type=float, default=1.0, help='Opening radius; 0 disables')
    p.add_argument('--closing', type=float, default=1.0, help='Closing radius; 0 disables')
    p.add_argument('--spacing', type=float, nargs=3, metavar=('Z', 'Y', 'X'), default=(1., 1., 1.),
                   help='Voxel spacing in Z Y X; sigma and radii use the same unit')
    p.add_argument('--final-components', action='store_true', help='Repeat CCA after morphology, before conflict resolution')
    p.add_argument('--post-merge-components', action='store_true',
                   help='Repeat CCA on final labels after multiclass conflict resolution')
    p.add_argument('--workers', type=int, default=1, help='Number of TIFFs processed simultaneously')
    p.add_argument('--trim-memory', action='store_true',
                   help='Try to return unused allocator pages to Linux after each class (glibc)')
    p.add_argument('--disk-backed', action='store_true', help='Store global arrays on disk to reduce peak RAM')
    p.add_argument('--temp-dir', type=Path, help='Directory for temporary arrays (prefer a fast SSD)')
    p.add_argument('--compression', choices=('none', 'zlib'), default='none')
    p.add_argument('--overwrite', action='store_true', help='Reprocess already exported TIFFs')
    p.add_argument('--restart', action='store_true', help='Discard partial class checkpoints for TIFFs being processed')
    p.add_argument('--no-progress', action='store_true', help='Disable tqdm bars (keep text logs)')
    p.add_argument('--no-checkpoint', action='store_true', help='Disable per-class checkpoint writes and resume')
    a = p.parse_args()
    if not a.input_dir.is_dir():
        p.error('Input directory does not exist')
    if a.output_dir is None:
        input_path = Path(os.path.abspath(a.input_dir))
        if not input_path.name:
            p.error('Specify an output directory explicitly for a filesystem root')
        a.output_dir = input_path.with_name(input_path.name + '_post')
    a.input_dir = a.input_dir.resolve()
    a.output_dir = a.output_dir.resolve()
    if (a.input_dir == a.output_dir or a.input_dir in a.output_dir.parents
            or a.output_dir in a.input_dir.parents):
        p.error('Input and output must be separate, non-nested directories')
    if a.min_size < 0 or a.max_hole_size < 0 or a.workers < 1:
        p.error('Sizes must be nonnegative and workers must be positive')
    if a.keep_top_k < 0:
        p.error('keep-top-k must be nonnegative (0 disables)')
    if not math.isfinite(a.min_relative_size) or not 0 <= a.min_relative_size <= 1:
        p.error('min-relative-size must be in [0, 1]')
    if not all(math.isfinite(x) and x >= 0 for x in (a.sigma, a.opening, a.closing)):
        p.error('Sigma and radii must be finite and nonnegative')
    if not all(math.isfinite(x) and x > 0 for x in a.spacing):
        p.error('Spacing must be finite and strictly positive')
    if not 0 < a.threshold <= 1:
        p.error('Threshold must be in (0, 1]')
    return a


def completed_jobs(tasks, args):
    """Recycle worker processes so allocator memory cannot accumulate across TIFFs.

    Python 3.11+ supports one task per worker directly. On older Python versions,
    use short-lived pools in bounded batches instead (all workers exit per batch).
    Even workers=1 uses a child process to release its memory after processing.
    """
    if not tasks:
        return
    if sys.version_info >= (3, 11):
        with futures.ProcessPoolExecutor(
                max_workers=min(args.workers, len(tasks)), max_tasks_per_child=1) as pool:
            jobs = {pool.submit(process_file, source, dest, args): source
                    for source, dest in tasks}
            for job in futures.as_completed(jobs):
                yield jobs.pop(job), job
    else:
        print('Python < 3.11: recycling workers after each batch of TIFFs.', flush=True)
        for start in range(0, len(tasks), args.workers):
            batch = tasks[start:start + args.workers]
            with futures.ProcessPoolExecutor(max_workers=len(batch)) as pool:
                jobs = {pool.submit(process_file, source, dest, args): source
                        for source, dest in batch}
                for job in futures.as_completed(jobs):
                    yield jobs.pop(job), job


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Input:  {args.input_dir.resolve()}\nOutput: {args.output_dir.resolve()}', flush=True)
    if args.temp_dir:
        args.temp_dir.mkdir(parents=True, exist_ok=True)
    # Preserve paths relative to the input root: identical basenames in
    # different species or prediction folders are independent tasks.
    files = []
    for root, dirs, names in os.walk(args.input_dir, followlinks=False):
        # Prune hidden directories before descending into them.
        dirs[:] = [name for name in dirs if not name.startswith('.')]
        for name in names:
            if name.startswith('.') or Path(name).suffix.lower() not in ('.tif', '.tiff'):
                continue
            source = Path(root) / name
            if source.is_file():
                files.append(source)
    files.sort()
    if not files:
        print('No TIFFs found.'); return 1
    tasks = []
    for source in files:
        dest = args.output_dir / source.relative_to(args.input_dir)
        resolved_dest = dest.resolve()
        if args.output_dir not in resolved_dest.parents or dest.is_symlink():
            raise ValueError(f'Unsafe output path: {dest}')
        if args.overwrite or not dest.exists():
            tasks.append((source, dest))
    print(f'{len(tasks)} TIFF(s) to process, {len(files)-len(tasks)} skipped.', flush=True)
    errors = 0
    with tqdm(total=len(files), initial=len(files)-len(tasks), desc='TIFFs',
              unit='image', position=0, dynamic_ncols=True,
              mininterval=0.5 if sys.stderr.isatty() else 10.0,
              disable=args.no_progress) as progress:
        for i, (source, job) in enumerate(completed_jobs(tasks, args), 1):
            try:
                tqdm.write(f'[{i}/{len(tasks)}] {job.result()}')
            except Exception as exc:
                errors += 1
                tqdm.write(f'[{i}/{len(tasks)}] ERROR {source.relative_to(args.input_dir)}: {exc}')
            finally:
                progress.set_postfix(failed=errors, refresh=False)
                progress.update(1)
    print(f'Finished: {len(tasks)-errors} processed, {errors} failed.', flush=True)
    return int(errors > 0)


if __name__ == '__main__':
    raise SystemExit(main())
