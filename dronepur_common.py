from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

# Leaf tasks in the reported Drone-PUR choice subset (not parent task groups).
CHOICE_SUBSET_COUNTS = {"MIG": 990, "MMR-VG": 1211, "MVR-R": 424, "CJ": 2512, "VG": 1361}
TASKS = tuple(CHOICE_SUBSET_COUNTS)
DEPTH_IMAGE_COUNTS = {
    "PSJ": 1, "MVR-R": 2, "VG": 1, "MVR-VG": 2,
    "OC": 1, "OR": 1, "MIG": 4, "CJ": 1, "SI": 1, "CR": 1,
    "MMR-OC": 2, "MMR-VG": 2, "MMR-R": 2,
}


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def official_modules():
    try:
        from drone_pur import backends, data, evaluate
    except ImportError as exc:
        raise ImportError("Install the official Drone-PUR package in this Python environment with pip install --no-deps -e /path/to/Drone-PUR") from exc
    return backends, data, evaluate


def collect_images(root, tasks):
    _, data, _ = official_modules()
    root = Path(root).resolve()
    images, counts, ids = {}, {}, set()
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(DEPTH_IMAGE_COUNTS):
        raise ValueError(f"Supported depth extraction tasks: {', '.join(DEPTH_IMAGE_COUNTS)}")
    for task in tasks:
        rows = data.load_annotations(root, task)
        counts[task] = len(rows)
        for row in rows:
            sid = row["question_id"]
            if sid in ids:
                raise ValueError(f"Duplicate annotation ID: {sid}")
            ids.add(sid)
            paths = data.model_image_paths(root, row, require_templates=False)
            if len(paths) != DEPTH_IMAGE_COUNTS[task]:
                raise ValueError(f"Unexpected image count: {sid}")
            for path in paths:
                path = Path(path).resolve()
                relative = path.relative_to(root)
                if relative.parts[0] != "images" or not path.is_file():
                    raise ValueError(f"Missing or non-image benchmark path: {path}")
                images[relative.as_posix()] = path
    return dict(sorted(images.items())), counts


def cache_path(depth_root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] != "images":
        raise ValueError(f"Expected a benchmark-relative image path: {relative}")
    root = Path(depth_root).resolve()
    target = (root / relative.with_suffix(".npz")).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Depth path escapes its cache root")
    return target


def validate_depth(path, rgb_path, rgb_sha256=None, config=None):
    import numpy as np
    from PIL import Image

    with Image.open(rgb_path) as image:
        width, height = image.size
    with np.load(path, allow_pickle=False) as archive:
        depth = archive["depth"]
        if depth.shape != (height, width) or not np.any(np.isfinite(depth) & (depth > 0) & (depth < 65000.)):
            raise ValueError(f"Invalid or unaligned DA3 depth: {path}")
        if rgb_sha256 is not None and str(archive["source_sha256"].item()) != rgb_sha256:
            raise ValueError(f"Cached depth does not match the RGB image: {path}")
        if config is not None and json.loads(str(archive["cache_config"].item())) != config:
            raise ValueError(f"Cached depth extraction settings differ: {path}")
    return [width, height]


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".dronepur-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
