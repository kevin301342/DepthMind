"""Cache independent DA3 predictions on the original Drone-PUR choice images."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from dronepur_common import (TASKS, cache_path, collect_images, file_digest,
                             validate_depth, write_json_atomic)
from external_tools.depth.extract import DepthPredictor


def save_depth(path, arrays, relative, source_sha, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays, source_relative=relative,
                                source_sha256=source_sha, cache_config=json.dumps(config, sort_keys=True))
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--depth-root', type=Path, required=True)
    parser.add_argument('--da3-model', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    args = parser.parse_args(argv)
    root, cache = args.data_root.resolve(), args.depth_root.resolve()
    if cache == root or any(cache.is_relative_to(root / name) for name in ('images', 'annotations', 'metadata')):
        parser.error('Keep the DA3 cache separate from benchmark assets')
    images, counts = collect_images(root, args.tasks)
    if len({cache_path(cache, name) for name in images}) != len(images):
        raise ValueError('Different original images map to the same DA3 cache path')
    weights = Path(args.da3_model)
    config = dict(da3_model=str(weights.resolve()) if weights.is_dir() else args.da3_model,
                  process_res=504, process_res_method='upper_bound_resize', depth_format='raw_original_resolution')
    manifest = cache / 'manifest.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding='utf-8'))
        if previous.get('config') != config or previous.get('tasks') != counts:
            raise ValueError('Different extraction settings or tasks; use a new --depth-root')
    predictor = None
    entries = {}
    for index, (relative, rgb) in enumerate(images.items(), 1):
        path = cache_path(cache, relative)
        source_sha = file_digest(rgb)
        if not path.exists():
            if predictor is None:
                predictor = DepthPredictor('da3', args.da3_model, args.device, process_res=config['process_res'])
            save_depth(path, predictor(rgb, dataset='dronepur'), relative, source_sha, config)
        size = validate_depth(path, rgb, source_sha, config)
        entries[relative] = dict(image_size=size, rgb_sha256=source_sha, depth_sha256=file_digest(path))
        if index % 100 == 0 or index == len(images):
            print(f'DA3: {index}/{len(images)} original images', flush=True)
    write_json_atomic(manifest, dict(complete=True, config=config, tasks=counts, images=entries))


if __name__ == '__main__':
    main()
