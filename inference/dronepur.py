"""Qwen3-VL DRoPE transfer on Drone-PUR's five choice tasks."""
import json
from pathlib import Path

from dronepur_common import DEPTH_IMAGE_COUNTS, TASKS, cache_path, file_digest, official_modules
from drope import rotary


def map_depths(args, samples, data, manifest):
    """Pair each official visual input (including MIG templates) with its original depth."""
    depths = {}
    root = args.data_root.resolve()
    for task, rows in samples.items():
        for row in rows:
            originals = data.model_image_paths(root, row, require_templates=False)
            inputs = data.model_image_paths(root, row, args.prepared_dir)
            if len(inputs) != DEPTH_IMAGE_COUNTS[task] or len(originals) != len(inputs):
                raise ValueError(f"Unexpected image count for {task}: {row['question_id']}")
            for original, actual in zip(originals, inputs, strict=True):
                relative = Path(original).resolve().relative_to(root).as_posix()
                depth = cache_path(args.depth_root, relative)
                if relative not in manifest['images'] or not depth.is_file():
                    raise FileNotFoundError(f'Missing DA3 cache entry for {relative}')
                key = Path(actual).resolve()
                if depths.setdefault(key, depth) != depth:
                    raise ValueError(f'Conflicting original images for {key}')
    return depths


def backend_class(qwen_backend, depths, config):
    class DRoPEBackend(qwen_backend):
        def __init__(self, args):
            super().__init__(args)
            if self.model_type != 'qwen3_vl':
                raise ValueError('This Drone-PUR entry requires Qwen3-VL')
            self.vision = rotary.attach_visual_depth_rope(self.model, config, args.model)

        def infer(self, paths, prompt, max_new_tokens):
            ordered = [depths[Path(path).resolve()] for path in paths]
            before = getattr(self.vision, '_depthmind_injection_count', 0)

            def inject(vision, args, kwargs):
                grids = kwargs.get('grid_thw', args[1] if len(args) > 1 else None)
                vision._pending_depth_rope_bins = rotary.ordered_depth_bins(ordered, grids, config)

            hook = self.vision.register_forward_pre_hook(inject, with_kwargs=True)
            try:
                response, info = super().infer(paths, prompt, max_new_tokens)
                if getattr(self.vision, '_depthmind_injection_count', 0) <= before:
                    raise RuntimeError('Qwen3-VL did not apply visual DRoPE')
                info.update(method='drope', depth_paths=list(map(str, ordered)),
                            depth_rope_dim=int(config['depth_rope_dim']))
                return response, info
            finally:
                hook.remove()
                self.vision._pending_depth_rope_bins = None
                rotary._load_and_bin_depth.cache_clear()

    return DRoPEBackend


def main(argv=None):
    backends, data, official = official_modules()
    parser = official.parser()
    parser.description = __doc__
    parser.add_argument('--depth-root', type=Path, required=True)
    parser.set_defaults(tasks=list(TASKS), max_pixels=1003520, device_map='cuda:0')
    args = parser.parse_args(argv)
    if args.backend != 'qwen' or not args.base_model or args.mode != 'choice' or args.text_only:
        parser.error('Use --base-model QWEN3_VL --model DROPE_ADAPTER with Qwen choice image inputs')
    if set(args.tasks) - set(TASKS) or args.max_new_tokens is not None:
        parser.error(f'Use the official token limits and tasks from {TASKS}')
    if any(x is not None and x <= 0 for x in (args.sample_every, args.max_samples, args.max_pixels,
                                             args.save_every, args.max_consecutive_errors)):
        parser.error('Sampling, pixel and save/error limits must be positive')
    if args.output.resolve() == args.depth_root.resolve():
        parser.error('Use separate --depth-root and --output directories')
    manifest_path = args.depth_root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not manifest.get('complete'):
        raise ValueError('Incomplete DA3 cache')
    config = rotary.read_depth_config(args.model)
    samples, _ = official.load_samples(args)
    depths = map_depths(args, samples, data, manifest)
    provenance = dict(config=config, state_sha256=file_digest(Path(args.model) / 'uav_depth_rope.pt'),
                      depth_root=str(args.depth_root.resolve()), manifest_sha256=file_digest(manifest_path),
                      wrapper_sha256=file_digest(__file__), rotary_sha256=file_digest(rotary.__file__))
    original_identity = official.identity

    def identity_with_depth(*values, **kwargs):
        return dict(original_identity(*values, **kwargs), depthmind_drope=provenance)

    # Upstream exposes a backend factory but no extension point for resume metadata.
    official.identity = identity_with_depth
    try:
        return official.run(args, backend_factory=backend_class(backends.QwenBackend, depths, config))
    finally:
        official.identity = original_identity


if __name__ == '__main__':
    raise SystemExit(main())
