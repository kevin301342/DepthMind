"""Synthetic image and tensor tests; no model weights or benchmark inputs."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from dronepur_common import cache_path, write_json_atomic


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Install a model extra for DRoPE tests')
class DronePurTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / 'depth'
        (self.root / 'images').mkdir()
        self.images = [f'images/{i}.png' for i in (3, 1, 4, 2)]
        for name in self.images:
            Image.new('RGB', (8, 4)).save(self.root / name)

    @unittest.skipUnless(importlib.util.find_spec('drone_pur'), 'Install Drone-PUR for template tests')
    def test_official_mig_template_uses_original_depth_and_resumes(self):
        from drone_pur import data
        from external_tools.depth import dronepur
        from inference.dronepur import map_depths

        box = [0.1, 0.2, 0.6, 0.8]
        row = dict(question_id='example', task='MIG', template=dict(box=box),
                   images=[dict(path=name) for name in self.images])
        prepared = self.root / 'prepared_images'
        write_json_atomic(self.root / 'metadata/template_config.json', {'MIG': dict(image_index=1)})
        record = dict(path='boxed.png', source_path=self.images[0], draw_config=dict(image_index=1, box=box))
        write_json_atomic(prepared / 'templates.json', dict(records={'MIG/example': record}))
        Image.new('RGB', (8, 4), 'red').save(prepared / 'boxed.png')
        argv = ['--data-root', str(self.root), '--depth-root', str(self.cache),
                '--tasks', 'MIG', '--da3-model', 'stub']
        with patch.object(data, 'load_annotations', return_value=[row]), patch.object(dronepur, 'DepthPredictor') as model:
            model.return_value.return_value = dict(depth=np.ones((4, 8)), intrinsics=np.eye(3))
            dronepur.main(argv)
            self.assertEqual({call.args[0] for call in model.return_value.call_args_list},
                             {self.root / name for name in self.images})
            dronepur.main(argv)
            model.assert_called_once()
            self.assertEqual(model.return_value.call_count, 4)
        args = SimpleNamespace(data_root=self.root, depth_root=self.cache, prepared_dir=None)
        manifest = json.loads((self.cache / 'manifest.json').read_text())
        depths = map_depths(args, {'MIG': [row]}, data, manifest)
        inputs = data.model_image_paths(self.root, row)
        self.assertEqual(Path(inputs[0]), prepared / 'boxed.png')
        self.assertEqual([depths[Path(p)] for p in inputs], [cache_path(self.cache, n) for n in self.images])
        depths[Path(inputs[0])].unlink()
        with self.assertRaises(FileNotFoundError):
            map_depths(args, {'MIG': [row]}, data, manifest)

    def test_per_image_bins_and_legacy_defaults(self):
        import torch
        from drope import rotary

        self.addCleanup(rotary._load_and_bin_depth.cache_clear)
        paths = [self.root / f'{i}.npy' for i in range(4)]
        grids = torch.tensor([[1, 2, 4], [1, 4, 2], [1, 2, 2], [1, 4, 4]])
        for i, path in enumerate(paths):
            np.save(path, np.roll(np.arange(1, 17).reshape(4, 4), i, axis=1) * (i + 1))
        legacy = dict(depth_num_bins=128)
        expected = [rotary.build_depth_rope_bins_for_grid(str(p), g, 128, 65000., 1., 95., 'inverse')
                    for p, g in zip(paths, grids)]
        for n in (1, 2, 4):
            torch.testing.assert_close(rotary.ordered_depth_bins(paths[:n], grids[:n], legacy), torch.cat(expected[:n]))
        custom = dict(legacy, depth_norm_mode='linear', depth_lower_percentile=10.,
                      depth_upper_percentile=80., invalid_depth_threshold=12.)
        actual = rotary.ordered_depth_bins(paths[:1], grids[:1], custom)
        torch.testing.assert_close(actual, rotary.build_depth_rope_bins_for_grid(str(paths[0]), grids[0], 128, 12., 10., 80., 'linear'))
        self.assertFalse(torch.equal(actual, expected[0]))
        with self.assertRaises(ValueError):
            rotary.ordered_depth_bins(paths[:1], grids, legacy)

    def test_backend_preserves_inputs_and_cleans_hook(self):
        import torch
        from drope import rotary
        from inference.dronepur import backend_class

        config = dict(depth_num_bins=8, depth_rope_dim=8)
        depths = {self.root / name: cache_path(self.cache, name) for name in self.images[:2]}
        for i, path in enumerate(depths.values()):
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, depth=np.roll(np.arange(1, 9).reshape(2, 4), i, axis=1))
        grids = torch.tensor([[1, 2, 4], [1, 2, 4]])
        state = rotary.DepthRopeState(8, 8, init_scale=1.)
        rotate = rotary._make_patched_rot_pos_emb(lambda g: torch.zeros(16, 12), state)

        class Vision(torch.nn.Module):
            def forward(self, grid_thw):
                self.bins = self._pending_depth_rope_bins.clone()
                return rotate(self, grid_thw)

        class Parent:
            def __init__(self, args):
                self.model_type, self.model = 'qwen3_vl', None

            def infer(self, paths, prompt, max_new_tokens):
                self.received = paths, prompt, max_new_tokens
                self.vision(grid_thw=grids)
                return 'A', {}

        vision = Vision()
        with patch.object(rotary, 'attach_visual_depth_rope', return_value=vision):
            backend = backend_class(Parent, depths, config)(SimpleNamespace(model='stub'))
        paths = list(reversed(depths))
        ordered = [depths[p] for p in paths]
        expected = rotary.ordered_depth_bins(ordered, grids, config)
        text, info = backend.infer(paths, 'official prompt', 50)
        self.assertEqual(backend.received, (paths, 'official prompt', 50))
        self.assertEqual((text, info['depth_paths']), ('A', list(map(str, ordered))))
        torch.testing.assert_close(vision.bins, expected)
        self.assertIsNone(vision._pending_depth_rope_bins)
        with self.assertRaises(ValueError):
            backend.infer(paths[:1], 'wrong grid count', 50)
        self.assertFalse(vision._forward_pre_hooks)
        self.assertIsNone(vision._pending_depth_rope_bins)
        self.assertEqual(rotary._load_and_bin_depth.cache_info().currsize, 0)
