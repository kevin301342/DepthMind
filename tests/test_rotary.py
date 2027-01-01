"""Tensor-only checks; no checkpoint, Transformers model or GPU required."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Install a model extra for rotary tests')
class RotaryTests(unittest.TestCase):
    def test_depth_bin_order_matches_spatial_merge(self):
        import torch
        from drope.rotary import build_depth_rope_bins_for_grid, _load_and_bin_depth
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'depth.npy'
            np.save(path,np.arange(1,17,dtype=np.float32).reshape(4,4))
            inverse = _load_and_bin_depth(str(path),65000.,1.,95.,'inverse')
            pixel = np.clip(np.floor(inverse*64),0,63).astype(int)
            expected = pixel.reshape(2,2,2,2).transpose(0,2,1,3).reshape(-1)
            result = build_depth_rope_bins_for_grid(str(path),torch.tensor([1,4,4]),64,65000.,1.,95.)
            np.testing.assert_array_equal(result.numpy(),expected)
            _load_and_bin_depth.cache_clear()

    def test_balanced_replacement_and_passthrough(self):
        import torch
        from drope.rotary import DepthRopeState, _make_patched_rot_pos_emb, make_qwen35_rotary_forward
        state = DepthRopeState(8,8,init_scale=1.)
        bins = torch.tensor([1,3])
        table = state.get_freqs(bins)
        visual = SimpleNamespace(_pending_depth_rope_bins=bins)
        vanilla = torch.ones(2,12)
        patched = _make_patched_rot_pos_emb(lambda grid: vanilla,state)
        out = patched(visual,None)
        torch.testing.assert_close(out[:,4:6],table[:,:2])
        torch.testing.assert_close(out[:,10:12],table[:,2:])
        torch.testing.assert_close(out[:,:4],vanilla[:,:4])
        visual._pending_depth_rope_bins = None
        self.assertIs(patched(visual,None),vanilla)
        rotary = SimpleNamespace(_pending_depth_rope_bins=bins,inv_freq=torch.ones(6),attention_scaling=1.,
                                 recomposition_frequencies=lambda tensor:tensor)
        patch = make_qwen35_rotary_forward(lambda x,ids:(None,None),state)
        cos,sin = patch(rotary,torch.zeros(2,1),torch.zeros(2,2))
        torch.testing.assert_close(cos[:,0,-2:],table[:,:2].cos())
        torch.testing.assert_close(sin[:,1,-2:],table[:,2:].sin())
        self.assertEqual(rotary._depthmind_injection_count,1)
        rotary._pending_depth_rope_bins = None
        self.assertEqual(patch(rotary,None,None),(None,None))
