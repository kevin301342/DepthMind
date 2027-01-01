"""Predict DRoPE depth or metric camera-Z and intrinsics from RGB alone."""
import json

import numpy as np
from PIL import Image


def metric_arrays(depth, intrinsics, size, backend):
    w, h = size
    z = np.asarray(depth, dtype=np.float32).squeeze()
    k = np.asarray(intrinsics, dtype=np.float32).reshape(3, 3).copy()
    if z.shape != (h, w):
        raise ValueError('Expected original-resolution metric depth; check the upstream model API')
    if backend == 'moge2':
        k[0] *= w
        k[1] *= h
    elif backend != 'unidepth':
        raise ValueError('Unknown metric depth backend')
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError('Invalid predicted pixel intrinsics')
    valid = np.isfinite(z) & (z > 0)
    if not valid.any():
        raise ValueError('No valid predicted depth pixels')
    return dict(depth=np.where(valid, z, 0), intrinsics=k, valid_mask=valid.astype(np.uint8), backend=backend,
                cache_config=json.dumps(dict(uses_gt=False, depth_kind='camera_z', depth_unit='m', K_unit='pixel')))


class DepthPredictor:
    def __init__(self, backend, weights, device, process_res=504, resolution_level=9, fp16=False):
        import torch
        self.backend, self.device = backend, torch.device(device)
        self.process_res, self.resolution, self.fp16 = process_res, resolution_level, fp16 and self.device.type == 'cuda'
        if backend == 'da3':
            from depth_anything_3.api import DepthAnything3
            self.model = DepthAnything3.from_pretrained(weights)
        elif backend == 'moge2':
            from moge.model.v2 import MoGeModel
            self.model = MoGeModel.from_pretrained(weights)
        elif backend == 'unidepth':
            from unidepth.models import UniDepthV2
            self.model = UniDepthV2.from_pretrained(weights)
            self.model.interpolation_mode = 'bilinear'
            self.model.resolution_level = resolution_level
        else:
            raise ValueError('Unknown depth backend')
        self.model.to(self.device).eval()
        if self.fp16 and backend == 'moge2':
            self.model.half()

    def __call__(self, path, *, dataset='open3dvqa'):
        import torch
        with torch.inference_mode():
            if self.backend == 'da3':
                if dataset in ('uavscenes', 'dronepur'):
                    with Image.open(path) as image:
                        source = image.convert('RGB')
                    original_size = source.size
                elif dataset == 'open3dvqa':
                    source = str(path)
                    original_size = None
                else:
                    raise ValueError('Unknown DA3 dataset')
                pred = self.model.inference([source], process_res=self.process_res, process_res_method='upper_bound_resize')
                z = np.asarray(pred.depth[0], dtype=np.float32)
                if z.ndim != 2 or not (np.isfinite(z) & (z > 0)).any():
                    raise ValueError('Invalid native DA3 depth')
                native_h, native_w = z.shape
                if original_size is not None:
                    z = np.asarray(Image.fromarray(z).resize(original_size, Image.Resampling.BILINEAR), dtype=np.float32)
                if dataset == 'dronepur':
                    k = np.asarray(pred.intrinsics[0], dtype=np.float32).reshape(3, 3).copy()
                    k[0] *= original_size[0] / native_w
                    k[1] *= original_size[1] / native_h
                    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
                        raise ValueError('Invalid DA3 pixel intrinsics')
                    return dict(depth=z, intrinsics=k)
                return dict(depth=z)
            with Image.open(path) as image:
                tensor = torch.from_numpy(np.array(image.convert('RGB'))).permute(2, 0, 1).to(self.device)
                size = image.size
            if self.backend == 'moge2':
                pred = self.model.infer(tensor.float() / 255., resolution_level=self.resolution, num_tokens=None, use_fp16=self.fp16)
            else:
                pred = self.model.infer(tensor, camera=None)
            return metric_arrays(pred['depth'].detach().float().cpu().numpy(), pred['intrinsics'].detach().float().cpu().numpy(), size, self.backend)
