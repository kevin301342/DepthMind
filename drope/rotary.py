from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json
import types
import numpy as np
import torch
from torch import nn

DEPTH_NPZ_KEYS = ("depth", "depths", "pred_depth", "pred_depths", "disparity", "disp")
DEPTH_NORM_MODE_LOG = "log"
DEPTH_NORM_MODE_LINEAR = "linear"
DEPTH_NORM_MODE_INVERSE = "inverse"
DEPTH_NORM_MODES = (DEPTH_NORM_MODE_LOG, DEPTH_NORM_MODE_LINEAR, DEPTH_NORM_MODE_INVERSE)
def load_depth(depth_path):
    loaded = np.load(depth_path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            key = next((key for key in DEPTH_NPZ_KEYS if key in loaded.files), None)
            if key is None:
                raise KeyError(f"No supported depth key in {depth_path}")
            depth = loaded[key]
        finally:
            loaded.close()
    else:
        depth = loaded
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    elif depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim != 2:
        raise ValueError(f"Expected 2D depth, got {depth.shape}")
    return depth


def get_valid_depth_mask(depth, invalid_depth_threshold):
    return np.isfinite(depth) & (depth > 0) & (depth < invalid_depth_threshold)


def robust_depth_bounds(depth, valid_mask, lower_percentile, upper_percentile):
    values = depth[valid_mask]
    if not values.size:
        raise ValueError("Depth map has no valid pixels after filtering")
    lower = float(np.percentile(values, lower_percentile))
    upper = float(np.percentile(values, upper_percentile))
    if upper <= lower:
        upper = float(values.max())
    if upper <= lower:
        upper = lower + 1.
    return lower, upper


def normalize_depth(depth, valid_mask, lower, upper, use_log_depth, mode=None):
    mode = mode or (DEPTH_NORM_MODE_LOG if use_log_depth else DEPTH_NORM_MODE_LINEAR)
    if mode not in DEPTH_NORM_MODES:
        raise ValueError(f"Unsupported depth_norm_mode: {mode}")
    safe = np.where(valid_mask, depth, upper).astype(np.float32)
    if mode == DEPTH_NORM_MODE_INVERSE:
        inverse = 1. / np.maximum(safe, 1e-6)
        values = inverse[valid_mask]
        if not values.size:
            raise ValueError("Depth map has no valid pixels for inverse-depth normalization")
        low = float(np.percentile(values, 2.))
        high = float(np.percentile(values, 98.))
        if high <= low:
            high = float(values.max())
        if high <= low:
            high = low + 1e-6
        normalized = np.clip((inverse - low) / (high - low), 0., 1.).astype(np.float32)
        normalized[~valid_mask] = 0.
        return 1. - normalized
    clipped = np.clip(safe, lower, upper)
    if mode == DEPTH_NORM_MODE_LOG:
        log_lower = np.log(max(lower, 1e-6))
        log_upper = np.log(max(upper, lower + 1e-6))
        normalized = (np.log(np.maximum(clipped, 1e-6)) - log_lower) / max(log_upper - log_lower, 1e-6)
    else:
        normalized = (clipped - lower) / max(upper - lower, 1e-6)
    normalized = np.clip(normalized, 0., 1.).astype(np.float32)
    normalized[~valid_mask] = 1.
    return normalized
@lru_cache(maxsize=4096)
def _load_and_bin_depth(
    depth_path: str,
    invalid_depth_threshold: float,
    lower_percentile: float,
    upper_percentile: float,
    depth_norm_mode: str,
) -> np.ndarray:
    """Load a depth map and return its per-pixel bin-space value in [0, 1].

    The returned array uses the inverse-depth convention: near pixels map to
    small values, far pixels map to large values, and invalid pixels are set
    to a sentinel value (=1.0 corresponds to "far / invalid" for downstream
    binning).
    """

    depth = load_depth(depth_path)
    valid_mask = get_valid_depth_mask(depth, invalid_depth_threshold)
    lower, upper = robust_depth_bounds(depth, valid_mask, lower_percentile, upper_percentile)
    # normalize_depth returns (1.0 - inverse_depth_min_max) with far=1.0.
    normalized = normalize_depth(
        depth,
        valid_mask,
        lower,
        upper,
        use_log_depth=False,
        mode=depth_norm_mode,
    )
    # Flip so near=1.0, far=0.0 (matches "inverse depth" intuition).
    return (1.0 - normalized).astype(np.float32)


def build_depth_rope_bins_for_grid(
    depth_path: str,
    image_grid_thw: torch.Tensor,
    num_bins: int,
    invalid_depth_threshold: float,
    lower_percentile: float,
    upper_percentile: float,
    depth_norm_mode: str = DEPTH_NORM_MODE_INVERSE,
) -> torch.Tensor:
    """Return per-patch depth bin ids at the Qwen3VL vision full-resolution
    grid (i.e. the sequence used by ``rot_pos_emb`` before the merger).

    Output shape: ``(grid_t * grid_h * grid_w,)`` with int64 values in
    ``[0, num_bins)``.
    """

    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")

    grid_t = int(image_grid_thw[0].item())
    grid_h = int(image_grid_thw[1].item())
    grid_w = int(image_grid_thw[2].item())

    inv_map = _load_and_bin_depth(
        depth_path,
        invalid_depth_threshold,
        lower_percentile,
        upper_percentile,
        depth_norm_mode,
    )
    height, width = inv_map.shape

    y_bins = np.linspace(0, height, grid_h + 1).round().astype(np.int64)
    x_bins = np.linspace(0, width, grid_w + 1).round().astype(np.int64)

    patch_values = np.zeros((grid_h, grid_w), dtype=np.float32)
    for y_idx in range(grid_h):
        y0, y1 = int(y_bins[y_idx]), int(y_bins[y_idx + 1])
        if y1 <= y0:
            y1 = min(height, y0 + 1)
        for x_idx in range(grid_w):
            x0, x1 = int(x_bins[x_idx]), int(x_bins[x_idx + 1])
            if x1 <= x0:
                x1 = min(width, x0 + 1)
            cell = inv_map[y0:y1, x0:x1]
            if cell.size == 0:
                patch_values[y_idx, x_idx] = 0.0
            else:
                patch_values[y_idx, x_idx] = float(cell.mean())

    patch_values = np.clip(patch_values, 0.0, 1.0)
    bin_ids = np.clip(
        np.floor(patch_values * num_bins).astype(np.int64),
        0,
        num_bins - 1,
    )
    # IMPORTANT: Qwen ViT's ``rot_pos_emb`` produces positional embeddings in
    # "block-major then intra-block row-major" order (i.e. it iterates 2x2
    # spatial-merge blocks first, then walks each block's 4 patches). A naive
    # ``bin_ids.reshape(-1)`` would be plain full-image row-major, which
    # mis-aligns depth bins vs vanilla RoPE positions (66% of positions swap
    # inside every 2x2 block). We instead permute (H, W) -> (H/2, W/2, 2, 2)
    # -> flatten so ``bin_ids[k]`` corresponds *exactly* to the same patch as
    # ``rotary_pos_emb[k]``. This applies to both Qwen3-VL and Qwen2.5-VL
    # (both use spatial_merge_size=2).
    merge_size = 2
    if grid_h % merge_size == 0 and grid_w % merge_size == 0:
        bin_ids = (
            bin_ids
            .reshape(grid_h // merge_size, merge_size,
                     grid_w // merge_size, merge_size)
            .transpose(0, 2, 1, 3)
            .reshape(-1)
        )
    else:
        # Fallback: shouldn't happen for standard Qwen preprocessing which
        # always pads/resizes grid_h and grid_w to multiples of merge_size.
        bin_ids = bin_ids.reshape(-1)
    if grid_t > 1:
        bin_ids = np.tile(bin_ids, grid_t)
    return torch.from_numpy(bin_ids)
class DepthRopeState(nn.Module):
    """Depth phase table and global scale for balanced spatial allocation."""

    def __init__(
        self,
        num_bins: int,
        depth_rope_dim: int,
        theta: float = 10000.0,
        init_scale: float = 0.0,
    ) -> None:
        super().__init__()
        if num_bins <= 0 or theta <= 0:
            raise ValueError("num_bins and theta must be positive")
        if depth_rope_dim <= 0 or depth_rope_dim % 4 != 0:
            raise ValueError("depth_rope_dim must be a positive multiple of 4")
        self.num_bins = int(num_bins)
        self.depth_rope_dim = int(depth_rope_dim)
        self.theta = float(theta)
        inv_freq = 1.0 / (theta ** (torch.arange(0, depth_rope_dim, 2, dtype=torch.float32) / depth_rope_dim))
        bin_positions = torch.arange(num_bins, dtype=torch.float32)
        self.register_buffer("freq_table", torch.outer(bin_positions, inv_freq), persistent=True)
        self.scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))

    def get_freqs(self, bins: torch.Tensor) -> torch.Tensor:
        table = self.freq_table.to(device=bins.device)
        picked = table[bins.long()]
        return picked * self.scale.to(device=bins.device, dtype=picked.dtype)


def _make_patched_rot_pos_emb(original_rot_pos_emb, depth_state: DepthRopeState):
    depth_rope_half = depth_state.depth_rope_dim // 2

    def patched_rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        # ``self._pending_depth_rope_bins`` is set by the patched forward
        # right before it calls ``rot_pos_emb``.
        vanilla = original_rot_pos_emb(grid_thw)
        depth_bins = getattr(self, "_pending_depth_rope_bins", None)
        if depth_bins is None:
            return vanilla

        # Vanilla shape is (seq_len, dim); ``dim`` == vision head_dim / 2
        # (Qwen3-VL vision uses [row(dim/2) | col(dim/2)] concat layout).
        if vanilla.dim() != 2:
            raise ValueError(f"Unexpected vanilla rot_pos_emb shape: {vanilla.shape}")
        seq_len, dim = vanilla.shape
        if int(depth_bins.shape[0]) != seq_len:
            raise ValueError(
                f"depth_rope_bins length {depth_bins.shape[0]} does not match "
                f"vision sequence length {seq_len}."
            )
        if depth_rope_half > dim // 2:
            raise ValueError(
                f"depth_rope_half={depth_rope_half} exceeds per-channel width dim/2={dim // 2}. "
                f"Cannot fit depth into a single row/col channel."
            )
        depth_freqs = depth_state.get_freqs(depth_bins.to(device=vanilla.device))
        depth_freqs = depth_freqs.to(dtype=vanilla.dtype)
        patched = vanilla.clone()
        half_dim = dim // 2
        q = depth_rope_half // 2
        patched[:, half_dim - q:half_dim] = depth_freqs[:, :q]
        patched[:, dim - q:dim] = depth_freqs[:, q:]
        self._depthmind_injection_count = getattr(self, "_depthmind_injection_count", 0) + 1
        return patched

    return patched_rot_pos_emb


def ordered_depth_bins(paths, grids, config):
    """Bin each image independently, then follow Qwen's pre-merge visual sequence."""
    if not paths or grids is None or tuple(grids.shape) != (len(paths), 3):
        raise ValueError("Expected one native vision grid per ordered depth image")
    grids = grids.cpu()
    bins = torch.cat([
        build_depth_rope_bins_for_grid(
            str(path), grid, num_bins=int(config["depth_num_bins"]),
            invalid_depth_threshold=float(config.get("invalid_depth_threshold", 65000.)),
            lower_percentile=float(config.get("depth_lower_percentile", 1.)),
            upper_percentile=float(config.get("depth_upper_percentile", 95.)),
            depth_norm_mode=config.get("depth_norm_mode", DEPTH_NORM_MODE_INVERSE),
        ) for path, grid in zip(paths, grids, strict=True)
    ])
    if len(bins) != int(grids.prod(-1).sum()):
        raise ValueError("Depth bins must match the native visual token sequence")
    return bins


def read_depth_config(adapter):
    config = json.loads((Path(adapter) / "uav_depth_rope_config.json").read_text(encoding="utf-8"))
    if (config.get("experiment") != "c_estimated_qwen_vit_depth_rope"
            or config.get("depth_rope_layout") != "balanced"
            or config.get("depth_rope_mode", "replace") != "replace"):
        raise ValueError("This transfer entry supports estimated-depth balanced/replace Qwen3-VL and Qwen3.5 adapters only")
    return config


def make_qwen35_rotary_forward(original_forward, state):
    def patched_forward(self, x, position_ids):
        import torch

        bins = getattr(self, "_pending_depth_rope_bins", None)
        if bins is None:
            return original_forward(x, position_ids)
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            freqs = position_ids[..., None].float() * self.inv_freq.float()
        if freqs.ndim != 3 or freqs.shape[1] != 2 or len(bins) != freqs.shape[0]:
            raise ValueError("Qwen3.5 visual positions and ordered depth bins must match")
        q = state.depth_rope_dim // 4
        if q > freqs.shape[-1]:
            raise ValueError("Depth rotary channels exceed the native per-axis frequency width")
        depth_freqs = state.get_freqs(bins.to(freqs.device)).to(freqs.dtype)
        freqs[:, 0, -q:] = depth_freqs[:, :q]
        freqs[:, 1, -q:] = depth_freqs[:, q:]
        with torch.amp.autocast(device_type=device_type, enabled=False):
            cos = freqs.cos() * self.attention_scaling
            sin = freqs.sin() * self.attention_scaling
        self._depthmind_injection_count = getattr(self, "_depthmind_injection_count", 0) + 1
        return self.recomposition_frequencies(cos), self.recomposition_frequencies(sin)

    return patched_forward


def attach_visual_depth_rope(model, config, adapter):
    import torch
    from peft import PeftModel

    conditional = model.get_base_model() if isinstance(model, PeftModel) else model
    core = conditional.model
    if not all(hasattr(core, name) for name in ("visual", "get_image_features", "language_model")):
        raise ValueError("Cannot locate the native Qwen visual core")
    model_type = conditional.config.model_type
    if model_type not in {"qwen3_vl", "qwen3_5"}:
        raise ValueError(f"Unsupported DRoPE architecture: {model_type}")
    vision = core.visual
    if hasattr(vision, "_uav_depth_rope_state"):
        raise ValueError("DRoPE is already attached")
    state = DepthRopeState(
        num_bins=int(config["depth_num_bins"]), depth_rope_dim=int(config["depth_rope_dim"]),
        theta=float(config.get("depth_rope_theta", 10000.)), init_scale=float(config.get("depth_rope_init_scale", 0.)),
    )
    weights = torch.load(Path(adapter) / "uav_depth_rope.pt", map_location="cpu", weights_only=True)
    if "gate_active" in weights and float(weights["gate_active"]) != 0.:
        raise ValueError("Active soft-mix gate cannot be used in replace inference")
    weights = {key: value for key, value in weights.items() if key not in {"gate_raw", "gate_active"}}
    state.load_state_dict(weights)
    if int(config["depth_num_bins"]) < 2 or not bool(torch.isfinite(state.scale).all()) or float(state.scale) == 0.:
        raise ValueError("DRoPE requires valid bins and a finite nonzero depth scale")
    if not bool(torch.isfinite(state.freq_table).all()):
        raise ValueError("Invalid saved DRoPE frequency table")
    state.to(device=next(vision.parameters()).device, dtype=torch.float32)
    core.uav_depth_rope_state = state
    vision._uav_depth_rope_state = state
    if model_type == "qwen3_5":
        rotary = vision.rotary_pos_emb
        if not all(hasattr(rotary, name) for name in ("inv_freq", "attention_scaling", "recomposition_frequencies")):
            raise ValueError("Qwen3.5 visual rotary interface does not match the saved DRoPE implementation")
        rotary._pending_depth_rope_bins = None
        rotary.forward = types.MethodType(make_qwen35_rotary_forward(rotary.forward, state), rotary)
    else:
        vision._pending_depth_rope_bins = None
        vision.rot_pos_emb = types.MethodType(_make_patched_rot_pos_emb(vision.rot_pos_emb, state), vision)
    return vision
