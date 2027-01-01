from __future__ import annotations

import numpy as np

PLANE_DEFAULTS = dict(seed=1729, lower_fraction=.55, max_points=5000, iterations=256,
                      distance_fraction=.01, min_points=200, min_inlier_fraction=.30,
                      min_x_span=.30, min_y_span=.12, min_up_component=.20, max_forward_component=.10,
                      max_normal_disagreement_deg=10.)


def fit_plane(points):
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    normal = vt[-1]
    if normal[1] > 0:
        normal = -normal
    return normal, -float(normal @ center)


def estimate_ground(xyz, valid, masks, config=None):
    cfg = PLANE_DEFAULTS.copy()
    if config:
        cfg.update(config)
    region = valid.copy()
    for mask in masks:
        region &= ~mask
    region[:int(valid.shape[0] * cfg["lower_fraction"])] = False
    y, x = np.nonzero(region)
    points = xyz[y, x]
    if len(points) < cfg["min_points"]:
        return None, "insufficient_background_points"
    rng = np.random.default_rng(cfg["seed"])
    chosen = rng.choice(len(points), min(len(points), cfg["max_points"]), replace=False)
    points, y, x = points[chosen], y[chosen], x[chosen]
    scale = float(np.median(points[:, 2]))
    threshold = cfg["distance_fraction"] * scale
    sampled = points[rng.integers(0, len(points), size=(cfg["iterations"], 3))]
    normals = np.cross(sampled[:, 1] - sampled[:, 0], sampled[:, 2] - sampled[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-12)
    normals[normals[:, 1] > 0] *= -1
    offsets = -np.einsum("ij,ij->i", normals, sampled[:, 0])
    eligible = ((lengths > 1e-8) & (normals[:, 1] <= -cfg["min_up_component"])
                & (normals[:, 2] <= cfg["max_forward_component"]) & (offsets > 0))
    normals, offsets = normals[eligible], offsets[eligible]
    if not len(normals):
        return None, "no_ground_candidate_under_camera_prior"
    residual = np.abs(np.einsum("ij,kj->ik", points, normals) + offsets)
    counts = (residual < threshold).sum(axis=0)
    best = int(counts.argmax())
    if counts[best] / len(points) < cfg["min_inlier_fraction"]:
        return None, "weak_ground_support"
    close = counts >= counts[best] * .9
    angles = np.degrees(np.arccos(np.clip(normals @ normals[best], -1, 1)))
    if np.any(close & (angles > cfg["max_normal_disagreement_deg"])):
        return None, "ambiguous_ground_orientation"
    if np.any(close & (np.abs(offsets - offsets[best]) > 3 * threshold) & (angles < 5)):
        return None, "ambiguous_parallel_planes"
    inliers = residual[:, best] < threshold
    for _ in range(2):
        if inliers.sum() < cfg["min_points"]:
            return None, "insufficient_plane_inliers"
        normal, offset = fit_plane(points[inliers])
        inliers = np.abs(points @ normal + offset) < threshold
    if normal[1] > -cfg["min_up_component"] or normal[2] > cfg["max_forward_component"] or offset <= 0:
        return None, "refined_plane_violates_camera_prior"
    iy, ix = y[inliers], x[inliers]
    fraction = float(inliers.mean())
    xspan = float((np.percentile(ix, 95) - np.percentile(ix, 5)) / valid.shape[1])
    yspan = float((np.percentile(iy, 95) - np.percentile(iy, 5)) / valid.shape[0])
    if fraction < cfg["min_inlier_fraction"] or xspan < cfg["min_x_span"] or yspan < cfg["min_y_span"]:
        return None, "insufficient_plane_spatial_support"
    left, right = np.where(inliers)[0][::2], np.where(inliers)[0][1::2]
    n1, _ = fit_plane(points[left])
    n2, _ = fit_plane(points[right])
    disagreement = float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1))))
    if disagreement > cfg["max_normal_disagreement_deg"]:
        return None, "unstable_ground_normal"
    return dict(normal=normal, offset=offset, origin=-offset * normal, tolerance=threshold,
                inlier_fraction=fraction, normal_disagreement_deg=disagreement, sampled_points=len(points),
                x_span=xspan, y_span=yspan, up_sign="negative_camera_y_under_legacy_camera_up_prior",
                estimation="legacy_lower_image_background_plane_camera_prior", config=cfg), None


def projected_statistics(points, normal, origin):
    values = (points - origin) @ normal
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                p10=float(np.percentile(values, 10)), p90=float(np.percentile(values, 90)))


def forward_left_statistics(points, forward, left):
    values = points @ np.stack((forward, left)).T
    return values.mean(0), np.median(values, axis=0)
