from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class GeometryPolicy:
    min_object_points: int = 30
    min_valid_ratio: float = .5
    min_plane_points: int = 200
    plane_max_points: int = 5000
    plane_trials: int = 256
    plane_relative_tolerance: float = .01
    min_plane_fraction: float = .3
    min_plane_y_span: float = .12
    max_normal_disagreement_deg: float = 10.
    seed: int = 1729
    cue_profile: str = "legacy_raw"
    min_depth: float = .5
    max_depth: float = 65000.


def project(depth, intrinsics):
    k = np.asarray(intrinsics, dtype="float64")
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]) or np.linalg.det(k) == 0:
        raise ValueError("K must be finite nonsingular 3x3 pixel intrinsics on the native depth canvas")
    yy, xx = np.indices(depth.shape)
    rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ np.linalg.inv(k).T
    if not np.allclose(rays[..., 2], 1.):
        raise ValueError("Expected camera-Z depth, not ray range")
    return rays * depth[..., None]


def resize_mask(mask, shape):
    return np.asarray(Image.fromarray(mask.astype("uint8")).resize((shape[1], shape[0]), Image.Resampling.NEAREST)).astype(bool)


def fit_plane(points):
    center = points.mean(0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    normal = axes[-1]
    if center @ normal > 0:
        normal = -normal
    return normal, -float(center @ normal)


def estimate_plane(xyz, valid, masks, policy):
    height, width = valid.shape
    yy, xx = np.indices(valid.shape)
    candidates = valid & (yy >= int(height * .55))
    for mask in masks:
        candidates &= ~mask
    coords = np.argwhere(candidates)
    if len(coords) < policy.min_plane_points:
        return None, "Too few valid background pixels for an estimated support plane"
    if len(coords) > policy.plane_max_points:
        coords = coords[np.linspace(0, len(coords) - 1, policy.plane_max_points, dtype=int)]
    points = xyz[coords[:, 0], coords[:, 1]]
    tolerance = max(1e-6, float(np.median(points[:, 2])) * policy.plane_relative_tolerance)
    rng = np.random.default_rng(policy.seed)
    best = np.zeros(len(points), bool)
    competing = []
    for _ in range(policy.plane_trials):
        tri = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        length = np.linalg.norm(normal)
        if length < 1e-10:
            continue
        normal /= length
        if tri[0] @ normal > 0:
            normal = -normal
        inliers = np.abs(points @ normal - tri[0] @ normal) <= tolerance
        competing.append((int(inliers.sum()), normal))
        if inliers.sum() > best.sum():
            best = inliers
    fraction = float(best.mean())
    if best.sum() < policy.min_plane_points or fraction < policy.min_plane_fraction:
        return None, "No sufficiently supported background plane"
    normal, offset = fit_plane(points[best])
    refined = np.abs(points @ normal + offset) <= tolerance
    if refined.sum() < policy.min_plane_points or refined.mean() < policy.min_plane_fraction:
        return None, "Refined plane support is insufficient"
    spans = np.ptp(coords[refined], axis=0) / np.array([height, width])
    if spans[0] < policy.min_plane_y_span or spans[1] < .1:
        return None, "Background plane lacks spatial extent"
    stable = [n for count, n in competing if count >= .9 * refined.sum()]
    disagreement = max([float(np.degrees(np.arccos(np.clip(n @ normal, -1, 1)))) for n in stable] or [0.])
    if disagreement > policy.max_normal_disagreement_deg:
        return None, "Competing plane orientations are unstable"
    return dict(normal=normal, offset=offset, tolerance=tolerance, inlier_fraction=float(refined.mean()),
                normal_disagreement_deg=disagreement, sampled_points=len(points), up_sign="plane_normal_toward_camera_assuming_camera_above_support"), None


def compute_geometry(spec, objects, masks, depth, k, valid=None, policy=None):
    policy = policy or GeometryPolicy()
    observations, limitations = [], []
    if spec.frame in {"image", "object_facing", "world"}:
        if spec.frame != "image":
            limitations.append("Object heading/global pose is not available from masks and monocular depth; camera geometry was not substituted.")
        return observations, limitations
    if spec.family == "size":
        return [], ["Legacy size relation cues are apparent bbox/depth observations only, not physical camera-axis extents."]
    if depth is None or k is None:
        return [], ["3D observations need raw depth and matching native K"]
    if policy.cue_profile not in {"legacy_raw", "support_plane"}:
        raise ValueError("Unknown geometry cue profile")
    if policy.cue_profile == "legacy_raw" and (abs(k[0, 1]) > 1e-6 or abs(k[1, 0]) > 1e-6):
        raise ValueError("Legacy cues require zero-skew native pixel intrinsics")
    allowed = np.isfinite(depth) & (depth > policy.min_depth) & (depth < policy.max_depth)
    valid = allowed if valid is None else valid & allowed
    xyz = project(depth, k)
    regions, stats = {}, {}
    for obj in objects:
        mask = masks.get(obj["id"])
        if mask is None:
            continue
        region = resize_mask(mask, depth.shape)
        regions[obj["id"]] = region
        points = xyz[region & valid]
        ratio = len(points) / max(1, int(region.sum()))
        if len(points) < policy.min_object_points or ratio < policy.min_valid_ratio:
            limitations.append(f"{obj['id']}: insufficient 3D support ({len(points)} points, valid ratio {ratio:.3f})")
            continue
        mean, median = points.mean(0), np.median(points, axis=0)
        stats[obj["id"]] = dict(center=mean if policy.cue_profile == "legacy_raw" else median,
                                mean=mean, median=median, points=points, point_count=len(points), valid_ratio=ratio)
    if spec.frame == "unspecified":
        limitations.append("Question reference frame is unspecified: all 3D observations explicitly declare camera or estimated-plane axes, not the answer frame.")
    for obj in objects:
        if obj["id"] not in stats:
            continue
        stat = stats[obj["id"]]
        observations.append(dict(kind="visible_surface_center_xyz", objects=[obj["id"]], frame="camera_x_right_y_down_z_forward",
                                 unit="prediction_units", value=stat["center"].tolist(),
                                 diagnostics=dict(point_count=stat["point_count"], valid_ratio=stat["valid_ratio"],
                                                  statistic="mean" if policy.cue_profile == "legacy_raw" else "median",
                                                  mean_camera_xyz=stat["mean"].tolist(), median_camera_xyz=stat["median"].tolist())))
    pair_stats = []
    pairs = list(itertools.combinations(objects, 2))
    camera_origin = spec.frame in {"camera", "ground", "unspecified"} and spec.reference_is_camera
    if camera_origin and spec.family in {"lateral", "vertical", "direction", "depth"}:
        stats["camera"] = dict(center=np.zeros(3), mean=np.zeros(3), median=np.zeros(3), points=np.zeros((1, 3)))
        pairs.extend((dict(id="camera", role="reference"), obj) for obj in objects if obj["role"] == "subject")
    for first, second in pairs:
        if first["role"] != "reference" and second["role"] == "reference":
            first, second = second, first
        if first["id"] not in stats or second["id"] not in stats:
            continue
        a, b = stats[first["id"]], stats[second["id"]]
        vector = b["center"] - a["center"]
        observations.append(dict(kind="relative_vector_xyz", objects=[first["id"], second["id"]], frame="camera_x_right_y_down_z_forward",
                                 unit="prediction_units", convention="second_minus_first", value=vector.tolist()))
        pair_stats.append((first["id"], second["id"], vector, b["mean"] - a["mean"]))
        if spec.family == "lateral":
            observations.append(dict(kind="camera_lateral_displacement", objects=[first["id"], second["id"]], frame="camera_x_right",
                                     unit="prediction_units", convention="second_minus_first", value=float(vector[0]),
                                     diagnostics=dict(mean_delta_x=float(b["mean"][0] - a["mean"][0]),
                                                      median_delta_x=float(b["median"][0] - a["median"][0]),
                                                      first_left_coordinate=-float(a["mean"][0]), second_left_coordinate=-float(b["mean"][0]),
                                                      target_minus_reference_left=-float(b["mean"][0] - a["mean"][0]))))
        if spec.family == "direction":
            observations.extend(direction_from_points(first["id"], second["id"], a["points"], b["points"], "camera",
                                                      np.array([0., 0., 1.]), np.array([-1., 0., 0.])))
    if not pair_stats:
        limitations.append("No pair of regions has sufficient 3D support; only available per-object observations were returned.")
    if spec.family in {"vertical", "direction"} and spec.frame in {"camera", "ground", "unspecified"}:
        if policy.cue_profile == "legacy_raw":
            from tcot.relation.legacy_geometry import estimate_ground

            plane, issue = estimate_ground(xyz, valid, regions.values(), dict(seed=policy.seed,
                max_points=policy.plane_max_points, iterations=policy.plane_trials,
                distance_fraction=policy.plane_relative_tolerance, min_points=policy.min_plane_points,
                min_inlier_fraction=policy.min_plane_fraction, min_y_span=policy.min_plane_y_span,
                max_normal_disagreement_deg=policy.max_normal_disagreement_deg))
        else:
            plane, issue = estimate_plane(xyz, valid, regions.values(), policy)
        if issue:
            limitations.append(issue + "; camera observations remain available")
        else:
            normal = plane["normal"]
            legacy = policy.cue_profile == "legacy_raw"
            forward = np.array([0., normal[2], -normal[1]]) if legacy else np.array([0., 0., 1.]) - normal * normal[2]
            length = np.linalg.norm(forward)
            diagnostics = {key: value for key, value in plane.items() if key not in {"normal", "offset", "origin"}}
            diagnostics.update(normal_camera=normal.tolist(), cue_profile=policy.cue_profile)
            heading_threshold = .15 if legacy else 1e-6
            if spec.family == "direction" and length <= heading_threshold:
                limitations.append("Camera forward projects to zero on this plane; ground bearing is undefined without a heading reference.")
            for first, second, vector, mean_vector in pair_stats:
                if spec.family == "vertical":
                    from tcot.relation.legacy_geometry import projected_statistics

                    origin = plane.get("origin", -plane["offset"] * normal)
                    a = projected_statistics(stats[first]["points"], normal, origin)
                    b = projected_statistics(stats[second]["points"], normal, origin)
                    difference = b["mean"] - a["mean"] if legacy else float(vector @ normal)
                    guard_band = 2 * plane["tolerance"]
                    resolved = abs(difference) > guard_band if legacy else True
                    if not resolved:
                        limitations.append(f"{first}/{second}: vertical_order_below_plane_resolution; height cue unavailable")
                    observations.append(dict(kind="estimated_plane_height_difference", objects=[first, second], frame="estimated_plane_up",
                                             unit="prediction_units", convention="second_minus_first", value=difference,
                                             status="ok" if resolved else "unavailable",
                                             diagnostics=dict(diagnostics, first_height=a, second_height=b, guard_band=guard_band,
                                                              statistic="mean_of_projected_points" if legacy else "projected_coordinate_median")))
                elif length > heading_threshold:
                    ground_forward = forward / length
                    left = np.array([-1., 0., 0.]) if legacy else np.cross(normal, ground_forward)
                    frame = "predicted_pitch_only_camera_heading" if legacy else "estimated_plane_camera_heading"
                    observations.extend(direction_from_points(first, second, stats[first]["points"], stats[second]["points"],
                                                              frame, ground_forward, left, dict(diagnostics, pitch_only=legacy)))
            limitations.append("The support plane is predicted background, not certified ground/gravity; projected camera heading is not object heading or compass north.")
    limitations.append("3D centers/extents describe visible surfaces, not full object centers or physical dimensions; no GT pose or complete geometry is used.")
    return observations, limitations


def direction_from_points(first, second, points_a, points_b, frame, forward, left, diagnostics=None):
    from tcot.relation.legacy_geometry import forward_left_statistics

    a_mean, a_median = forward_left_statistics(points_a, forward, left)
    b_mean, b_median = forward_left_statistics(points_b, forward, left)
    mean, median = b_mean - a_mean, b_median - a_median
    separation = float(np.linalg.norm(mean))
    median_separation = float(np.linalg.norm(median))
    if separation <= 1e-12 or median_separation <= 1e-12:
        return []
    sensitivity = float(np.linalg.norm(a_mean - a_median) + np.linalg.norm(b_mean - b_median))
    info = dict(diagnostics or {}, mean_forward_left=mean.tolist(), median_forward_left=median.tolist(),
                normalized_forward_left=(mean / separation).tolist(), median_normalized_forward_left=(median / median_separation).tolist(),
                horizontal_separation=separation, surface_sensitivity=sensitivity,
                separation_exceeds_surface_sensitivity=separation > sensitivity,
                forward_axis_camera=forward.tolist(), left_axis_camera=left.tolist(), statistic="mean_of_projected_points")
    return direction_observations(first, second, mean, median, frame, np.array([1., 0.]), np.array([0., 1.]), info)


def direction_observations(first, second, vector, mean_vector, frame, forward, left, diagnostics=None):
    value = np.array([vector @ forward, vector @ left])
    mean_value = np.array([mean_vector @ forward, mean_vector @ left])
    length = np.linalg.norm(value)
    if length < 1e-8:
        return []
    info = dict(diagnostics or {})
    denominator = length * np.linalg.norm(mean_value)
    info["mean_median_cosine"] = float(value @ mean_value / denominator) if denominator > 1e-8 else None
    info["bearing_convention"] = "atan2(left, forward); positive counterclockwise from forward; not a clock answer"
    return [dict(kind="relative_forward_left_vector", objects=[first, second], frame=frame, unit="prediction_units",
                 convention="second_minus_first", value=value.tolist(), diagnostics=info),
            dict(kind="relative_bearing", objects=[first, second], frame=frame, unit="degrees",
                 convention="second_minus_first", value=float(np.degrees(np.arctan2(value[1], value[0]))))]
