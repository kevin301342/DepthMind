from __future__ import annotations
import numpy as np
import math
from tcot.relation.legacy_geometry import estimate_ground
from tcot.metric.selection import MEASUREMENTS
TWO_TARGET_TASKS = {
    'distance_data', 'vertical_distance_data', 'horizontal_distance_data',
}

SKY_DEPTH_THRESHOLD = 1e4

MIN_VALID_DEPTH = 0.5

MIN_MASK_PIXELS = 50
def filter_outliers(points: np.ndarray, k: int = 20, std_ratio: float = 2.0) -> np.ndarray:
    """Statistical outlier removal using open3d's kNN version, identical to
    the GT pipeline in processor/process_pointcloud.py:
        pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    For each point compute the mean distance to its k nearest neighbours;
    then keep points whose mean-kNN-distance is within std_ratio * sigma of
    the global mean.  This is applied to BOTH GT and estimated depth to keep
    the evaluation protocol identical across depth sources (SAM mask leaks
    and depth-edge overshoots both benefit from it).
    """
    if len(points) < max(k + 1, 10):
        return points
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    try:
        _, keep_idx = pcd.remove_statistical_outlier(nb_neighbors=int(k),
                                                    std_ratio=float(std_ratio))
    except Exception:
        return points
    if not keep_idx:
        return points
    return points[np.asarray(keep_idx, dtype=np.int64)]

def compute_physical_value(
    task: str,
    pts_A: np.ndarray,
    pts_B: np.ndarray | None,
) -> float | None:
    """All quantities are computed directly in the CAMERA frame — no pose
    canonicalisation is applied because O3DVQA's ground truth stores every
    numeric answer in raw camera coordinates (see visible_objs/*.json:
    ``cam_obj_loc``, ``cam_bbox_3d``, ``ego_range``).

    Camera convention (verified against ``cam_obj_loc`` vs ``ego_range``):
      * x_cam : right
      * y_cam : down            <- "vertical" component
      * z_cam : forward         <- part of "horizontal" component
      * distance2agent            == ||cam_center||
      * vertical_distance2agent   == |y_cam_center|
      * horizontal_distance2agent == hypot(x_cam_center, z_cam_center)

    Object-object variants (``*_data``) reuse the AABB centre of each mask's
    point cloud (matches vqasynth's ``AABB.get_center()`` semantics), whereas
    the ``*2agent`` variants use the point-cloud mean (matches ``pcd.get_center``).
    Width / height / volume come from ``max - min`` of the AABB along the
    camera axes: width = dx, height = dy (vertical), volume = dx*dy*dz.
    """
    if len(pts_A) < MIN_MASK_PIXELS:
        return None
    if task in TWO_TARGET_TASKS:
        if pts_B is None or len(pts_B) < MIN_MASK_PIXELS:
            return None

    # Agent-relative tasks: cam-frame point-cloud MEAN centre.
    # (Verified against O3DVQA visible_objs/*.json cam_obj_loc:
    #    distance2agent            == ||cam_center||
    #    vertical_distance2agent   == |y_cam_center|
    #    horizontal_distance2agent == |x_cam_center|
    # )
    if task == 'distance2agent':
        cA = pts_A.mean(axis=0)
        return float(np.linalg.norm(cA))
    if task == 'horizontal_distance2agent':
        cA = pts_A.mean(axis=0)
        return float(abs(cA[0]))
    if task == 'vertical_distance2agent':
        cA = pts_A.mean(axis=0)
        return float(abs(cA[1]))

    # Pairwise *_data tasks: cam-frame AABB centre = (min+max)/2 per axis,
    # then take the same axis convention as the *2agent counterparts.
    if task in ('distance_data', 'horizontal_distance_data', 'vertical_distance_data'):
        cA = 0.5 * (pts_A.min(axis=0) + pts_A.max(axis=0))
        cB = 0.5 * (pts_B.min(axis=0) + pts_B.max(axis=0))
        d = cA - cB
        if task == 'distance_data':
            return float(np.linalg.norm(d))
        if task == 'horizontal_distance_data':
            return float(abs(d[0]))
        return float(abs(d[1]))

    # Single-target AABB extent measures (cam-frame axes).
    lo = pts_A.min(axis=0)
    hi = pts_A.max(axis=0)
    dx, dy, dz = hi - lo
    if task == 'width_data':
        return float(dx)              # left-right span in cam frame
    if task == 'height_data':
        return float(dy)              # vertical span in cam frame
    if task == 'volume_data':
        return float(dx * dy * dz)
    raise ValueError(f'unknown task: {task}')
MIN_POINTS = MIN_MASK_PIXELS
O3_TASKS = dict(width="width_data", height="height_data", volume="volume_data",
                distance_to_camera="distance2agent", horizontal_distance_to_camera="horizontal_distance2agent",
                vertical_distance_to_camera="vertical_distance2agent", distance_between_objects="distance_data",
                horizontal_distance_between_objects="horizontal_distance_data", vertical_distance_between_objects="vertical_distance_data")
def bbox_depth_median(depth, bbox):
    height, width = depth.shape
    x0, y0, x1, y1 = bbox
    x0, x1 = max(0, int(round(x0))), min(width, int(round(x1)))
    y0, y1 = max(0, int(round(y0))), min(height, int(round(y1)))
    if x1 <= x0 or y1 <= y0:
        return 0.
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    for half in (2, 5, 10, 20):
        patch = depth[max(y0, cy - half):min(y1, cy + half + 1), max(x0, cx - half):min(x1, cx + half + 1)]
        values = patch[(patch > .05) & np.isfinite(patch)]
        if values.size >= 4:
            return float(np.median(values))
    patch = depth[y0:y1, x0:x1]
    values = patch[(patch > .05) & np.isfinite(patch)]
    return float(np.median(values)) if values.size else 0.


def back_project(x, y, z, k):
    return np.array([(x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z], dtype=float)
def metric_value(intent, subject, reference=None):
    if intent not in O3_TASKS:
        raise ValueError("Unsupported Open3DVQA metric intent: " + intent)
    value = compute_physical_value(O3_TASKS[intent], subject, reference)
    if value is None:
        raise ValueError("Insufficient valid object points")
    return float(value)


def uav_value(task, depth, intrinsics, first_box, second_box=None):
    first = tuple(int(round(v)) for v in first_box)
    z = bbox_depth_median(depth, first)
    if z <= .5:
        raise ValueError("Insufficient valid predicted bbox center depth")
    center = back_project(.5 * (first[0] + first[2]), .5 * (first[1] + first[3]), z, intrinsics)
    if task == "abs_size_horiz":
        return float(max(first[2] - first[0], first[3] - first[1]) * z / intrinsics[0, 0])
    if task == "abs_distance_ego":
        return float(np.linalg.norm(center))
    second = tuple(int(round(v)) for v in second_box)
    other_z = bbox_depth_median(depth, second)
    if other_z <= .5:
        raise ValueError("Insufficient valid reference bbox center depth")
    other = back_project(.5 * (second[0] + second[2]), .5 * (second[1] + second[3]), other_z, intrinsics)
    return float(np.linalg.norm(center - other))

def bbox_mask(box, image_size, depth_shape):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError("Missing/invalid predicted bbox")
    width, height = image_size
    x1, y1, x2, y2 = map(float, box)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Predicted bbox outside original RGB canvas")
    dh, dw = depth_shape
    left, right = int(math.floor(x1 * dw / width)), int(math.ceil(x2 * dw / width))
    top, bottom = int(math.floor(y1 * dh / height)), int(math.ceil(y2 * dh / height))
    mask = np.zeros(depth_shape, bool)
    mask[top:bottom, left:right] = True
    return mask
def physical_extent(points, rule, plane):
    points = np.asarray(points, dtype="float64")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < MIN_POINTS or not np.isfinite(points).all():
        raise ValueError("Insufficient or invalid anchor depth points")
    measurement = rule["measurement"]
    if measurement not in MEASUREMENTS:
        raise ValueError("Unsupported model-selected geometry operator")
    centered = points - points.mean(axis=0)
    pca = {"dominant_3d_pca_extent": 0, "secondary_3d_pca_extent": 1, "minor_3d_pca_extent": 2}
    if measurement in pca:
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        direction = axes[pca[measurement]]
    else:
        if plane is None:
            raise ValueError("No accepted predicted background-plane up axis")
        normal = np.asarray(plane["normal"], dtype="float64")
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
            raise ValueError("Invalid predicted background-plane normal")
        normal = normal / np.linalg.norm(normal)
        if measurement == "predicted_ground_normal_extent":
            direction = normal
        else:
            horizontal = centered - (centered @ normal)[:, None] * normal
            _, singular, axes = np.linalg.svd(horizontal, full_matrices=False)
            if singular[0] < 1e-12:
                raise ValueError("Degenerate horizontal axis")
            direction = axes[0]
            if measurement == "predicted_ground_horizontal_transverse_extent":
                direction = np.cross(normal, direction)
                direction /= np.linalg.norm(direction)
    extent = float(np.ptp(centered @ direction))
    if not np.isfinite(extent) or extent <= 1e-12:
        raise ValueError("Degenerate model-selected extent")
    return extent, direction.tolist()
def choose_quality_masks(accepted, max_anchors=2):
    ordered = sorted(accepted, key=lambda item: (-item[0]["valid_point_count"],
        -(item[0]["score"] if item[0]["score"] is not None else -1), item[0]["id"]))
    selected, rejected = [], []
    for record, mask in ordered:
        if any(np.any(mask & chosen) for _, chosen in selected):
            rejected.append(dict(record, reason="Overlaps already selected anchor; not independent"))
            continue
        selected.append((record, mask))
        if len(selected) == max_anchors:
            break
    return [record for record, _ in selected], rejected
def select_question_anchors(xyz, valid, object_masks, candidates, *, extent_function=None):
    extent_function = extent_function or physical_extent
    plane, plane_reason = None, "not_requested"
    if any(candidate["rule"]["measurement"].startswith("predicted_ground_") for candidate in candidates):
        plane, plane_reason = estimate_ground(xyz, valid, object_masks + [c["mask"] for c in candidates])
    accepted, rejected, hashes = [], [], set()
    for candidate in candidates:
        record = dict(candidate["record"], class_name=candidate["category"],
                      physical_axis=candidate["rule"]["physical_axis"], measurement=candidate["rule"]["measurement"])
        try:
            sha = record["mask_pixel_sha256"]
            if sha in hashes:
                raise ValueError("Exact duplicate candidate mask")
            hashes.add(sha)
            if record["touches_image_border"]:
                raise ValueError("Anchor touches RGB border; potentially truncated")
            if any(np.any(candidate["mask"] & mask) for mask in object_masks):
                raise ValueError("Anchor overlaps a measured object; no self-calibration")
            points = filter_outliers(xyz[candidate["mask"] & valid])
            extent, axis = extent_function(points, candidate["rule"], plane)
            record.update(raw_extent=extent, measured_axis_xyz=axis, valid_point_count=len(points),
                          size_axis_selected=True, status="accepted_candidate_not_verified_anchor",
                          physical_size_prior=None, scale_calculated=False)
            accepted.append((record, candidate["mask"]))
        except ValueError as error:
            rejected.append(dict(record, reason=str(error)))
    selected, overlaps = choose_quality_masks(accepted)
    rejected.extend(overlaps)
    return dict(selected=selected, accepted_candidate_count=len(accepted), rejected=rejected,
                selection="valid_point_count_desc_then_score_desc_then_id; no_QA_options_or_answers",
                global_max_anchors=2, per_category_limit=None,
                same_category_two_nonoverlapping_instances_allowed=True,
                plane_status="accepted" if plane else plane_reason,
                priors_source="not_generated; no_typical_size_file", scale_calculated=False)
