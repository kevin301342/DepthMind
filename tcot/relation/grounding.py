from __future__ import annotations

import hashlib
import itertools
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

COLORS = ((255, 80, 60), (50, 170, 255), (80, 210, 100), (240, 185, 45), (180, 100, 240))


def image_observation(mask):
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    return dict(
        center_xy=[float((xs.mean() + .5) / width), float((ys.mean() + .5) / height)],
        bbox_xyxy=[float(xs.min() / width), float(ys.min() / height),
                   float((xs.max() + 1) / width), float((ys.max() + 1) / height)],
        center_xy_legacy=[float(xs.mean() / max(1, width - 1)), float(ys.mean() / max(1, height - 1))],
        bbox_xyxy_legacy=[float(xs.min() / max(1, width - 1)), float(ys.min() / max(1, height - 1)),
                          float(xs.max() / max(1, width - 1)), float(ys.max() / max(1, height - 1))],
        area_ratio=float(mask.mean()),
    )


def depth_observation(mask, depth):
    resized = np.asarray(Image.fromarray(mask.astype("uint8")).resize(
        (depth.shape[1], depth.shape[0]), Image.Resampling.NEAREST,
    )).astype(bool)
    valid = resized & np.isfinite(depth) & (depth > .5) & (depth < 65000.)
    values = depth[valid]
    return dict(
        mean=float(values.mean()) if len(values) else None,
        median=float(np.median(values)) if len(values) else None,
        p10=float(np.percentile(values, 10)) if len(values) else None,
        p90=float(np.percentile(values, 90)) if len(values) else None,
        valid_count=int(len(values)), valid_ratio=float(valid.sum() / max(1, resized.sum())),
        unit="prediction_units", frame="camera_depth",
    )


def mask_aggregation_policy():
    return dict(version="legacy_role_mask_union", operation="logical_or_all_nonempty_masks_per_description",
                best_instance_selection=False, empty_masks="excluded", zero_nonempty_masks="missing",
                instance_disambiguation=False, historical_instance_count="unverified")


def build_evidence(spec, objects, predictions, image_size, depth=None, depth_source=None):
    width, height = image_size
    evidence = dict(
        schema="relation_cues", task=spec.to_record(), status="ok", objects=[], observations=[],
        limitations=[], source=dict(mask="sam3_prediction", depth=depth_source, uses_gt=False,
                                     mask_aggregation=mask_aggregation_policy()),
        coordinates=dict(frame="image", origin="top_left", x="right", y="down", unit="normalized"),
    )
    depth_enabled = depth is not None and spec.family in {"depth", "direction", "size", "vertical"}
    if spec.family in {"depth", "direction", "vertical", "size"}:
        evidence["limitations"].append("Image coordinates and mask sizes are not world height, object heading, physical size or ground-plane bearing.")
    if spec.frame in {"object_facing", "world", "unspecified"}:
        evidence["limitations"].append(f"Requested frame is {spec.frame}; image-coordinate observations do not establish that reference frame.")
    if depth_enabled:
        evidence["limitations"].append("Depth is an uncalibrated prediction of visible surfaces, not object-center distance or world coordinates; no metric units are claimed.")
    elif spec.family == "depth":
        evidence["limitations"].append("No depth observation was requested or available; infer depth order only from visual evidence.")
    effective_regions = []
    render_masks = []
    for obj in objects:
        prediction = predictions.get(obj["id"], {})
        masks = np.asarray(prediction.get("masks", np.zeros((0, height, width), dtype=bool)))
        if masks.ndim != 3 or masks.shape[1:] != (height, width):
            raise ValueError("SAM masks must match the original RGB canvas")
        masks = masks.astype(bool)
        indices = [i for i, mask in enumerate(masks) if mask.any()]
        scores = prediction.get("scores", [])
        historical = prediction.get("identity") == "historical_region_instance_count_unverified"
        status = "missing" if not indices else "historical_region" if historical else "unique" if len(indices) == 1 else "union"
        record = dict(obj, status=status, instances=[], source_mask_count=len(masks), nonempty_mask_count=len(indices),
                      instance_count_verified=not historical, source_masks=[],
                      aggregation=dict(operation="logical_or_all_nonempty_masks_per_description", source_indices=indices,
                                       best_instance_selection=False, instance_disambiguation=False))
        for index in indices:
            score = scores[index] if index < len(scores) else None
            if score is not None:
                score = float(score)
                if not np.isfinite(score):
                    score = None
            record["source_masks"].append(dict(index=index, score=score, area_pixels=int(masks[index].sum()),
                                               mask_pixel_sha256=hashlib.sha256(masks[index].tobytes()).hexdigest()))
        evidence["objects"].append(record)
        if not indices:
            evidence["status"] = "partial"
            evidence["limitations"].append(f"{obj['id']}: missing; no nonempty predicted mask region.")
            continue
        mask = np.any(masks[indices], axis=0)
        region_id = f"{obj['id']}:union" if len(indices) > 1 else f"{obj['id']}:region" if historical else f"{obj['id']}:{indices[0] + 1}"
        region = dict(id=region_id, kind="union_region" if len(indices) > 1 else "historical_region" if historical else "single_mask_region",
                      image=image_observation(mask), score=record["source_masks"][0]["score"] if len(indices) == 1 else None,
                      mask_pixel_sha256=hashlib.sha256(mask.tobytes()).hexdigest())
        if depth_enabled:
            region["depth"] = depth_observation(mask, depth)
            if region["depth"]["median"] is None:
                evidence["status"] = "partial"
                evidence["limitations"].append(f"{region_id}: no valid depth pixels on the prediction canvas.")
        record["instances"].append(region)
        render_masks.append((region_id, mask))
        effective_regions.append((record, mask))
        if len(indices) > 1 or historical:
            evidence["status"] = "partial"
            evidence["limitations"].append(f"{obj['id']}: legacy union of {len(indices)} nonempty mask regions; may merge distinct objects; no instance disambiguation or best-mask selection.")
    for (first, mask_a), (second, mask_b) in itertools.combinations(effective_regions, 2):
        if first["role"] != "reference" and second["role"] == "reference":
            first, second, mask_a, mask_b = second, first, mask_b, mask_a
        a, b = first["instances"][0], second["instances"][0]
        pair = dict(objects=[a["id"], b["id"]], frame="image", unit="normalized",
                    delta_convention="second_minus_first", kind="image_displacement",
                    value=[b["image"]["center_xy_legacy"][i] - a["image"]["center_xy_legacy"][i] for i in (0, 1)],
                    normalization="legacy_center_Wminus1_Hminus1")
        evidence["observations"].append(pair)
        if spec.family == "direction" and spec.frame == "image":
            right, down = pair["value"][0] * max(1, width - 1), pair["value"][1] * max(1, height - 1)
            if np.hypot(right, down) > 1e-8:
                evidence["observations"].append(dict(kind="image_bearing", objects=pair["objects"], frame="image_up_right",
                                                     unit="degrees", convention="second_minus_first; clockwise from image up",
                                                     value=float(np.degrees(np.arctan2(right, -down)))))
        if spec.family == "overlap":
            intersection = int((mask_a & mask_b).sum())
            evidence["observations"].append(dict(
                objects=pair["objects"], kind="mask_overlap", frame="image", unit="ratio",
                value=dict(iou=intersection / int((mask_a | mask_b).sum()),
                           fraction_first=intersection / int(mask_a.sum()), fraction_second=intersection / int(mask_b.sum())),
            ))
        if spec.family == "size":
            aa, bb = a["image"]["bbox_xyxy_legacy"], b["image"]["bbox_xyxy_legacy"]
            values = dict(area=b["image"]["area_ratio"] / a["image"]["area_ratio"])
            for axis, offset in (("width", 0), ("height", 1)):
                if aa[offset + 2] > aa[offset]:
                    values[axis] = (bb[offset + 2] - bb[offset]) / (aa[offset + 2] - aa[offset])
            evidence["observations"].append(dict(
                objects=pair["objects"], kind="apparent_size_ratio", frame="image", unit="ratio",
                value=values,
                convention="second_over_first; apparent extents only",
            ))
        if depth_enabled and a["depth"]["mean"] is not None and b["depth"]["mean"] is not None:
            evidence["observations"].append(dict(
                objects=pair["objects"], kind="visible_surface_depth_mean_ratio", frame="camera_depth", unit="ratio",
                value=b["depth"]["mean"] / a["depth"]["mean"], convention="second_over_first", statistic="mean",
            ))
            evidence["observations"].append(dict(
                objects=pair["objects"], kind="visible_surface_depth_ratio", frame="camera_depth", unit="ratio",
                value=b["depth"]["median"] / a["depth"]["median"], convention="second_over_first", statistic="median", diagnostic_only=True,
            ))
    if not render_masks:
        evidence["status"] = "failed"
    return evidence, render_masks


def render_overlay(image, masks):
    overlay = image.copy().convert("RGB")
    draw = ImageDraw.Draw(overlay)
    for index, (instance_id, mask) in enumerate(masks):
        color = COLORS[index % len(COLORS)]
        binary = Image.fromarray(mask.astype("uint8") * 255)
        eroded = binary.filter(ImageFilter.MinFilter(3))
        outline = Image.fromarray(np.asarray(binary) - np.asarray(eroded))
        overlay.paste(color, mask=outline)
        box = image_observation(mask)["bbox_xyxy"]
        x, y = int(box[0] * image.width), int(box[1] * image.height)
        label_box = draw.textbbox((x, y), instance_id)
        draw.rectangle(label_box, fill=(0, 0, 0))
        draw.text((x, y), instance_id, fill=color)
    return overlay

