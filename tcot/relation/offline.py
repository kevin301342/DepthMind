from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from tcot.relation.geometry import GeometryPolicy, compute_geometry
from tcot.relation.grounding import build_evidence, image_observation, mask_aggregation_policy, render_overlay
from tcot.relation.contracts import EXPLICIT_DEPTH_CUE_PROFILE, LEGACY_RELATION_CUE_PROFILE, MINIMAL_RELATION_CUE_PROFILE


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text or "").casefold())).strip().removeprefix("the ")


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


class AssetIdentityError(ValueError):
    pass


def verify(path, expected):
    if expected and digest(path) != expected:
        raise AssetIdentityError(f"Raw asset fingerprint mismatch: {path}")


def safe_relative(value):
    path = Path(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Expected a safe dataset-relative path")
    return path


def legacy_compact_objects(objects, predictions, depth, include_depth_diagnostics=False):
    result = {}
    for obj in objects:
        prediction = predictions.get(obj["id"])
        if prediction is None:
            continue
        masks = prediction["native_masks"]
        if not len(masks):
            continue
        mask = np.any(masks.astype(bool), axis=0)
        if depth is not None:
            mask = np.asarray(Image.fromarray(mask.astype("uint8")).resize(
                (depth.shape[1], depth.shape[0]), Image.Resampling.NEAREST)).astype(bool)
        if not mask.any():
            continue
        image = image_observation(mask)
        item = dict(role=obj["role"], prompt=obj["description"],
                    center_xy_normalized=[round(value, 4) for value in image["center_xy_legacy"]],
                    bbox_xyxy_normalized=[round(value, 4) for value in image["bbox_xyxy_legacy"]])
        if depth is not None:
            valid = mask & np.isfinite(depth) & (depth > .5) & (depth < 65000.)
            values = depth[valid]
            item["valid_depth_ratio"] = round(float(valid.sum() / mask.sum()), 4)
            if len(values):
                item["depth_mean"] = round(float(values.mean()), 3)
        if include_depth_diagnostics:
            item["nonempty_mask_count"] = int(np.count_nonzero(np.any(masks, axis=(1, 2))))
            item["valid_depth_count"] = int(len(values)) if depth is not None else 0
            if depth is not None and len(values):
                item.update(depth_median=round(float(np.median(values)), 3),
                            depth_p10=round(float(np.percentile(values, 10)), 3),
                            depth_p90=round(float(np.percentile(values, 90)), 3))
        if obj["role"] in result:
            raise ValueError("Legacy payload requires a unique object per subject/reference role")
        result[obj["role"]] = item
    return result


class OfflineRelationTool:
    def record(self, sample):
        entry = self.entries.get(str(sample["id"]))
        if not entry:
            raise ValueError("No raw mask index entry for this question")
        if (entry["dataset"], entry["scene"]) != (sample["dataset"], sample["scene"]):
            raise ValueError("Raw mask dataset/scene binding mismatch")
        if not entry["question"] or normalize(entry["question"]) != normalize(sample["question"]):
            raise ValueError("Raw mask question binding mismatch")
        if entry["image_name"] and entry["image_name"] != sample.get("image_name"):
            raise ValueError("Raw mask image binding mismatch")
        verify(sample["rgb_path"], entry["rgb_sha256"])
        return entry

    def mask_path(self, obj):
        path = Path(obj["mask_path"])
        return path.resolve() if path.is_absolute() else (self.index_path.parent / path).resolve()

    def load_mask(self, obj, image_size, preserve_native=False):
        path = self.mask_path(obj)
        verify(path, obj.get("mask_sha256"))
        with np.load(path, allow_pickle=False) as data:
            if "cache_config" in data:
                settings = json.loads(str(data["cache_config"].item()))
                if settings.get("uses_gt_masks") is True or settings.get("uses_gt") is True:
                    raise AssetIdentityError("GT mask cache is not permitted")
            if "prompt" in data and normalize(str(data["prompt"].item())) != normalize(obj["prompt"]):
                raise AssetIdentityError("Mask prompt identity mismatch")
            if "masks" in data:
                masks, identity = data["masks"], "separate_predicted_instances"
            elif "mask" in data:
                masks, identity = data["mask"], "historical_region_instance_count_unverified"
            else:
                raise ValueError("Missing raw mask pixels")
            source_array_shape = list(masks.shape)
            source_array_key = "masks" if "masks" in data else "mask"
            if masks.ndim == 2:
                masks = masks[None]
                identity = "historical_region_instance_count_unverified"
            if masks.ndim != 3 or not np.isfinite(masks).all():
                raise ValueError("Raw masks must be finite 2D pixels or separate 3D instances")
            scores = data["scores"].reshape(-1).tolist() if "scores" in data else []
        native = masks if preserve_native else None
        masks = np.stack([np.asarray(Image.fromarray(mask.astype(bool).astype("uint8")).resize(image_size, Image.Resampling.NEAREST)).astype(bool)
                          for mask in masks]) if len(masks) else np.zeros((0, image_size[1], image_size[0]), bool)
        result = dict(masks=masks, scores=scores, identity=identity, path=str(path), sha256=digest(path),
                      source_array_shape=source_array_shape, source_array_key=source_array_key)
        if preserve_native:
            result["native_masks"] = native
        return result

    def parse_task(self, name, sample, max_objects=4):
        from tcot.question_parser import PARSER_VERSION, parse_question

        if name not in {"relation", "metric"}:
            raise ValueError("Choose relation or metric")
        try:
            if not sample or not sample.get("question"):
                raise ValueError("missing_question")
            entry = self.record(sample)
            if entry["target_error"]:
                raise ValueError(entry["target_error"])
            request, parsing = parse_question(sample["question"], name, max_objects,
                                              predicted_objects=entry["predicted_objects"])
            parsing["object_index"] = str(self.index_path)
            parsing["identity_checked"] = True
            return request, parsing
        except (OSError, ValueError, KeyError) as error:
            return None, dict(version=PARSER_VERSION, source="selected_tool_internal_question_grammar", selected_tool=name,
                              status="unmatched", reason=str(error), object_source="existing_prediction_index",
                              question_object_extraction=False, cached_relation_types_used=False,
                              uses_question_name=False, uses_gt=False, modifies_tool_choice=False)

    def run(self, image_path, image, selection, max_objects=4, tool_depth_path=None, sample=None):
        from tcot.schema import spec_from_request

        if selection != {"name": "relation"}:
            raise ValueError("Relation accepts only its name-only tool selection")
        request, classification = self.parse_task("relation", sample, max_objects)
        if request is None:
            return dict(schema="relation_cues", name="relation", task=None, tool_request=None, status="failed", objects=[],
                        observations=[], limitations=["Relation grammar unavailable: " + classification["reason"]],
                        question_parsing=classification, relation_classification=classification,
                        source=dict(uses_gt=False, raw_assets_read=False)), None
        spec = spec_from_request(request)
        try:
            evidence, overlay = self._run_resolved(image, request, spec, sample, classification)
            evidence.update(tool_request=request, question_parsing=classification)
            return evidence, overlay
        except AssetIdentityError:
            raise
        except (OSError, ValueError, KeyError) as error:
            return dict(schema="relation_cues", name="relation", task=spec.to_record(), tool_request=request, status="failed",
                        objects=[], observations=[], limitations=[f"Tool unavailable: {error}"],
                        question_parsing=classification, relation_classification=classification, source=dict(uses_gt=False)), None

    def vertical_stage_evidence(self, sample, request):
        import tcot.relation.vertical_geometry as vertical_geometry

        try:
            entry = self.record(sample)
            objects = request["objects"]
            if len(objects) != 2 or {obj["role"] for obj in objects} != {"subject", "reference"}:
                raise ValueError("Vertical stage requires two resolved object roles")
            depth, k, valid, source = self.load_depth(sample)
            if k is None or np.shape(k) != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
                raise ValueError("Vertical stage requires valid native intrinsics")
            masks, prompts, assets = {}, {}, {}
            for obj in objects:
                matches = {str(self.mask_path(item)): item for item in entry["objects"]
                           if normalize(item["prompt"]) == normalize(obj["description"])}
                if len(matches) != 1:
                    raise ValueError("Vertical stage requires a unique raw mask path per object")
                prediction = self.load_mask(next(iter(matches.values())), (depth.shape[1], depth.shape[0]), preserve_native=True)
                native = prediction["native_masks"]
                if not len(native) or not np.any(native):
                    raise ValueError("Vertical stage requires nonempty masks for both objects")
                role = obj["role"]
                masks[role] = vertical_geometry.resize_mask(np.any(native.astype(bool), axis=0), depth.shape)
                prompts[role] = obj["description"]
                assets[role] = dict(path=prediction["path"], sha256=prediction["sha256"])
            result = vertical_geometry.build_evidence(depth, k, valid, masks, prompts)
            result["source"] = dict(uses_gt=False, depth=source, masks=assets, mask_aggregation=self.mask_aggregation)
            return result
        except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
            return dict(status="failed", reason=f"vertical_stage_unavailable: {error}", source=dict(uses_gt=False))

    def _run_resolved(self, image, request, spec, sample, classification):
        entry = self.record(sample)
        predictions, issues = {}, []
        for obj in request["objects"]:
            matches = [item for item in entry["objects"] if normalize(item["prompt"]) == normalize(obj["description"])]
            unique_paths = {str(self.mask_path(item)): item for item in matches}
            if len(unique_paths) != 1:
                issues.append(f"{obj['id']}: no unique raw mask path for this description")
                continue
            try:
                compact = ((self.explicit_depth_cues and spec.intent == "depth_order") or
                           (self.legacy_relation_cues and (spec.intent == "depth_order" or
                            (spec.intent == "vertical_position" and spec.frame == "image"))))
                predictions[obj["id"]] = self.load_mask(next(iter(unique_paths.values())), image.size, preserve_native=compact)
            except AssetIdentityError:
                raise
            except (OSError, ValueError, KeyError) as error:
                issues.append(f"{obj['id']}: raw mask unavailable ({error}); no precomputed summaries used")
        depth, k, valid, source = None, None, None, None
        if spec.family in {"depth", "direction", "vertical", "size", "lateral"}:
            try:
                depth, k, valid, source = self.load_depth(sample)
            except AssetIdentityError:
                raise
            except (OSError, ValueError, KeyError) as error:
                issues.append(f"Raw predicted depth unavailable ({error}); mask/image observations remain available")
        evidence, render_masks = build_evidence(spec, request["objects"], predictions, image.size, depth, source)
        regions, instance_objects = dict(render_masks), []
        for obj in evidence["objects"]:
            prediction = predictions.get(obj["id"])
            if prediction:
                obj["cache"] = dict(path=prediction["path"], sha256=prediction["sha256"], identity=prediction["identity"],
                                    source_array_key=prediction["source_array_key"], source_array_shape=prediction["source_array_shape"])
                if prediction["identity"] != "separate_predicted_instances":
                    issues.append(f"{obj['id']}: historical mask region may merge objects; instance count is unverified")
            for region in obj["instances"]:
                instance_objects.append(dict(id=region["id"], role=obj["role"]))
        if self.geometry and spec.family in {"lateral", "vertical", "direction", "size", "depth"}:
            try:
                observations, limitations = compute_geometry(spec, instance_objects, regions, depth, k, valid, self.policy)
                evidence["observations"].extend(observations)
                issues.extend(limitations)
            except (ValueError, np.linalg.LinAlgError) as error:
                issues.append(f"3D geometry unavailable: {error}; mask observations retained")
        evidence["relation_classification"] = classification
        evidence["limitations"].extend(issues)
        if any("missing" in issue or "unverified" in issue or "unavailable" in issue for issue in issues) and evidence["status"] == "ok":
            evidence["status"] = "partial"
        evidence["source"].update(mask="raw_sam3_prediction", mask_index=str(self.index_path),
                                    secondary_cues="computed_in_this_tool_call", precomputed_cues_used=False,
                                    object_descriptions="existing_prediction_index", question_object_extraction=False,
                                    geometry_policy=as_policy(self.policy), cue_profile=self.policy.cue_profile,
                                    compatibility="legacy_statistics_and_axes; per_description_mask_union; raw_recomputed")
        if self.legacy_relation_cues and spec.intent in {"vertical_position", "depth_order"}:
            evidence["source"]["legacy_relation_cues"] = LEGACY_RELATION_CUE_PROFILE
            if spec.intent == "depth_order" or spec.frame == "image":
                evidence["legacy_compact_objects"] = legacy_compact_objects(request["objects"], predictions, depth)
                evidence["source"]["legacy_payload_source"] = dict(
                    uses_gt=False, mask_source="sam3", depth_backend=self.depth_backend,
                    depth_path=source["path"] if source else None,
                    depth_root=str(self.depth_root) if self.depth_root else None, mask_index_size=len(self.entries))
        if self.explicit_depth_cues and spec.intent == "depth_order":
            evidence["source"]["depth_order_cue_profile"] = EXPLICIT_DEPTH_CUE_PROFILE
            evidence["explicit_depth_objects"] = legacy_compact_objects(request["objects"], predictions, depth,
                                                                         include_depth_diagnostics=True)
        if self.minimal_relation_cues and spec.intent in {"vertical_position", "depth_order"}:
            evidence["source"]["minimal_relation_cue_profile"] = MINIMAL_RELATION_CUE_PROFILE
        overlay = render_overlay(image, render_masks) if render_masks else None
        evidence["visualization"] = dict(kind="same_canvas_mask_contours" if overlay else "original_rgb", image_size_wh=list(image.size))
        if overlay:
            evidence["visualization"]["pixel_sha256"] = hashlib.sha256(overlay.tobytes()).hexdigest()
        return evidence, overlay


def as_policy(policy):
    from dataclasses import asdict

    return asdict(policy)
