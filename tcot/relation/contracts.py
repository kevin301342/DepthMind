from __future__ import annotations

import math

INTENT_PROMPT_VERSION = "model_name_only_cached_targets"
CUE_PROFILE = "legacy_raw"
LEGACY_RELATION_CUE_PROFILE = "legacy_tcot_routed_payload_v2"
EXPLICIT_DEPTH_CUE_PROFILE = "role_explicit_camera_depth_consistency"
MINIMAL_RELATION_CUE_PROFILE = "minimal_vertical_depth_payload"
LEGACY_DEPTH_RULE_PROFILE = "legacy_tcot_depth_rules_draft_fusion"
LEGACY_DEPTH_ORDER_RULE = (
    "Smaller camera depth means nearer/in front and larger camera depth "
    "means farther/behind only for a camera-relative comparison of correctly "
    "identified objects. Object-facing front/behind needs orientation that "
    "these measurements do not supply. Image y is not camera depth. If "
    "the requested frame cannot be established, copy the independent answer unchanged."
)
LEGACY_PRESERVATION_RULE = (
    "If the selected object, boolean conclusion or clock direction does not "
    "need changing, COPY THE INDEPENDENT ANSWER EXACTLY, including its existing "
    "object description and sentence form. Do not shorten, paraphrase, add an "
    "explanation, or normalize it just to fit a new style. The correction "
    "contract applies only when a genuine answer change is justified."
)
LEGACY_BOOLEAN_CORRECTION_CONTRACT = (
    "If the conclusion must change, answer Yes or No for the exact original "
    "assertion. Do not add a new explanation or reverse the subject/reference."
)

RELATION_CUE_CONTRACTS = {
    "horizontal_position": (
        "image: compare legacy-normalized mask center X, increasing right. "
        "camera/unspecified: camera_lateral_displacement is mean camera X(target)-X(reference), "
        "positive right; median is a sensitivity diagnostic, left_coordinate=-X. "
        "Depth alone does not decide screen left/right. Object-facing/world axes need unavailable pose."
    ),
    "vertical_position": (
        "image only for an explicit screen/image vertical-position request: smaller mask center Y is above. "
        "Physical elevation: estimated_plane_height_difference compares MEAN of individually projected "
        "visible points along the estimated up normal, target-reference. Positive means higher. "
        "Use the plane guard band; image Y, camera depth, object height and top edges are not this cue."
    ),
    "depth_order": (
        "visible_surface_depth_mean_ratio and per-instance depth.mean compare camera-Z means. "
        "Smaller mean means nearer only in a camera-relative interpretation; this is not Euclidean "
        "range, world order or object-facing front/back. Median/p10/p90 are diagnostics."
    ),
    "size_comparison": (
        "Mask bbox width/height/area ratios are APPARENT extents only. No physical size or volume "
        "reconstruction is supplied. For physical comparisons these support localization, not a "
        "numeric override of visual reasoning. No camera-XYZ extent is a physical-size cue."
    ),
    "width_comparison": "Apparent mask bbox width is not physical object width; physical-width comparison remains visual unless independently supported.",
    "height_comparison": "Apparent mask bbox height is not object height; estimated-plane centroid elevation is not object height either.",
    "length_comparison": "Apparent mask bbox extent is not full object length; do not interpret camera Z span as object length.",
    "direction": (
        "For 'at A, find B', reference=A and target=B; retain camera heading, not A's own facing. "
        "camera/ground/unspecified use the legacy pitch-only background-plane basis: "
        "forward=normalize([0,n_z,-n_y]), left=[-1,0,0], without roll/world-yaw correction. "
        "Project POINTS before mean/median. relative_forward_left_vector is the MEAN target-reference "
        "displacement. An explicit camera reference keeps the true camera origin; estimating up "
        "does not replace the observer. Missing pitch cannot be replaced by uncorrected camera bearing. "
        "Image direction is image-up/right only when explicitly requested."
    ),
    "angle": "Angular geometry must use the requested frame and ordered object pair; no object orientation or world yaw is supplied.",
    "overlap": "mask_overlap is image-mask IoU and inclusion fractions; it does not establish hidden 3D contact.",
    "containment": "mask_overlap inclusion fractions describe image-mask containment, not guaranteed physical containment.",
    "other_relation": "No task-specific relation computation is defined; do not use unrelated numeric observations as an answer.",
}
CLOCK_CONTRACT = (
    "Clock direction follows the legacy Open3DVQA interpretation: +forward=12, right=3, backward=6, left=9. "
    "For forward/left vector, theta=(round(degrees(atan2(-left,forward)),2)+360)%360; "
    "use floor(theta/30), writing sector 0 as 12, not nearest-hour rounding. "
    "A counterclockwise bearing must be converted to clockwise theta before this rule. "
    "This is an answer-interpretation convention, not a supplied clock answer or a scoring method."
)


def cue_contract(spec, legacy_relation_cues=False, explicit_depth_cues=False):
    if explicit_depth_cues and spec.intent == "depth_order":
        text = (
            "objects.subject is the question target; objects.reference is its comparison object. "
            "depth_mean/depth_median measure visible surface camera Z, not metric distance. "
            "comparison.subject_minus_reference_mean_depth is subject minus reference: negative means subject nearer. "
            "Camera-depth ordering is NOT a front/behind answer. Check the original question and RGB. "
            "Only consider correcting the draft when comparison.eligible_to_check_draft is true: "
            "reference_frame is camera, mean/median order agrees, and each object has one nonempty "
            "predicted mask with valid depth support. Otherwise copy the draft unchanged. "
            "A small normalized_depth_difference is weak separation, not confidence; no calibrated threshold is supplied. "
            "Even eligible cues require visual confirmation of object binding."
        )
    elif legacy_relation_cues and spec.intent == "vertical_position" and spec.frame != "image":
        text = (
            "objects.subject/reference z_mean, z_median, z_p10 and z_p90 are visible-point heights along "
            "coordinate_frame=estimated_background_plane_z_up, not camera Z or image Y. "
            "comparison.subject_minus_reference_z is subject z_mean minus reference z_mean. "
            "Positive means subject higher; use comparison.guard_band and ground_estimation diagnostics. "
            "These are visible centroid elevations, not object size or top-edge height."
        )
    elif spec.intent == "depth_order" and legacy_relation_cues:
        text = (
            "Use objects.subject/reference depth_mean and valid_depth_ratio, with normalized mask center/bbox only for object binding. "
            "Compare camera-Z means: smaller means nearer only in a camera-relative interpretation. "
            "This is not Euclidean range, world order or object-facing front/back."
        )
    else:
        text = RELATION_CUE_CONTRACTS.get(spec.intent, "No relation cue contract is defined for this metric request.")
    if spec.answer_type == "clock":
        text += " " + CLOCK_CONTRACT
    return text


def legacy_cues_enabled(spec, evidence):
    return (spec.intent in {"vertical_position", "depth_order"}
            and (evidence.get("source") or {}).get("legacy_relation_cues") == LEGACY_RELATION_CUE_PROFILE)


def task_evidence_view(spec, evidence):
    kinds = {
        "horizontal_position": {"image_displacement"} if spec.frame == "image" else {"camera_lateral_displacement"},
        "vertical_position": {"image_displacement"} if spec.frame == "image" else {"estimated_plane_height_difference"},
        "depth_order": {"visible_surface_depth_mean_ratio", "visible_surface_depth_ratio"},
        "size_comparison": {"apparent_size_ratio"}, "width_comparison": {"apparent_size_ratio"},
        "height_comparison": {"apparent_size_ratio"}, "length_comparison": set(),
        "direction": {"image_bearing"} if spec.frame == "image" else {"relative_forward_left_vector", "relative_bearing"},
        "angle": {"relative_bearing", "image_bearing"},
        "overlap": {"mask_overlap"}, "containment": {"mask_overlap"},
    }.get(spec.intent, set())
    observations = []
    for observation in evidence.get("observations", []):
        if observation.get("kind") not in kinds:
            continue
        if spec.frame in {"world", "object_facing"}:
            continue
        if spec.intent in {"direction", "angle"}:
            expected_frame = "image_up_right" if spec.frame == "image" else "predicted_pitch_only_camera_heading"
            if observation.get("frame") != expected_frame:
                continue
        if spec.intent == "depth_order" and spec.frame not in {"camera", "unspecified"}:
            continue
        if spec.intent in {"overlap", "containment"} and spec.frame not in {"image", "unspecified"}:
            continue
        item = dict(observation)
        if spec.intent in {"width_comparison", "height_comparison"}:
            axis = "width" if spec.intent == "width_comparison" else "height"
            item["value"] = {axis: observation["value"][axis]} if axis in observation.get("value", {}) else {}
        observations.append(item)
    objects = []
    for obj in evidence.get("objects", []):
        instances = []
        for instance in obj.get("instances", []):
            item = {key: value for key, value in instance.items() if key != "depth" or spec.intent == "depth_order"}
            instances.append(item)
        objects.append(dict(obj, instances=instances))
    return dict(evidence, objects=objects, observations=observations, cue_contract=cue_contract(spec),
                cue_view="selected_intent_only", unfiltered_observation_count=len(evidence.get("observations", [])))


def _legacy_vertical_payload(spec, evidence, view):
    heights = [item for item in view["observations"]
               if item.get("kind") == "estimated_plane_height_difference" and item.get("status", "ok") == "ok"]
    if len(heights) != 1:
        return dict(status="unavailable", reason="no_unique_applicable_height_pair")
    observation = heights[0]
    diagnostics = observation["diagnostics"]
    instances = {instance["id"]: (obj, instance) for obj in evidence.get("objects", [])
                 for instance in obj.get("instances", [])}
    coverage = {item["objects"][0]: item["diagnostics"]["valid_ratio"]
                for item in evidence.get("observations", []) if item.get("kind") == "visible_surface_center_xyz"}
    objects = {}
    for object_id, field in zip(observation["objects"], ("first_height", "second_height")):
        if object_id == "camera" and spec.reference_is_camera:
            role, prompt, ratio = "reference", "camera", None
            definition = "Explicit camera origin, not a segmented object or the estimated plane origin."
        else:
            obj, instance = instances[object_id]
            role, prompt = obj["role"], obj.get("description", obj["id"])
            ratio = coverage.get(object_id, (instance.get("depth") or {}).get("valid_ratio"))
            definition = "Mean of visible masked predicted 3D points, not physical extent or complete-object center."
        if role not in {"subject", "reference"} or role in objects:
            return dict(status="unavailable", reason="non_unique_subject_reference_height_binding")
        statistics = diagnostics[field]
        objects[role] = dict(prompt=prompt, **{"z_" + key: statistics[key] for key in ("mean", "median", "p10", "p90")},
                             valid_depth_ratio=ratio, definition=definition)
    if set(objects) != {"subject", "reference"}:
        return dict(status="unavailable", reason="missing_subject_reference_height_binding")
    difference = objects["subject"]["z_mean"] - objects["reference"]["z_mean"]
    guard_band = diagnostics["guard_band"]
    if not math.isfinite(difference) or abs(difference) <= guard_band:
        return dict(status="unavailable", reason="vertical_order_below_plane_resolution")
    return dict(
        coordinate_frame="estimated_background_plane_z_up",
        ground_estimation=dict(normal_camera=diagnostics["normal_camera"], inlier_fraction=diagnostics["inlier_fraction"],
                               normal_disagreement_deg=diagnostics["normal_disagreement_deg"],
                               limitation="Lower-image dominant plane and camera-up prior; not a certified ground/gravity estimate. Roofs/slopes may remain.",
                               unit="predicted_depth_units"),
        objects=objects,
        comparison=dict(subject_minus_reference_z=difference,
                        ordering="subject_higher" if difference > guard_band else "reference_higher",
                        guard_band=guard_band, unit="predicted_depth_units"),
    )


def explicit_depth_cues_enabled(spec, evidence):
    return (spec.intent == "depth_order"
            and (evidence.get("source") or {}).get("depth_order_cue_profile") == EXPLICIT_DEPTH_CUE_PROFILE)


def _explicit_depth_payload(spec, evidence):
    objects = evidence.get("explicit_depth_objects", {})
    comparison = dict(subject_minus_reference_mean_depth=None, normalized_depth_difference=None,
                      ordering_by_mean="unavailable", ordering_by_median="unavailable",
                      mean_median_order_agrees=False, single_regions=False, eligible_to_check_draft=False)
    if set(objects) == {"subject", "reference"}:
        subject, reference = objects["subject"], objects["reference"]
        values = [obj.get(key) for obj in (subject, reference) for key in ("depth_mean", "depth_median")]
        valid = all(isinstance(value, (int, float)) and not isinstance(value, bool) and
                    math.isfinite(value) and value > 0 for value in values)
        if valid:
            difference = subject["depth_mean"] - reference["depth_mean"]
            median_difference = subject["depth_median"] - reference["depth_median"]
            def order(value):
                return "subject_nearer_camera" if value < 0 else "reference_nearer_camera" if value > 0 else "tie_at_reported_precision"
            mean_order, median_order = order(difference), order(median_difference)
            agrees = difference * median_difference > 0
            single = all(obj.get("nonempty_mask_count") == 1 for obj in objects.values())
            supported = all(obj.get("valid_depth_count", 0) > 0 for obj in objects.values())
            comparison.update(subject_minus_reference_mean_depth=difference,
                              normalized_depth_difference=difference / max(subject["depth_mean"], reference["depth_mean"]),
                              ordering_by_mean=mean_order, ordering_by_median=median_order,
                              mean_median_order_agrees=agrees, single_regions=single,
                              eligible_to_check_draft=spec.frame == "camera" and agrees and single and supported)
    return dict(evidence_type="role_explicit_camera_depth", reference_frame=spec.frame,
                coordinate_frame="camera_z_forward", unit="predicted_depth_units",
                objects=objects, comparison=comparison, localization_verified=False,
                limitation="Mask count does not certify instance identity. Percentiles describe visible depth spread, not confidence intervals. No object heading or world pose is provided.")


def minimal_relation_cues_enabled(spec, evidence):
    return (spec.intent in {"vertical_position", "depth_order"}
            and (evidence.get("source") or {}).get("minimal_relation_cue_profile") == MINIMAL_RELATION_CUE_PROFILE)


def minimal_relation_contract(spec):
    roles = "subject is the question target; reference is its comparison object. "
    if spec.intent == "depth_order":
        return roles + (
            "depth_mean is visible-surface camera Z: smaller means nearer the camera, not object-facing front/back. "
            "If reference_frame is unspecified, the question did not specify viewing/facing axes; do not silently assume camera. "
            "Use RGB and the original question to interpret front/behind; keep the draft if the cue is inconclusive."
        )
    if spec.frame == "image":
        return roles + "center_y_normalized increases downward: smaller means above in the image, not higher physical elevation."
    return roles + (
        "z_mean is visible centroid elevation along an estimated background-plane up axis, not image Y or object height. "
        "subject_minus_reference_z is subject minus reference; positive means higher along that axis. "
        "Use the unchanged guard_band; the plane is not certified gravity. "
        "unspecified means the question did not establish a frame; keep the draft when RGB or the cue is inconclusive."
    )


def _minimal_relation_payload(spec, evidence, view):
    payload = dict(status=evidence["status"], reference_frame=spec.frame, unit="predicted_depth_units")
    if spec.intent == "vertical_position" and spec.frame != "image":
        original = _legacy_vertical_payload(spec, evidence, view)
        if original.get("status") == "unavailable":
            return dict(payload, **original)
        payload.update(coordinate_frame=original["coordinate_frame"],
                       objects={role: {key: obj[key] for key in ("prompt", "z_mean")}
                                for role, obj in original["objects"].items()},
                       comparison={key: original["comparison"][key] for key in ("subject_minus_reference_z", "guard_band")})
        return payload
    objects = evidence.get("legacy_compact_objects", {})
    if spec.intent == "depth_order":
        payload.update(coordinate_frame="camera_z_forward",
                       objects={role: {key: obj[key] for key in ("prompt", "depth_mean", "valid_depth_ratio") if key in obj}
                                for role, obj in objects.items() if role in {"subject", "reference"}})
    else:
        payload.update(coordinate_frame="image_y_down", unit="normalized_image_coordinate",
                       objects={role: dict(prompt=obj["prompt"], center_y_normalized=obj["center_xy_normalized"][1])
                                for role, obj in objects.items() if role in {"subject", "reference"}})
    return payload


def fusion_evidence_payload(spec, evidence):
    view = task_evidence_view(spec, evidence)
    if minimal_relation_cues_enabled(spec, evidence):
        return _minimal_relation_payload(spec, evidence, view)
    if explicit_depth_cues_enabled(spec, evidence):
        return _explicit_depth_payload(spec, evidence)
    if not legacy_cues_enabled(spec, evidence):
        return view
    if spec.intent == "vertical_position" and spec.frame != "image":
        return _legacy_vertical_payload(spec, evidence, view)
    objects = evidence.get("legacy_compact_objects", {})
    prompt_cues = []
    for role in ("subject", "reference"):
        obj = objects.get(role)
        if not obj:
            continue
        pieces = [f"{role}='{obj['prompt']}'"]
        pieces.extend(f"{key}={obj[key]}" for key in (
            "center_xy_normalized", "bbox_xyxy_normalized", "depth_mean", "valid_depth_ratio") if key in obj)
        prompt_cues.append("- " + ", ".join(pieces) + ".")
    source = evidence.get("source") or {}
    return dict(name="relation_evidence", status=evidence["status"], evidence_type="object_geometry",
                objects=objects, prompt_cues=prompt_cues,
                source=source.get("legacy_payload_source", dict(uses_gt=False, mask_source="sam3")))


def parsing_contract_prompt(include_cue_details=True):
    return (
        "Tool-internal interpretation contract; the first-turn model supplies only name. "
        "Parse the QUESTION's answer format inside the selected tool (without solving it): "
        "'Does/Is/Can you confirm whether ...?' asks boolean; 'Which/Who/Which one/Between A and B, "
        "which ...?' asking for an object requires object_choice, NEVER boolean. A numeric MCQ asks "
        "metric/question_defined, not object_choice merely because its answer is an option. "
        "Only a clock-direction request uses clock; an object-position choice with 'which' does not. "
        "'Where will you find B if at A?' is a relative clock-direction task in this protocol.\n"
        "Interpret relation words OUTSIDE object descriptions: 'tall lamp on the left' inside a name "
        "does not make a width question a height/left task. Higher/lower POSITION is vertical_position; "
        "taller/shorter OBJECT HEIGHT is height_comparison.\n"
        "Choose the reference frame from the requested relation, NOT from the scene being real-world. "
        "world is ONLY for explicitly stated global/compass axes (north/east etc.), never a default "
        "for buildings, physical size or elevation. object_facing is ONLY for an explicitly stated "
        "object heading/facing. Do not invent heading from appearance or a question answer.\n"
        "For explicitly requested screen/image/pixel position, use image. The word 'appears' alone "
        "does not establish an image frame under the legacy relation convention. For viewer/camera "
        "3D relationships use camera. Generic left/right without a specified frame uses unspecified, "
        "allowing camera-aligned lateral cues while retaining the uncertainty. Above/below/higher/lower "
        "without an explicit screen/image request is NOT automatically image Y: use unspecified for "
        "physical elevation; ground only if the question explicitly establishes ground/up. Generic "
        "size comparisons use unspecified, not world. Front/behind without stated viewing/facing "
        "axes uses unspecified; do not guess object_facing.\n"
        "For 'at A, find B', target=B, reference=A, frame=unspecified unless a ground/image/world "
        "frame is explicitly stated. Changing the origin to A retains camera heading; it does not "
        "supply A's facing. A camera frame does not replace a missing physical reference with camera. "
        "Use reference='camera' only when the observer is explicitly the reference in the question. "
        "Never replace you/camera with ground or sky merely because elevation needs an up axis. "
        "If the question genuinely omits a reference, use null; do not repeat the target.\n"
        "Cue compatibility is not a reason to rewrite the question: unsupported world/object_facing "
        "requests remain unsupported.\n" +
        ("The available cue meanings are:\n" + "\n".join(f"- {intent}: {text}" for intent, text in RELATION_CUE_CONTRACTS.items()) + "\n"
         if include_cue_details else "")
    )
