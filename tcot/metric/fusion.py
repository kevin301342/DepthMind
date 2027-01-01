import json
import math
from tcot.metric.reports import unique_object

def positive(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def prior_messages(evidence, *, image=None):
    candidates = [{key: anchor[key] for key in ("class_name", "size_axis")} for anchor in evidence["anchors"]]
    prompt = (
        "Recall a typical full physical size in meters from general knowledge for each supplied class_name "
        "and size_axis. Length, width, height and thickness are different physical dimensions; estimate "
        "only the requested dimension. Do not invent an instance, subtype or visual evidence. "
        "If the category has no credible typical size for that axis, return null rather than a forced guess. "
        "Return one entry per candidate in exactly the supplied order, including repeated candidates. "
        "Output only JSON: {\"priors\":[{\"size_m\":null,\"reason\":\"brief dimension-specific assumption or rejection\"}]}. "
        "Replace null with a positive finite number when credible.\nCandidates:\n"
        + json.dumps(candidates, ensure_ascii=False)
    )
    if image is not None:
        prompt = prompt.replace('Do not invent an instance, subtype or visual evidence.',
                                'Use the original RGB as visual context; do not invent an instance or subtype.')
        return [
            {'role':'system', 'content':[{'type':'text', 'text':'Recall typical physical sizes from class and size axis with original RGB context. Output JSON only.'}]},
            {'role':'user', 'content':[{'type':'image', 'image':image}, {'type':'text', 'text':prompt}]},
        ]
    return [
        {"role": "system", "content": [{"type": "text", "text": "Recall typical physical sizes from class and size axis only. Output JSON only."}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]


def visual_prior_messages(image, evidence):
    if image is None:
        raise ValueError("Visual recall requires the original RGB image")
    fields = ("id", "class_name", "physical_axis", "bbox_xyxy", "physical_axis_assumption",
              "size_axis", "description", "measurement", "stability_reason")
    candidates = [{key: anchor[key] for key in fields} for anchor in evidence["anchors"]]
    prompt = (
        "These anchor categories were proposed by the model in a completed earlier run; the listed instances "
        "were subsequently selected by the frozen segmentation/geometry quality rules. "
        "Do not add, replace or search for other anchors. For each listed ID, use the original RGB and general "
        "knowledge to estimate a typical full physical size for the specified axis in meters. The bbox uses "
        "original RGB pixel coordinates; no contour or box is drawn on the image. Do not infer a prior from "
        "depth, the question, target measurements or answer options. If the candidate class/axis is not "
        "credible, use null. Return only JSON of the form "
        "{\"priors\":[{\"id\":\"listed ID\",\"size_m\":null,\"reason\":\"brief size assumption or rejection\"}]}. "
        "Replace null with your estimated size when credible. Include every listed ID exactly once; "
        "size_m must be a positive finite number or null.\nCandidates:\n" + json.dumps(candidates, ensure_ascii=False)
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": "Estimate physical size priors for supplied visual candidates. Output JSON only."}]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]},
    ]


def prior_schema(anchors, *, visual=False):
    ids = [anchor["id"] for anchor in anchors]
    if not ids or len(ids) > 2 or len(set(ids)) != len(ids):
        raise ValueError("Expected one or two distinct fixed candidates")
    fields = {"id": dict(type="string", enum=ids)} if visual else {}
    fields.update(size_m=dict(anyOf=[dict(type="number", exclusiveMinimum=0), dict(type="null")]),
                  reason=dict(type="string", maxLength=128))
    return dict(type="object", additionalProperties=False, required=["priors"], properties=dict(priors=dict(
        type="array", minItems=len(ids), maxItems=len(ids), items=dict(
            type="object", additionalProperties=False, required=list(fields), properties=fields))))


def parse_priors(text, anchors, *, visual=False):
    raw = text.strip()
    if raw.startswith("```json\n") and raw.endswith("```"):
        raw = raw[8:-3].strip()
    data = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(data, dict) or set(data) != {"priors"} or not isinstance(data["priors"], list):
        raise ValueError("Expected a priors JSON object")
    expected = {a["id"] for a in anchors}
    if not anchors or len(anchors) > 2 or len(expected) != len(anchors) or len(data["priors"]) != len(anchors):
        raise ValueError("Prior count or anchor identity mismatch")
    fields = {"id", "size_m", "reason"} if visual else {"size_m", "reason"}
    records = {}
    for anchor, row in zip(anchors, data["priors"]):
        if not isinstance(row, dict) or set(row) != fields or not isinstance(row["reason"], str):
            raise ValueError("Invalid prior fields")
        anchor_id = row["id"] if visual else anchor["id"]
        if not isinstance(anchor_id, str) or anchor_id not in expected or anchor_id in records:
            raise ValueError("Unexpected or duplicate prior ID")
        if row["size_m"] is not None and not positive(row["size_m"]):
            raise ValueError("Prior must be positive finite meters or null")
        records[anchor_id] = dict(row, id=anchor_id)
    return [records[a["id"]] for a in anchors]


def final_messages(image, question, mode, evidence, option_decision, *, explicit_selection_report=False):
    system = (
        "Answer the original spatial measurement question using the original RGB and supplied predicted "
        "measurements when available. Tool data are measurements, not the answer. Keep object order, "
        "measurement axes and units consistent."
    )
    prompt = "Original question:\n" + question
    if evidence is not None:
        prompt += (
            "\n\n<metric_measurements>\n" + json.dumps(evidence, ensure_ascii=False) + "\n</metric_measurements>\n"
            "Calculate the physical estimate yourself. For each supplied anchor use "
            "s_i = model_prior_size_m / raw_extent. With two anchors use the geometric mean sqrt(s_1*s_2); "
            "with one use its scale. Multiply raw_target_measurement by s for a length/distance or by s^3 "
            "for volume. The raw measurement alone is not a calibrated meter answer. Visible-surface "
            "extents and class sizes are approximate, not certified complete geometry. Do not invent "
            "an extra anchor or prior and do not silently change the measured attribute.\n"
        )
    from tcot.metric.reports import final_report_instructions, report_instructions

    if mode == "mcq":
        if option_decision == "nearest_absolute_difference":
            prompt += ("\nFor EVERY original numeric option v_L, compute d_L = abs(v_L - calibrated_estimate), "
                       "the absolute numerical difference in the requested measurement units. "
                       "Select the ORIGINAL letter L with the smallest d_L. Include zero-valued options in this comparison.")
        elif option_decision == "fixed_interval_left_closed_right_open":
            prompt += ("\nSelect the original fixed interval containing the meter estimate. Intervals are left-closed and right-open; "
                       "the final interval is unbounded above. Do not use midpoints or log ratios.")
        else:
            raise ValueError("Unsupported option decision")
    prompt += final_report_instructions(evidence) if explicit_selection_report else report_instructions(evidence, mode)
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]},
    ]


FUSION_ANSWER_PROFILE = "compact_explicit_absolute_difference_verified_selection"


def fusion_final_messages(image, question, evidence):
    compact = {key: evidence[key] for key in ("intent", "raw_target_measurement", "scale_power")}
    compact["anchors"] = [{key: anchor[key] for key in
                           ("id", "class_name", "size_axis", "raw_extent", "model_prior_size_m")}
                          for anchor in evidence["anchors"]]
    messages = final_messages(image, question, "mcq", compact,
                              option_decision="nearest_absolute_difference", explicit_selection_report=True)
    messages[-1]["content"].append({"type": "text", "text": (
        "\nFinish these five steps in order. The parameter-report format overrides any letter-only output instruction in the question.\n"
        "1. Copy the supplied prior, raw extent and raw target exactly. Do not change the prior to fit an option.\n"
        "2. Calculate each s_i. Use its scale for one anchor or sqrt(s_1 * s_2) for two anchors.\n"
        "3. Calculate M = raw_target_measurement * scale_s^scale_power and report this computed value "
        "as calibrated_estimate. For volume explicitly calculate scale_s cubed before multiplying by raw_target_measurement. "
        "Independently recompute the same formula as verified_estimate. If the two calculations disagree, correct your arithmetic "
        "before comparing options; both fields must contain the resulting computed estimate. Never infer M from an option value.\n"
        "4. Read EVERY original option's numeric value v_L together with its ORIGINAL letter L. "
        "Calculate d_L = abs(v_L - M): subtract the estimate from the option value and take the absolute value. "
        "Explicitly report d_A=abs(v_A-M), d_B=abs(v_B-M), d_C=abs(v_C-M), d_D=abs(v_D-M) "
        "as absolute_difference in the A, B, C, D option_comparisons rows. "
        "Compare ALL four d_L values, including the difference for a zero-valued option. "
        "Choose the ORIGINAL letter L with the smallest d_L.\n"
        "5. Verify the proposed answer: reread EVERY original letter-value pair, independently recompute each difference "
        "as verified_absolute_difference using the SAME calibrated_estimate, and compare the proposed answer with EVERY other option. "
        "If another option has a smaller d_L, revise the answer to that option's ORIGINAL letter. "
        "Keep the computed estimate unchanged throughout both option comparisons. Correct any erroneous reported difference, "
        "then place the verified letter in answer LAST. Return only the required parameter-report JSON."
    )})
    return messages
