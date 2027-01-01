from __future__ import annotations

import json
import math

from tcot.schema import TaskSpec, answer_contract, decode_request, task_spec
from tcot.relation.contracts import LEGACY_BOOLEAN_CORRECTION_CONTRACT, LEGACY_DEPTH_ORDER_RULE, LEGACY_DEPTH_RULE_PROFILE, LEGACY_PRESERVATION_RULE, MINIMAL_RELATION_CUE_PROFILE, cue_contract, explicit_depth_cues_enabled, fusion_evidence_payload, legacy_cues_enabled, minimal_relation_contract, minimal_relation_cues_enabled, task_evidence_view

SYSTEM_PROMPT = (
    "Choose exactly one tool using only the current image and question. Complete the JSON tool call "
    "already started in the assistant message. The ONLY field is name, either relation or metric. "
    "Do not answer the question, extract objects, specify a frame or subtype, or propose anchors. "
    "Close the JSON and </tool_call>, then stop."
)
ANSWER_SYSTEM_PROMPT = (
    "Answer the original visual question using the image and available tool observations. "
    "Respect object order and the requested reference frame. Tool observations are not answers."
)
TOOL_PREFILL = '<tool_call>{"name":'
ANSWER_STYLE_PROMPT = (
    "Give a concise but complete final answer, not a reasoning trace. For a yes/no assertion, "
    "begin with Yes or No and add one short sentence stating the asserted relation or its negation "
    "with the relevant object descriptions, attribute and object order; do not give a bare Yes/No. "
    "For an object choice, name the selected object using its full description and briefly state "
    "the requested relation. For a clock direction or angle, state the requested value with its "
    "direction or unit. Explicit options and output-format instructions in the original question "
    "take precedence; do not add a sentence when only an option or number is explicitly requested. "
    "Do not output tool JSON, intermediate calculations or invented measurements."
)
ROUTING_PROMPT = (
    "First identify what the question asks you to return. Classify the semantic answer, "
    "not its output format, numbers in object descriptions, or intermediate reasoning.\n"
    "Choose metric when the requested answer is a numeric physical measurement: a distance, "
    "gap, horizontal or vertical distance component, length, width, height, volume, or a numeric "
    "measurement difference or ratio. Units need not be specified. 'How far', 'how wide' and "
    "'how tall' ask for measurement values even without a unit. A distance or gap value between "
    "two objects is metric, as is a distance value from an object to the camera.\n"
    "Choose relation when the requested answer is a relation judgment, an object identity, "
    "a relative position or an ordering, rather than a physical measurement value. "
    "A yes/no comparison or a choice of the wider, thinner, taller, shorter, bigger, smaller "
    "or closer object is relation. Comparing sizes or distances may require estimating them, "
    "but those intermediate estimates do not change the requested answer type. "
    "Above, below, higher up and lower down ask for relative positions, not height or gap values.\n"
    "Exception: directions, clock positions and angles belong to relation under this protocol, "
    "even when the answer is a number. Clock labels 1-12 encode direction, not a physical "
    "distance or size; angles in degrees also remain relation.\n"
    "Answer-type examples:\n"
    "- 'How far apart are A and B?' asks for a distance value -> metric; "
    "'Which is closer to the camera, A or B?' asks for an object -> relation.\n"
    "- 'How wide is A?' asks for a width value -> metric; "
    "'Which of these two, A or B, appears wider?' asks for an object -> relation.\n"
    "- 'How tall is A?' asks for a height value -> metric; "
    "'Can you confirm if A is shorter than B?' asks for a yes/no judgment -> relation.\n"
    "- 'What is the vertical gap between A and B?' asks for a gap value -> metric; "
    "'Is A below B?' asks for a relative-position judgment -> relation.\n"
    "- 'What is the horizontal distance of A from B?' asks for a distance value -> metric; "
    "'Is A left of B?' asks for a relative-position judgment -> relation.\n"
    "- 'At what clock position is B relative to A?' asks for a direction -> relation, "
    "even with a numeric clock answer.\n\n"
    "You supply only name. Complete exactly one tool call, then stop.\n\n"
)


def initial_messages(image, question):
    return [dict(role="system", content=[dict(type="text", text=SYSTEM_PROMPT)]),
            dict(role="user", content=[dict(type="image", image=image), dict(type="text", text=ROUTING_PROMPT + "Question:\n" + question)]),
            dict(role="assistant", content=[dict(type="text", text=TOOL_PREFILL)])]


def _public_evidence(value):
    if isinstance(value, dict):
        paths = {'path', 'depth_path', 'depth_root', 'mask_index', 'object_index', 'mask_path', 'rgb_path'}
        return {k: _public_evidence(v) for k, v in value.items() if k not in paths}
    if isinstance(value, (tuple, list)):
        return [_public_evidence(v) for v in value]
    return value


def answer_messages(messages, raw_call, visual, question, spec, evidence, draft_answer=None, legacy_depth_rules=False):
    use_legacy_depth_rules = legacy_depth_rules and spec.intent == "depth_order"
    if use_legacy_depth_rules and (draft_answer is None or not legacy_cues_enabled(spec, evidence)
                                   or explicit_depth_cues_enabled(spec, evidence) or minimal_relation_cues_enabled(spec, evidence)):
        raise ValueError("Legacy depth rules require an independent draft and unchanged legacy depth payload")
    interpretation = cue_contract(spec, legacy_relation_cues=legacy_cues_enabled(spec, evidence),
                                  explicit_depth_cues=explicit_depth_cues_enabled(spec, evidence))
    output_contract = f"{answer_contract(spec)}\n{ANSWER_STYLE_PROMPT}"
    if use_legacy_depth_rules:
        interpretation = LEGACY_DEPTH_ORDER_RULE
        correction = LEGACY_BOOLEAN_CORRECTION_CONTRACT if spec.answer_type == "boolean" else answer_contract(spec)
        output_contract = (f"PRESERVATION RULE:\n{LEGACY_PRESERVATION_RULE}\n\n"
                           f"CONTRACT FOR NECESSARY CORRECTIONS ONLY:\n{correction}\n"
                           "Output only the final answer as ordinary text. No JSON decision, reasoning "
                           "trace, tool JSON, coordinates, alternatives, or discussion of the draft.")
    history = []
    for message in messages:
        if message["role"] == "assistant":
            continue
        if message["role"] == "system":
            history.append({"role": "system", "content": [{"type": "text", "text": ANSWER_SYSTEM_PROMPT}]})
            continue
        content = [dict(part, image=visual) if part["type"] == "image" else dict(part) for part in message["content"]]
        history.append(dict(message, content=content))
    draft_section = ""
    if draft_answer is not None:
        draft_section = (
            "An initial answer to the original question was generated from the image alone, without using any tools:\n"
            f"<image_only_answer>{draft_answer}</image_only_answer>\n"
            "Now check this answer against the applicable information returned by the tool. Treat tool information as fallible: "
            "verify that it is relevant to the question and supports a reliable conclusion before using it to confirm or correct the answer. "
            "If the tool information is unavailable, irrelevant, or inconclusive, keep the image-only answer. "
            "Return only the final answer in the format requested by the original question; do not expose internal reasoning.\n\n"
        )
    prompt = (
        "The image is the unmodified original RGB, without tool contours or region labels. "
        "Region IDs in the text identify predicted masks, not labels drawn on the image. "
        "Masks for each description are combined by logical OR, not selected by score. "
        "A union region may contain distinct objects and does not mean instance disambiguation succeeded. "
        "Verify object descriptions and localization against the original question and RGB.\n\n"
        f"<tool_response>{json.dumps(_public_evidence(fusion_evidence_payload(spec, evidence)), ensure_ascii=False, allow_nan=False)}</tool_response>\n\n"
        f"Original question:\n{question}\n\n{draft_section}"
        "The first turn selected only a tool. Object descriptions came from existing question-grounded "
        "model predictions; their roles were verified against the question inside the tool. Frame and "
        "task came from question grammar, not cached relation labels or ground truth. Treat the parse "
        "and observations as fallible evidence. Image position is not physical height; image extent "
        "is not physical size; camera depth is not object-facing front/back, world bearing or "
        "absolute distance. Estimated planes are conditional, not certified gravity. No object "
        "orientation or world pose is supplied. Do not invent measurements or equate failed "
        "localization with object absence.\n"
        f"Task-specific cue interpretation: {interpretation}\n"
        f"{output_contract}"
    )
    if minimal_relation_cues_enabled(spec, evidence):
        prompt = (
            "Use the unmodified original RGB to verify subject/reference descriptions. "
            "Predicted masks may merge objects; tool cues are fallible.\n\n"
            f"<tool_response>{json.dumps(_public_evidence(fusion_evidence_payload(spec, evidence)), ensure_ascii=False, allow_nan=False)}</tool_response>\n\n"
            f"Original question:\n{question}\n\n{draft_section}"
            f"Cue interpretation: {minimal_relation_contract(spec)}\n"
            f"{answer_contract(spec)}\n{ANSWER_STYLE_PROMPT}"
        )
    return history + [
        {"role": "assistant", "content": [{"type": "text", "text": raw_call}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]

def finite_measurement(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return bool(value) and all(finite_measurement(item) for item in value)
    if isinstance(value, dict):
        return bool(value) and all(finite_measurement(item) for item in value.values())
    return False


def has_effective_evidence(evidence):
    if evidence.get("status") not in {"ok", "partial"}:
        return False
    unavailable = {"unavailable", "failed", "missing", "not_implemented"}
    for observation in evidence.get("observations", []):
        if (observation.get("kind") and observation["kind"] not in unavailable
                and not observation.get("diagnostic_only") and observation.get("status") not in unavailable
                and finite_measurement(observation.get("value"))):
            return True
    return False
