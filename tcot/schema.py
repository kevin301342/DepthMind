from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

RELATIONS = {
    "lateral": {"left", "right", "question_defined"},
    "vertical": {"above", "below", "question_defined"},
    "depth": {"front", "behind", "near", "far", "question_defined"},
    "size": {"big", "small", "wide", "thin", "tall", "short", "question_defined"},
    "overlap": {"overlap", "inside", "question_defined"},
    "direction": {"bearing", "angle", "question_defined"},
    "visual": {"question_defined"},
}
FRAMES = {"image", "camera", "ground", "object_facing", "world", "unspecified"}
ANSWER_TYPES = {"clock", "object_choice", "boolean", "question_defined"}
QUANTITIES = {"width", "height", "length", "size", "volume", "distance_to_camera",
              "vertical_distance_to_camera", "horizontal_distance_to_camera", "distance_between_objects",
              "vertical_distance_between_objects", "horizontal_distance_between_objects", "question_defined"}
RELATION_INTENTS = {
    "horizontal_position": ("lateral", "left/right position"),
    "vertical_position": ("vertical", "above/below position or elevation, not object height"),
    "depth_order": ("depth", "front/behind or near/far order"),
    "size_comparison": ("size", "overall object size comparison"),
    "width_comparison": ("size", "object width comparison"),
    "height_comparison": ("size", "object height comparison, not elevation"),
    "length_comparison": ("size", "object length comparison"),
    "overlap": ("overlap", "whether objects overlap"),
    "containment": ("overlap", "whether one object contains another"),
    "direction": ("direction", "relative direction or clock position"),
    "angle": ("direction", "angular relationship"),
    "other_relation": ("visual", "a qualitative task not covered above"),
}
METRIC_INTENTS = {
    "width": "width", "height": "height", "length": "length", "size": "size", "volume": "volume",
    "distance_to_camera": "distance_to_camera",
    "vertical_distance_to_camera": "vertical_distance_to_camera",
    "horizontal_distance_to_camera": "horizontal_distance_to_camera",
    "distance_between_objects": "distance_between_objects",
    "vertical_distance_between_objects": "vertical_distance_between_objects",
    "horizontal_distance_between_objects": "horizontal_distance_between_objects",
    "other_metric": "question_defined",
}


ANCHOR_CATEGORIES = {
    "car": "passenger car; visible body length or width, not a window or wheel fragment",
    "bus": "bus with a discernible body footprint; subtype and occlusion may vary",
    "truck": "truck; distinguish cab from full vehicle and avoid unknown trailer extent",
    "motorcycle": "recognizable motorcycle with a visible length axis",
    "bicycle": "recognizable bicycle with a visible length or wheel diameter",
    "street_light": "street-light pole only if the relevant pole extent is visible; top view alone cannot establish height",
    "road": "road or lane only if a specific lane-width span is visible; an arbitrary road has no universal width",
    "road_marking": "recognizable individual marking with a visible length/width; pattern and standards can vary",
}
ANCHOR_AXES = {"length", "width", "height", "diameter"}
MAX_ANCHORS = 3


def anchor_candidate_schema():
    properties = dict(
        category=dict(type="string", minLength=1, maxLength=120),
        description=dict(type="string", minLength=1, maxLength=240),
        size_axis=dict(type="string", enum=sorted(ANCHOR_AXES)),
        visual_reason=dict(type="string", minLength=1, maxLength=240),
    )
    return dict(type="array", minItems=0, maxItems=MAX_ANCHORS,
                items=dict(type="object", properties=properties, required=list(properties), additionalProperties=False))


def tool_request_schema(max_objects=4, propose_anchors=False):
    if max_objects < 1:
        raise ValueError("max_objects must be positive")
    if propose_anchors:
        raise ValueError("Anchor proposals are retired under the name-only tool protocol")
    return dict(type="object", properties=dict(name=dict(type="string", enum=["relation", "metric"])),
                required=["name"], additionalProperties=False)


@dataclass(frozen=True)
class TaskSpec:
    family: str
    relation: str
    frame: str
    answer_type: str
    quantity: str = ""
    unit: str = ""
    intent: str = ""
    reference_is_camera: bool = False

    def to_record(self):
        return asdict(self)


def task_spec(question):
    """Unknown task for a malformed request; never infer geometry from a question template."""
    return TaskSpec("visual", "question_defined", "unspecified", "question_defined", intent="other_relation")


def spec_from_request(payload):
    task = payload["task"]
    if not isinstance(task, dict):
        raise ValueError("Task must be an object")
    fields = {"family", "relation", "frame", "answer_type"} if payload["name"] == "relation" else {"quantity", "frame", "unit", "answer_type"}
    if set(task) != fields or any(not isinstance(value, str) for value in task.values()):
        raise ValueError("Use only the documented task fields, all with string values")
    if task["frame"] not in FRAMES or task["answer_type"] not in ANSWER_TYPES:
        raise ValueError("Unknown reference frame or answer format")
    if payload["name"] == "relation":
        if task["family"] not in RELATIONS or task["relation"] not in RELATIONS[task["family"]]:
            raise ValueError("Relation must belong to the requested family")
        return TaskSpec(**task, intent=payload["interpretation"]["intent"], reference_is_camera=payload["reference_is_camera"])
    if task["quantity"] not in QUANTITIES or task["unit"] not in {"m", "cm", "mm", "m^3", "question_defined"}:
        raise ValueError("Unknown metric quantity or requested unit")
    return TaskSpec("metric", "question_defined", task["frame"], task["answer_type"], task["quantity"], task["unit"], payload["interpretation"]["intent"], payload["reference_is_camera"])


def decode_request(raw, max_objects=4, propose_anchors=False):
    tool_request_schema(max_objects, propose_anchors)
    block = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", raw or "", re.S)
    if block is None:
        raise ValueError("Expected exactly one tool_call block with no outside text")
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    payload = json.loads(block[1], object_pairs_hook=unique_keys)
    if not isinstance(payload, dict) or set(payload) != {"name"}:
        raise ValueError("The name-only tool protocol accepts exactly the name field")
    if not isinstance(payload["name"], str) or payload["name"] not in {"relation", "metric"}:
        raise ValueError("Choose relation or metric")
    return payload


def bind_request(payload, max_objects=4, question=""):
    required = {"name", "intent", "target", "reference", "frame", "answer_type"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("Internal parsing must supply exactly the complete task fields")
    name = payload["name"]
    if name not in {"relation", "metric"}:
        raise ValueError("Choose relation or metric")
    intents = RELATION_INTENTS if name == "relation" else METRIC_INTENTS
    if payload["intent"] not in intents or payload["frame"] not in FRAMES or payload["answer_type"] not in ANSWER_TYPES:
        raise ValueError("Invalid internally parsed intent, frame or answer format")
    intent = payload["intent"]
    objects, descriptions, camera_reference = [], set(), False
    for field, role in (("target", "subject"), ("reference", "reference")):
        values = payload.get(field)
        if field == "reference" and values is None:
            continue
        values = values if isinstance(values, list) else [values]
        if not values:
            raise ValueError("Use a description, a nonempty list, or null for an absent reference")
        for index, description in enumerate(values):
            if not isinstance(description, str) or not description.strip() or len(description) > 240:
                raise ValueError("Object descriptions must be nonempty and at most 240 characters")
            description = description.strip()
            normalized = description.casefold().removeprefix("the ")
            if field == "reference" and normalized in {"camera", "viewer", "observer", "agent", "you", "me"}:
                camera_reference = True
                continue
            if normalized in descriptions:
                raise ValueError("Describe each physical object once")
            descriptions.add(normalized)
            objects.append(dict(id=field if len(values) == 1 else f"{field}_{index + 1}", role=role, description=description))
    if not 1 <= len(objects) <= max_objects:
        raise ValueError(f"Request between 1 and {max_objects} physical objects")
    frame = payload["frame"]
    if camera_reference and (frame not in {"camera", "ground", "unspecified"} or any(obj["role"] == "reference" for obj in objects)):
        raise ValueError("Camera reference conflicts with the requested frame or physical reference")
    if payload["name"] == "relation":
        family = RELATION_INTENTS[intent][0]
        task = dict(family=family, relation="question_defined", frame=frame, answer_type=payload["answer_type"])
    else:
        quantity = METRIC_INTENTS[intent]
        unit = "question_defined"
        if re.search(r"\b(cubic meters?|cubic metres?)\b|m\^3|m³", question, re.I):
            unit = "m^3"
        elif re.search(r"\b(cm|centimeters?|centimetres?)\b", question, re.I):
            unit = "cm"
        elif re.search(r"\b(mm|millimeters?|millimetres?)\b", question, re.I):
            unit = "mm"
        elif re.search(r"\b(m|meters?|metres?)\b", question, re.I):
            unit = "m"
        task = dict(quantity=quantity, frame=frame, unit=unit, answer_type=payload["answer_type"])
    return dict(name=payload["name"], task=task, objects=objects, interpretation=payload, reference_is_camera=camera_reference)


def parse_request(raw, max_objects=4, question="", propose_anchors=False):
    return decode_request(raw, max_objects, propose_anchors)


def answer_contract(spec):
    return {
        "clock": "Give one clock position from 1 to 12 for the requested target and origin; do not return degrees.",
        "object_choice": "Select exactly one object using its full description and a short statement of the requested relation, rather than an unsupported Yes/No answer; explicit answer formats take precedence.",
        "boolean": "Begin with Yes or No, then state the exact assertion or its negation in one short complete sentence with the relevant object descriptions and original object order; explicit answer formats take precedence.",
        "question_defined": "Use the answer format requested by the original question.",
    }[spec.answer_type]
