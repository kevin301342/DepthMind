from __future__ import annotations

import re

from tcot.schema import bind_request, spec_from_request

PARSER_VERSION = "cached_prediction_role_check"
UAV_METRIC_PARSER_VERSION = "uav_metric_question_semantics"
UAV_METRIC_TASKS = {"distance_to_camera": "abs_distance_ego", "distance_between_objects": "abs_distance_obj", "width": "abs_size_horiz"}
CAMERA_ALIASES = {"you", "me", "camera", "viewer", "observer", "agent"}


def parser_policy():
    return dict(version=PARSER_VERSION, tool_choice="llm_image_question", model_fields=["name"],
                parsed_fields=["target", "reference", "frame", "intent", "answer_type"],
                source="selected_tool_internal_question_grammar", modifies_tool_choice=False,
                object_source="existing_prediction_index", question_object_extraction=False,
                object_fields=["target_extraction.targets", "sam_prompts.prompt"],
                role_policy="verify_question_slots_after_masking_cached_descriptions",
                cached_relation_types_used=False, unmatched_policy="failed_clean_baseline",
                uses_question_name=False, uses_gt=False, implicit_camera_reference=False)


def question_stem(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("missing_question")
    text = question.replace("<image>", "").strip()
    text = re.split(r"(?:^|\n)\s*(?:Options?\s*:?\s*)?(?:\([A-D]\)|[A-D][.:)])\s*", text, maxsplit=1, flags=re.I)[0]
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*(?:Please\s+)?(?:answer|respond|return|output|select)\s+(?:only|with|using|the correct)\b.*$", "", text, flags=re.I).strip()
    if not text:
        raise ValueError("missing_question")
    return text


def clean_object(text):
    text = text.strip().strip(" ,?.")
    if not text or len(text) > 240 or re.search(r"[?;\n]|<[^>]+>", text):
        raise ValueError("invalid_object_description")
    return text


def camera_object(text):
    return re.sub(r"^(?:the|a|an)\s+", "", text.strip(), flags=re.I).casefold() in CAMERA_ALIASES


def split_pair(text, connector):
    matches = list(re.finditer(connector, text, re.I))
    if re.match(r"(?:the|a|an)\s+", text, re.I):
        noun_boundaries = [match for match in matches if re.match(r"(?:the|a|an)\s+", text[match.end():], re.I)]
        if noun_boundaries:
            matches = noun_boundaries
    pairs = []
    for match in matches:
        a, b = text[:match.start()].strip(), text[match.end():].strip()
        if a and b:
            pairs.append((clean_object(a), clean_object(b)))
    return pairs


def extract_frame(text, reference):
    frames = []
    if re.search(r"\b(?:image|screen|photo|picture|pixel)(?:[- ](?:plane|relative|coordinates?))?\b", text, re.I):
        frames.append("image")
    if re.search(r"\b(?:world|global|compass|north|south|east|west)\b", text, re.I):
        frames.append("world")
    if re.search(r"\b(?:object[- ]facing|its\s+(?:heading|facing)|own\s+(?:heading|facing)|object\s+(?:heading|orientation))\b", text, re.I):
        frames.append("object_facing")
    if re.search(r"\b(?:ground[- ]plane|ground[- ]relative|gravity[- ]aligned|altitude|elevation|physical\s+height)\b", text, re.I):
        frames.append("ground")
    if re.search(r"\b(?:camera|viewer|observer|agent)\b|\byour\b|\bmy\b", text, re.I) or (reference and camera_object(reference)):
        if not frames:
            frames.append("camera")
    if len(set(frames)) > 1:
        raise ValueError("ambiguous_reference_frame")
    return frames[0] if frames else "unspecified"


def strip_frame_suffix(stem):
    patterns = [r"\s+from\s+(?:the\s+)?(?:viewer|camera|observer)'s\s+perspective",
                r"\s+(?:in|on)\s+(?:the\s+)?(?:image|screen|photo|picture)(?:\s+plane)?",
                r"\s+in\s+(?:the\s+)?(?:world|global|camera|ground[- ]plane|object[- ]facing)\s+(?:frame|coordinates)"]
    text, suffix = stem.rstrip("?. "), ""
    for pattern in patterns:
        match = re.search(pattern + r"$", text, re.I)
        if match:
            suffix = text[match.start():] + suffix
            text = text[:match.start()]
    return text, suffix


RELATION_PHRASE = (
    r"(?:(?:is|are)\s+)?(?:(?:appear(?:s)?|lie(?:s)?|come(?:s)?|located|positioned|standing|stands|situated)\s+)?"
    r"(?:"
    r"(?:to\s+the|on\s+the)\s+(?:left|right)(?:\s+side)?\s+of|"
    r"(?:left|right)(?:\s+of)|"
    r"(?:above|below|under|over|behind|inside|within)|"
    r"in\s+front\s+of|at\s+the\s+back\s+of|before|"
    r"(?:closer|nearer|farther|further)\s+to\s+(?:the\s+)?(?:camera|viewer|observer)\s+compared\s+to|"
    r"(?:wider|narrower|thinner|taller|shorter|longer|bigger|larger|smaller|higher(?:\s+up)?|lower|closer|nearer|farther|further)\s+than|"
    r"(?:have|has)\s+(?:a\s+)?(?:greater|lesser|more|less|larger|smaller)\s+(?:overall\s+)?(?:width|height|length|size|volume)\s+(?:compared\s+to|than)|"
    r"(?:overlap(?:s|ping)?|contain(?:s)?|contained\s+in)"
    r")"
)


def relation_candidates(stem):
    text, suffix = strip_frame_suffix(stem)
    candidates = []
    at = re.fullmatch(r"If\s+you\s+are\s+at\s+(.+?),\s*where\s+will\s+you\s+find\s+(.+)", text, re.I)
    if at:
        return [(at[2], at[1], "If you are at OBJECT, where will you find OBJECT?" + suffix, "relative_clock_template")]
    choice_patterns = [
        (r"Between\s+(.+),\s*((?:which|who)\b.+)", r"\s+and\s+"),
        (r"((?:which|who|what\s+object)\b.+?),\s*(.+)", r"\s+or\s+"),
    ]
    special = re.fullmatch(r"Which\s+of\s+these\s+two,\s*(.+),\s*(.+)", text, re.I)
    if special:
        for a, b in split_pair(special[1], r"\s+or\s+"):
            candidates.append((a, b, "Which of these two, OBJECT or OBJECT, " + special[2] + suffix + "?", "object_choice"))
    else:
        for pattern, connector in choice_patterns:
            match = re.fullmatch(pattern, text, re.I)
            if match:
                pair, predicate = (match[1], match[2]) if text.lower().startswith("between ") else (match[2], match[1])
                for a, b in split_pair(pair, connector):
                    candidates.append((a, b, predicate + ", OBJECT or OBJECT" + suffix + "?", "object_choice"))
    if candidates:
        return candidates
    position = re.fullmatch(r"Where\s+(?:is|are)\s+(.+?)\s+relative\s+to\s+(.+?)\s+(horizontally|vertically)", text, re.I)
    if position:
        return [(position[1], position[2], "Where is OBJECT relative to OBJECT " + position[3] + suffix + "?", "relative_position_request")]
    direction = re.fullmatch(r"(?:What\s+(?:is\s+the\s+)?|How\s+(?:(?:large|wide)\s+is\s+the\s+|many\s+degrees\s+is\s+the\s+|much\s+is\s+the\s+)|(?:Can|Could)\s+you\s+(?:measure|provide)\s+the\s+|(?:Tell|Give)\s+me\s+the\s+|(?:Estimate|Measure)\s+the\s+)(?P<kind>direction|angle|clock\s+position|clock\s+direction|degree\s+of\s+the\s+angle)\s+of\s+(?P<pair>.+)", text, re.I)
    if direction:
        for a, b in split_pair(direction["pair"], r"\s+(?:relative\s+to|in\s+relation\s+to|with\s+respect\s+to|compared\s+to|from|when\s+viewed\s+from)\s+"):
            candidates.append((a, b, "What is the " + direction["kind"] + " of OBJECT relative to OBJECT" + suffix + "?", "direction_request"))
        return candidates
    direction = re.fullmatch(r"What\s+direction\s+is\s+(.+?)\s+from\s+(.+)", text, re.I)
    if direction:
        return [(direction[1], direction[2], "What direction is OBJECT from OBJECT" + suffix + "?", "direction_request")]
    body = re.sub(r"^(?:Can|Could|Would)\s+you\s+(?:confirm|verify|tell\s+me)\s+(?:if|whether)\s+", "", text, flags=re.I)
    assertion = re.match(r"(?:Is|Are|Does|Do)\s+", body, re.I)
    if assertion:
        body = body[assertion.end():]
    elif body == text:
        return []
    position = re.fullmatch(r"(?:the\s+)?position\s+of\s+(.+?)\s+(more|less)\s+distant\s+than\s+that\s+of\s+(.+)", body, re.I)
    if position:
        return [(position[1], position[3], "Is OBJECT " + position[2] + " distant than OBJECT" + suffix + "?", "relation_assertion")]
    for match in re.finditer(r"\s+(" + RELATION_PHRASE + r")\s+", body, re.I):
        start, end = match.start(), match.end(1)
        a, b = body[:start], body[end:]
        if a.strip() and b.strip():
            candidates.append((a, b, "Is OBJECT " + match[1] + " OBJECT" + suffix + "?", "relation_assertion"))
    return candidates


def metric_candidates(stem):
    text, suffix = strip_frame_suffix(stem)
    text = re.sub(r"^(?:roughly|approximately|about)\s+", "", text, flags=re.I)
    text = re.sub(r"^((?:What\s+is|(?:Can|Could)\s+you\s+(?:measure|tell\s+me|provide|give\s+me\s+an?\s+estimation\s+of)|Tell\s+me|Give\s+me|Measure|Estimate)\s+(?:the\s+)?)(?:approximate|estimated|total)\s+", r"\1", text, flags=re.I)
    candidates = []
    unit = re.search(r"\s+in\s+(?:meters?|metres?|cm|mm|centimeters?|centimetres?|millimeters?|millimetres?|cubic\s+meters?|cubic\s+metres?)$", text, re.I)
    if unit:
        suffix = text[unit.start():] + suffix
        text = text[:unit.start()]
    axis_end = re.search(r"\s+(horizontally|vertically)$", text, re.I)
    if axis_end:
        suffix = " " + axis_end[1] + suffix
        text = text[:axis_end.start()]
    between = re.fullmatch(r"(?P<prefix>(?:What\s+is\s+the|How\s+much\s+distance\s+is\s+there|(?:Can|Could)\s+you\s+(?:measure|tell\s+me|provide|give\s+me\s+an?\s+estimation\s+of)|Tell\s+me|Give\s+me|Measure|Estimate)\s+(?:the\s+)?(?:(?:vertical|horizontal)\s+)?(?:distance(?:\s+measurement)?|gap)?\s*between)\s+(?P<pair>.+)", text, re.I)
    if between:
        for a, b in split_pair(between["pair"], r"\s+and\s+"):
            candidates.append((a, b, between["prefix"] + " OBJECT and OBJECT" + suffix, "numeric_pair_distance"))
    apart = re.fullmatch(r"How\s+far\s+apart\s+are\s+(.+)", text, re.I)
    if apart:
        for a, b in split_pair(apart[1], r"\s+and\s+"):
            candidates.append((a, b, "distance between OBJECT and OBJECT" + suffix, "numeric_pair_distance"))
    away = re.fullmatch(r"(?P<prefix>How\s+(?:far(?:\s+away)?|distant|close)\s+is|(?:Can|Could)\s+you\s+tell\s+me\s+the\s+(?:(?:vertical|horizontal)\s+)?distance\s+of)\s+(?P<pair>.+)", text, re.I)
    if away:
        for a, b in split_pair(away["pair"], r"\s+from\s+"):
            candidates.append((a, b, away["prefix"] + " OBJECT from OBJECT" + suffix, "numeric_pair_distance"))
    distance_from = re.fullmatch(r"(?P<prefix>(?:Give\s+me|Measure|Estimate|What\s+is)\s+(?:the\s+)?(?:(?:vertical|horizontal)\s+)?distance)\s+from\s+(.+)", text, re.I)
    if distance_from:
        for a, b in split_pair(distance_from[2], r"\s+to\s+"):
            candidates.append((a, b, distance_from["prefix"] + " from OBJECT to OBJECT" + suffix, "numeric_pair_distance"))
    if candidates:
        return candidates
    size_patterns = [
        r"(?P<predicate>(?:What\s+is|(?:Can|Could)\s+you\s+tell\s+me|Measure|Determine|Find\s+out|Estimate)\s+(?:the\s+)?(?:(?:approximate|total|horizontal|vertical)\s+)*(?:width|height|length|size|volume|capacity|dimensions|extent)(?:\s+\((?:largest|maximum)\s+dimension\))?)\s+of\s+(?P<a>.+)",
        r"(?P<predicate>How\s+(?:wide|tall|long|big|large))\s+is\s+(?P<a>.+)",
        r"(?P<predicate>Find\s+out\s+how\s+(?:wide|tall|long))\s+(?P<a>.+?)\s+is",
        r"(?P<predicate>What\s+are\s+the\s+dimensions)\s+of\s+(?P<a>.+?)\s+(?P<axis>in\s+terms\s+of\s+(?:width|height|length))",
        r"(?P<predicate>How\s+much\s+(?:space|volume))\s+does\s+(?P<a>.+?)\s+(?P<axis>occupy(?:\s+(?:horizontally|vertically))?|take\s+up|have)",
    ]
    for pattern in size_patterns:
        match = re.fullmatch(pattern, text, re.I)
        if match:
            a = match["a"]
            qualifier = re.search(r"\s+in\s+terms\s+of\s+(width|height|length)$", a, re.I)
            extra = ""
            if qualifier:
                extra, a = a[qualifier.start():], a[:qualifier.start()]
            candidates.append((a, None, match["predicate"] + " OBJECT " + (match.groupdict().get("axis") or "") + extra + suffix, "numeric_object_dimension"))
    return candidates


def mask_predicted_objects(stem, predicted_objects):
    if not predicted_objects:
        raise ValueError("missing_predicted_objects")
    bindings, replacements, seen_roles, seen_descriptions = {}, [], set(), set()
    for index, obj in enumerate(predicted_objects):
        role, description = obj.get("role"), obj.get("description")
        if role not in {"subject", "reference"} or role in seen_roles:
            raise ValueError("ambiguous_predicted_roles")
        if not isinstance(description, str):
            raise ValueError("invalid_predicted_object_description")
        description = clean_object(description)
        phrase = re.sub(r"^(?:the|a|an)\s+", "", description, flags=re.I)
        key = phrase.casefold()
        if key in seen_descriptions:
            raise ValueError("duplicate_predicted_object_description")
        seen_roles.add(role)
        seen_descriptions.add(key)
        token = f"CACHEDOBJECT{index}"
        bindings[token] = dict(description=description, role=role, source=obj.get("source", "existing_prediction_index"))
        if camera_object(description):
            continue
        pattern = r"(?<!\w)(?:(?:the|a|an)\s+)?" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"(?!\w)"
        matches = list(re.finditer(pattern, stem, re.I))
        if len(matches) != 1:
            raise ValueError("predicted_description_not_uniquely_grounded_in_question")
        replacements.append((matches[0].start(), matches[0].end(), token))
    replacements.sort()
    if any(first[1] > second[0] for first, second in zip(replacements, replacements[1:])):
        raise ValueError("overlapping_predicted_descriptions")
    for start, end, token in reversed(replacements):
        stem = stem[:start] + token + stem[end:]
    return stem, bindings


def bind_predicted_slot(value, bindings):
    if value is None:
        return None, None
    value = clean_object(value)
    if value in bindings:
        return bindings[value]["description"], bindings[value]["role"]
    if camera_object(value):
        return value, "explicit_observer"
    raise ValueError("question_slot_does_not_match_predicted_object")


def parse_question(question, name, max_objects=4, *, predicted_objects=None, observer_aliases=()):
    if name not in {"relation", "metric"}:
        raise ValueError("Choose relation or metric; the question parser never routes tools")
    record = dict(version=PARSER_VERSION, source="selected_tool_internal_question_grammar", selected_tool=name,
                  modifies_tool_choice=False, uses_question_name=False, uses_gt=False,
                  object_source="existing_prediction_index" if predicted_objects is not None else "text_only_unit_reference",
                  question_object_extraction=predicted_objects is None, cached_relation_types_used=False)
    try:
        stem = question_stem(question)
        bindings = None
        if predicted_objects is not None:
            stem, bindings = mask_predicted_objects(stem, predicted_objects)
            record["predicted_objects"] = list(bindings.values())
            record["masked_question"] = stem
        candidates = relation_candidates(stem) if name == "relation" else metric_candidates(stem)
        resolved = {}
        for target, reference, predicate, rule in candidates:
            target_role, reference_role = None, None
            if bindings is not None:
                target, target_role = bind_predicted_slot(target, bindings)
                reference, reference_role = bind_predicted_slot(reference, bindings)
            else:
                target = clean_object(target)
                reference = clean_object(reference) if reference else None
            for slot in ("target", "reference"):
                value = target if slot == "target" else reference
                observer = re.sub(r"\s*\((?:camera|observer|viewer)\)\s*$", "", value or "", flags=re.I)
                observer = re.sub(r"^(?:the|a|an)\s+", "", observer, flags=re.I).casefold()
                if observer in observer_aliases:
                    if slot == "target":
                        target = "camera"
                    else:
                        reference = "camera"
            if camera_object(target):
                if reference and not camera_object(reference):
                    if name != "metric":
                        raise ValueError("observer_as_target")
                    target, reference = reference, target
                    target_role, reference_role = reference_role, target_role
                else:
                    raise ValueError("missing_physical_target")
            frame = extract_frame(predicate, reference)
            if name == "relation":
                from tcot.relation.relation_rules import classify_relation

                classification = classify_relation(predicate)
                if classification["status"] != "matched":
                    continue
                intent, answer_type = classification["intent"], classification["answer_type"]
            else:
                words = predicate.casefold()
                axes = [axis for axis, pattern in (("vertical", r"\bvertical(?:ly)?\b"), ("horizontal", r"\bhorizontal(?:ly)?\b")) if re.search(pattern, words)]
                if len(axes) > 1:
                    raise ValueError("ambiguous_distance_axes")
                if rule == "numeric_pair_distance":
                    endpoint = "to_camera" if reference and camera_object(reference) else "between_objects"
                    intent = (axes[0] + "_" if axes else "") + "distance_" + endpoint
                else:
                    properties = [kind for kind, pattern in (("width", r"\b(?:width|wide|horizontal(?:ly)?)\b"), ("height", r"\b(?:height|tall|vertical(?:ly)?)\b"), ("length", r"\b(?:length|long)\b"), ("volume", r"\b(?:volume|capacity)\b")) if re.search(pattern, words)]
                    if not properties and "space" in words:
                        properties = ["width" if "horizontally" in words else "height" if "vertically" in words else "volume"]
                    if not properties and re.search(r"\b(?:big|size)\b", words):
                        properties = ["size"]
                    if len(properties) != 1:
                        raise ValueError("ambiguous_or_missing_numeric_property")
                    intent = properties[0]
                answer_type = "question_defined"
                classification = dict(status="matched", intent=intent, answer_type=answer_type)
            payload = dict(name=name, intent=intent, target=target, reference=reference, frame=frame, answer_type=answer_type)
            request = bind_request(payload, max_objects, predicate)
            key = (target.casefold(), reference.casefold() if reference else None, frame, intent, answer_type)
            role_check = dict(status="verified_question_slots", target_from=target_role, reference_from=reference_role,
                              remapped=target_role not in {None, "subject"} or reference_role not in {None, "reference", "explicit_observer"})
            resolved[key] = (request, dict(classification, rule=rule, predicate=predicate, role_check=role_check))
        if len(resolved) != 1:
            return None, dict(record, status="ambiguous" if resolved else "unmatched",
                              reason="multiple_object_or_task_parses" if resolved else "unsupported_or_incomplete_question_template")
        request, classification = next(iter(resolved.values()))
        record.update({key: value for key, value in classification.items() if key not in {"version", "source"}},
                      status="matched", interpretation=request["interpretation"], task=spec_from_request(request).to_record())
        if "version" in classification:
            record["relation_rule_version"] = classification["version"]
        return request, record
    except (ValueError, TypeError) as error:
        return None, dict(record, status="unmatched", reason=str(error))


def parse_uav_metric_question(question):
    request, audit = parse_question(question, "metric", observer_aliases=("drone", "uav", "image", "image center", "image centre"))
    audit = dict(audit, measurement_policy=UAV_METRIC_PARSER_VERSION, source="question_text_only", uses_task_metadata=False, uses_options=False)
    if request is None:
        return None, audit
    interpretation = request["interpretation"]
    intent = interpretation["intent"]
    if intent not in UAV_METRIC_TASKS or interpretation["frame"] in {"world", "object_facing"}:
        return None, dict(audit, status="unsupported", reason="unsupported_uav_metric_operation")
    return request, audit
