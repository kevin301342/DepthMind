from __future__ import annotations

import re
RULE_VERSION = "relation_question_grammar"

PATTERNS = {
    "horizontal_position": r"\b(?:left|right)(?:\s+(?:side|hand))?\b",
    "vertical_position": r"\b(?:above|below|under|over|higher(?:\s+up)?|lower)\b",
    "depth_order": r"\b(?:in\s+front(?:\s+of)?|behind|before|at\s+the\s+back\s+of|closer|further|farther|nearer|more\s+distant|less\s+distant)\b",
    "size_comparison": r"\b(?:bigger|(?:larger|smaller)(?!\s+(?:overall\s+)?(?:width|height|length)\b)|(?:more|less|greater|lesser)\s+(?:overall\s+)?(?:volume|size))\b",
    "width_comparison": r"\b(?:wider|narrower|thinner|(?:more|less|greater|lesser|larger|smaller)\s+width)\b",
    "height_comparison": r"\b(?:taller|shorter|(?:more|less|greater|lesser|larger|smaller)\s+height)\b",
    "length_comparison": r"\b(?:longer|(?:more|less|greater|lesser|larger|smaller)\s+length)\b",
    "overlap": r"\b(?:overlap|overlaps|overlapping)\b",
    "containment": r"\b(?:inside|within|contains|contained\s+in)\b",
}


def mask_object_descriptions(question, objects):
    text = question
    descriptions = sorted({obj["description"] for obj in objects if isinstance(obj.get("description"), str)}, key=len, reverse=True)
    for description in descriptions:
        phrase = re.sub(r"^(?:the|a|an)\s+", "", description.strip(), flags=re.I)
        if not phrase or phrase.casefold() in {"camera", "viewer", "observer", "agent", "you", "me"}:
            continue
        pattern = r"(?<!\w)(?:(?:the|a|an)\s+)?" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"(?!\w)"
        text = re.sub(pattern, " OBJECT ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def relation_rule_policy():
    return dict(version=RULE_VERSION, tool_choice="llm_image_question", relation_subtype="relation_internal_question_grammar",
                metric_reclassified=False, modifies_objects=False, modifies_frame=False,
                unmatched_policy="failed_clean_visual_fallback", uses_question_name=False, uses_gt=False)


def classify_relation(question, objects=()):
    base = dict(version=RULE_VERSION, source="question_text_grammar", selected_tool="relation",
                modifies_tool_choice=False, modifies_objects=False, modifies_frame=False, uses_question_name=False, uses_gt=False)
    if not isinstance(question, str) or not question.strip():
        return dict(base, status="unmatched", reason="missing_question")
    stem = question.replace("<image>", "").strip().split("\n", 1)[0].strip()
    masked = mask_object_descriptions(stem, objects)
    base["masked_question"] = masked
    if re.fullmatch(r"If\s+you\s+are\s+at\s+.+?,\s*where\s+will\s+you\s+find\s+.+?\?", masked, re.I):
        return dict(base, status="matched", rule="relative_clock_template", intent="direction", answer_type="clock")
    clock = bool(re.search(r"\b(?:clock\s+(?:position|direction)|o['’]?clock)\b", masked, re.I))
    direction = bool(re.search(r"\b(?:direction|bearing)\b.+?\b(?:of|to|from|relative\s+to)\b", masked, re.I))
    angle = bool(re.search(r"\bangle\b", masked, re.I))
    choice = bool(re.match(r"(?:which|who|what\s+object)\b", masked, re.I)
                  or re.match(r"between\b.+?\bwhich\b", masked, re.I))
    assertion = bool(re.match(r"(?:is|are|does|do)\b", masked, re.I)
                     or re.match(r"(?:can|could|would)\s+you\s+(?:confirm|verify|tell\s+me)\s+(?:if|whether)\b", masked, re.I))
    request = bool(re.match(r"(?:what|where|tell\s+me|give\s+me)\b", masked, re.I))
    if re.search(r"\b(?:measure|estimate|calculate)\b", masked, re.I):
        return dict(base, status="unmatched", reason="measurement_request_in_relation_branch")
    relation_text = re.sub(r"\b(?:farther|further)\s+(?:(?:to\s+)?the\s+)?(?=left\b|right\b)", "", masked, flags=re.I)
    matches = [intent for intent, pattern in PATTERNS.items() if re.search(pattern, relation_text, re.I)]
    if re.search(r"\bshorter\b", masked, re.I) and re.search(r"\blength\b", masked, re.I):
        if not re.search(r"\b(?:taller|height)\b", masked, re.I):
            matches.remove("height_comparison")
        if "length_comparison" not in matches:
            matches.append("length_comparison")
    if clock or direction:
        matches.append("direction")
    if angle:
        matches.append("angle")
    if re.match(r"where\b", masked, re.I) and re.search(r"\brelative\s+to\b", masked, re.I):
        for word, intent in (("horizontally", "horizontal_position"), ("vertically", "vertical_position")):
            if re.search(r"\b" + word + r"\b", masked, re.I) and intent not in matches:
                matches.append(intent)
    if len(matches) != 1:
        return dict(base, status="ambiguous" if matches else "unmatched",
                    reason="multiple_relation_families" if matches else "no_supported_relation_phrase", matched_intents=matches)
    intent = matches[0]
    if intent == "direction" and (not request or choice or assertion):
        return dict(base, status="unmatched", reason="unsupported_direction_answer_structure")
    if intent == "direction":
        return dict(base, status="matched", rule="clock_direction_request", intent=intent, answer_type="clock")
    if intent == "angle" and request and not choice and not assertion:
        return dict(base, status="matched", rule="angle_request", intent=intent, answer_type="question_defined")
    if choice or assertion:
        return dict(base, status="matched", rule="object_choice" if choice else "relation_assertion",
                    intent=intent, answer_type="object_choice" if choice else "boolean")
    if re.match(r"where\b", masked, re.I) and intent in {"horizontal_position", "vertical_position", "depth_order"}:
        return dict(base, status="matched", rule="relative_position_request", intent=intent, answer_type="question_defined")
    return dict(base, status="unmatched", reason="unsupported_relation_question_structure")


def parse_relation_question(question, max_objects=4, *, predicted_objects=None):
    from tcot.question_parser import parse_question

    return parse_question(question, "relation", max_objects, predicted_objects=predicted_objects)
