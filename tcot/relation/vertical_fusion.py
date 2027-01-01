import json
SPATIAL_SYSTEM = "You answer visual spatial questions. Treat predicted geometry as fallible evidence, not ground truth. Return only the final answer."
def clean_visible_response(text: str) -> str:
    """Remove leaked Qwen3.5 thinking/chat-template scaffolding.

    If a closed thinking block is present, the final user-visible answer is
    after the last ``</think>``. If only an unclosed ``<think>`` leaked after a
    visible answer, keep the text before the first leaked marker.
    """
    if not isinstance(text, str) or not text:
        return text
    lower = text.lower()
    close_tag = "</think>"
    open_tag = "<think>"
    if close_tag in lower:
        start = lower.rfind(close_tag) + len(close_tag)
        cleaned = text[start:].strip()
        return cleaned or text.strip()

    cut_positions = []
    for marker in ("assistant\n<think>", "assistant\r\n<think>", open_tag):
        pos = lower.find(marker)
        if pos >= 0:
            cut_positions.append(pos)
    if cut_positions:
        cleaned = text[:min(cut_positions)].strip()
        return cleaned or text.strip()
    return text.strip()

def build_vertical_prompt(question, draft, evidence):
    if evidence.get("status") != "ok" or evidence.get("evidence_type") != "estimated_ground_vertical_3d":
        raise ValueError("Only valid estimated vertical3D evidence may enter fusion")
    compact = {"coordinate_frame": evidence["coordinate_frame"], "ground_estimation": {
        key: evidence["ground_estimation"][key] for key in ("normal_camera", "inlier_fraction", "normal_disagreement_deg", "limitation", "unit")},
        "objects": {role: {key: obj[key] for key in ("prompt", "z_mean", "z_median", "z_p10", "z_p90", "valid_depth_ratio", "definition")}
                    for role, obj in evidence["objects"].items()}, "comparison": evidence["comparison"]}
    return ("Answer the original vertical-position question using the RGB image, the independent DRoPE answer, and the estimated 3D evidence.\n"
            "Z increases along an estimated background-plane normal, not camera y, image y, or camera depth. The estimate uses predicted depth, "
            "pixel intrinsics and cached SAM3 masks, with no GT depth or pose. A dominant lower-image plane may be a slope or roof; its ground identity is not certified.\n"
            "Verify the named objects and subject/reference direction against the image. Compare their visible point-cloud centroid Z values, "
            "not their top edges, screen height, physical size, or camera distance. Z percentiles describe visible surfaces, not confidence intervals.\n"
            "If binding or the estimated frame is unreliable, or there is no clear applicable contradiction, COPY THE INDEPENDENT ANSWER EXACTLY. "
            "If the selected object or yes/no conclusion remains unchanged, also copy it exactly. Otherwise return a concise corrected answer "
            "in the question's original format; preserve provided options and object names. No JSON, explanation, tool call, or mention of evidence.\n\n"
            f"Question:\n{question}\n\nIndependent DRoPE answer:\n{draft}\n\nEstimated vertical 3D evidence:\n"
            + json.dumps(compact, ensure_ascii=False, allow_nan=False))
def resolve_spatial_answer(raw, draft, current):
    text = clean_visible_response(raw)
    if not text or "<tool_call>" in text:
        return draft, "invalid_answer"
    if text.strip() == draft.strip():
        return draft, "verbatim_drope"
    if text == current:
        return current, "verbatim_prior"
    return text, "new_answer"
