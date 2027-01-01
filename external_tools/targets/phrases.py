import json
import re

SYSTEM_PROMPT = """You are a precise visual target extraction assistant for UAV visual question answering.
Your task is to extract only the visual objects, regions, or object categories that are needed to answer the question.
Do not answer the question. Do not infer which option is correct. Return valid JSON only.
"""

EXTRACTION_INSTRUCTION = """Extract question-grounded visual targets from the UAV scene question.

Return exactly one JSON object with this schema:
{
  "targets": {
    "subject": "one primary target phrase from the question, or empty string",
    "reference": "one reference target phrase from the question, or empty string"
  },
  "relations": [
    {
      "type": "left_of|right_of|above|below|above_comparison|below_comparison|nearer_than|farther_than|distance_to_camera|count|existence|attribute|other",
      "subject": "same phrase as targets.subject when applicable",
      "object": "same phrase as targets.reference when applicable"
    }
  ]
}

Rules:
- Extract only the target phrase(s) needed for grounding; do not answer the question.
- Do not generate prompt variants, synonyms, shortened forms, or extra SAM prompts.
- Keep at most one subject and at most one reference.
- For relation questions like "Is A to the left of B?", set subject=A and reference=B.
- For comparison questions like "Which is above, A or B?", set subject=A and reference=B without deciding the answer.
- For single-target counting, existence, distance, or attribute questions, set subject to the queried object/category and reference to an empty string.
- Preserve the original descriptive target phrase from the question as much as possible.
- Do not include non-visual words such as "which", "does", "appear", "from the viewer's perspective", or answer words.
- If no concrete visual target exists, return empty subject, empty reference, and empty relations.
- Return JSON only. No markdown.

Example:
Question: Which is above, the cluster of rectangular buildings or the dense green vegetation covering ground?
Output:
{
  "targets": {
    "subject": "the cluster of rectangular buildings",
    "reference": "dense green vegetation"
  },
  "relations": [
    {
      "type": "above_comparison",
      "subject": "the cluster of rectangular buildings",
      "object": "dense green vegetation"
    }
  ]
}
"""
def build_messages(question):
    user_text = f"{EXTRACTION_INSTRUCTION}\n\nQuestion: {question}\nOutput:"
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]


def extract_json_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError as exc:
            return None, str(exc)

    return None, "No JSON object found in model output."


def normalize_extraction(parsed):
    if not isinstance(parsed, dict):
        parsed = {}

    raw_targets = parsed.get("targets", {})
    subject = ""
    reference = ""

    if isinstance(raw_targets, dict):
        subject = str(raw_targets.get("subject", "")).strip()
        reference = str(raw_targets.get("reference", "")).strip()
    elif isinstance(raw_targets, list):
        for target in raw_targets:
            if not isinstance(target, dict):
                continue
            phrase = str(target.get("phrase", "")).strip()
            if not phrase:
                continue
            role = str(target.get("role", "")).strip().lower()
            if not subject and role in {"subject", "candidate", "target", "category"}:
                subject = phrase
            elif not reference and role in {"reference", "object", "candidate", "background"}:
                reference = phrase
            elif not subject:
                subject = phrase
            elif not reference:
                reference = phrase

    relations = parsed.get("relations", [])
    if not isinstance(relations, list):
        relations = []

    normalized_relations = []
    for relation in relations:
        if not isinstance(relation, dict):
            continue
        relation_subject = str(relation.get("subject", "")).strip()
        relation_object = str(relation.get("object", "")).strip()
        if not subject and relation_subject:
            subject = relation_subject
        if not reference and relation_object:
            reference = relation_object
        normalized_relations.append(
            {
                "type": str(relation.get("type", "other")).strip() or "other",
                "subject": relation_subject,
                "object": relation_object,
            }
        )

    for relation in normalized_relations:
        if not relation["subject"]:
            relation["subject"] = subject
        if not relation["object"]:
            relation["object"] = reference

    if not normalized_relations and (subject or reference):
        normalized_relations.append(
            {
                "type": "other",
                "subject": subject,
                "object": reference,
            }
        )

    return {
        "targets": {
            "subject": subject,
            "reference": reference,
        },
        "relations": normalized_relations,
    }


def generate_extraction(model, processor, question, max_new_tokens):
    import torch
    messages = build_messages(question)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated_ids = generated_ids[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


class PhraseExtractor:
    def __init__(self, weights, device):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(weights)
        self.model = AutoModelForImageTextToText.from_pretrained(weights, torch_dtype='auto').to(device).eval()

    def __call__(self, stem):
        text = generate_extraction(self.model, self.processor, stem, 256)
        parsed, error = extract_json_object(text)
        if error:
            return {}
        return {k: v for k, v in normalize_extraction(parsed)['targets'].items() if v}
