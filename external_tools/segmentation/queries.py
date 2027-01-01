from typing import List
import re

def add_unique_candidate(candidates: List[str], text: str) -> None:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return
    if text.lower() not in {candidate.lower() for candidate in candidates}:
        candidates.append(text)

def build_sam_query_candidates(prompt: str) -> List[str]:
    candidates: List[str] = []
    normalized = re.sub(r"\s+", " ", prompt.strip())
    add_unique_candidate(candidates, normalized)

    simplified = re.sub(r"^(the|a|an)\s+", "", normalized, flags=re.IGNORECASE)
    add_unique_candidate(candidates, simplified)

    modifier_splits = [
        " with ",
        " featuring ",
        " including ",
        " containing ",
        " covered with ",
        " located ",
        " on the ",
        " in the ",
        " near the ",
    ]
    for split_token in modifier_splits:
        for source in [normalized, simplified]:
            lowered = source.lower()
            index = lowered.find(split_token)
            if index > 0:
                add_unique_candidate(candidates, source[:index])

    words = simplified.split()
    if len(words) > 4:
        add_unique_candidate(candidates, " ".join(words[-4:]))
        add_unique_candidate(candidates, " ".join(words[-3:]))
    return candidates
