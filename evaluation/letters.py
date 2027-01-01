import re
from typing import Optional

_BOXED_RE = re.compile(r"\\boxed\s*\{\s*([ABCD])\s*[.)\]]?\s*\}", re.IGNORECASE)
# Priority 2: "final answer(:)? X" / "answer is X" / "the answer is X" etc.
_FINAL_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:)?\s*[\"'`\(\[]?\s*([ABCD])\b",
    re.IGNORECASE,
)
# Priority 3: last standalone A/B/C/D anywhere in the string.
_ANY_LETTER_RE = re.compile(r"\b([ABCD])\b", re.IGNORECASE)


def extract_letter_cot(response: str) -> Optional[str]:
    """Robustly extract A/B/C/D from a CoT (or plain) response.

    Priority order:
        1. ``\\boxed{X}`` (case-insensitive, tolerant of trailing punct).
        2. ``final answer / answer is / answer: X``.
        3. Last standalone A/B/C/D anywhere in the response.
        4. None (abstain).

    Note: for pure-letter responses like ``"A"`` or ``"A."`` the fallback
    (3) already recovers the letter, so the plain-MCQ baselines are also
    correctly parsed by this function.
    """
    if not response:
        return None
    m = _BOXED_RE.search(response)
    if m:
        return m.group(1).upper()
    m = _FINAL_RE.search(response)
    if m:
        return m.group(1).upper()
    # Take the LAST standalone letter, not the first — for CoT the answer is
    # at the end, while intermediate mentions like "option A costs 4.5 m" are
    # early in the text.
    matches = _ANY_LETTER_RE.findall(response)
    if matches:
        return matches[-1].upper()
    return None
