from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from pathlib import Path

from evaluation.letters import extract_letter_cot

BINS = {
    "abs_distance_ego": ([0, 50, 80, 110, math.inf], ["<50 m", "50-80 m", "80-110 m", ">110 m"]),
    "abs_size_horiz": ([0, 5, 10, 20, math.inf], ["<5 m", "5-10 m", "10-20 m", ">20 m"]),
    "abs_distance_obj": ([0, 20, 50, 100, math.inf], ["<20 m", "20-50 m", "50-100 m", ">100 m"]),
}
def read_predictions(paths):
    rows, ids = [], set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a JSON object in {path}:{number}")
                sid = row.get("id")
                if not isinstance(sid, str) or not sid or sid in ids:
                    raise ValueError(f"Invalid or duplicate ID in {path}:{number}: {sid}")
                ids.add(sid)
                rows.append(row)
    return rows


def load_benchmark(path, max_samples=None):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("UAVScenes benchmark must be a nonempty JSON list")
    ids = set()
    for row in rows:
        sid = row.get("id")
        task = row.get("task")
        if not isinstance(sid, str) or not sid or sid in ids:
            raise ValueError(f"Invalid or duplicate benchmark ID: {sid}")
        ids.add(sid)
        if task not in BINS:
            raise ValueError(f"Unsupported UAVScenes task: {task}")
        for key in ("scene", "subset", "image_path", "question"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing {key}: {sid}")
        scene = row["scene"]
        if Path(scene).name != scene or scene in {".", ".."}:
            raise ValueError(f"Scene must be a single directory name: {sid}")
        edges, labels = BINS[task]
        if row.get("choices") != labels or row.get("answer_letter") not in {"A", "B", "C", "D"}:
            raise ValueError(f"Requires the frozen UAVScenes fixed-interval options: {sid}")
        option_lines = re.findall(r"^\(([ABCD])\)\s*(.*?)\s*$", row["question"], re.MULTILINE)
        if option_lines != list(zip("ABCD", labels)):
            raise ValueError(f"Question options do not match choices: {sid}")
        value = row.get("gt_value_m")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Missing finite authoritative GT: {sid}")
        indices = [i for i in range(4) if edges[i] < value < edges[i + 1]]
        if len(indices) != 1 or row["answer_letter"] != "ABCD"[indices[0]]:
            raise ValueError(f"GT is on a strict interval boundary or has an incorrect letter: {sid}")
        label = labels[indices[0]]
        if any(key in row and row[key] != label for key in ("answer_label", "gt_bin")):
            raise ValueError(f"GT label metadata does not match the interval: {sid}")
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        rows = rows[:max_samples]
    return rows


def extract_letter(response, protocol):
    if protocol == "cot":
        return extract_letter_cot(response)
    if protocol == "legacy-direct":
        match = re.search(r"[A-D]", (response or "").upper())
    elif protocol == "first-letter":
        match = re.search(r"\b([A-D])\b", response or "", re.IGNORECASE)
    else:
        raise ValueError(f"Unknown letter parser: {protocol}")
    return match.group(0).upper() if match else None

def write_atomic(path, value, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".uavscenes-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            if jsonl:
                for row in value:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
