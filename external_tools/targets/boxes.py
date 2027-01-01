"""Question-only Grounding DINO localization for UAVScenes (no QA metadata)."""
import math
import re

from PIL import Image

from tcot.question_parser import parse_uav_metric_question


GRID = {name: (col, row) for row, names in enumerate((
    ('top-left', 'top', 'top-right'),
    ('middle-left', 'center', 'middle-right'),
    ('bottom-left', 'bottom', 'bottom-right'),
)) for col, name in enumerate(names)}


def ordered_queries(stem):
    request, _ = parse_uav_metric_question(stem)
    if not request:
        return []
    queries = [obj['description'] for obj in request['objects']]
    if any(not q or q not in stem for q in queries):
        raise ValueError('Target description is not present in the question')
    return queries


def caption(queries):
    phrases = dict.fromkeys(' '.join(q.rstrip('.').lower().split()) for q in queries)
    return '. '.join(phrases) + '.'


def rank_boxes(query, boxes, scores, size, *, paired=False):
    w, h = size
    match = re.search(r'\bin the ([a-z-]+) region(?: of the image)?$', query.lower())
    # Pair assignment has a fixed center prior for an unqualified phrase, not an instance hint.
    cell = GRID[match[1]] if match else (GRID['center'] if paired else None)
    centers = (.166, .5, .833)
    ranked = []
    for index, (box, score) in enumerate(zip(boxes, scores, strict=True)):
        if not all(math.isfinite(v) for v in [*box, score]):
            raise ValueError('Non-finite GDINO detection')
        if cell is not None:
            x1, y1, x2, y2 = box
            dx = (x1+x2)/2 - centers[cell[0]]*w
            dy = (y1+y2)/2 - centers[cell[1]]*h
            d = math.sqrt(dx*dx + dy*dy) / math.sqrt(w*w + h*h)
            score *= math.exp(-10*d*d)
        ranked.append((float(score), box, index))
    return sorted(ranked, key=lambda pair: -pair[0])


def select_boxes(queries, boxes, scores, size):
    if len(queries) not in (1, 2) or len(boxes) < len(queries):
        return []
    ranks = [rank_boxes(q, boxes, scores, size, paired=len(queries)==2) for q in queries]
    chosen = [None] * len(queries)
    taken = set()
    for role in sorted(range(len(queries)), key=lambda i: -ranks[i][0][0]):
        _, chosen[role], index = next(r for r in ranks[role] if r[2] not in taken)
        taken.add(index)
    w, h = size
    if any(not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h) for x1, y1, x2, y2 in chosen):
        return []
    return chosen


class BoxPredictor:
    def __init__(self, weights, device):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.processor = AutoProcessor.from_pretrained(weights)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(weights).to(device).eval()
        self.device = device

    def __call__(self, path, stem):
        import torch
        queries = ordered_queries(stem)
        if len(queries) not in (1, 2):
            return []
        with Image.open(path) as source:
            image = source.convert('RGB')
        inp = self.processor(images=image, text=caption(queries), return_tensors='pt').to(self.device)
        with torch.inference_mode():
            out = self.model(**inp)
        det = self.processor.post_process_grounded_object_detection(out, inp.input_ids, threshold=.1, text_threshold=.1,
                                                                   target_sizes=[(image.height, image.width)])[0]
        return select_boxes(queries, det['boxes'].detach().cpu().tolist(), det['scores'].detach().cpu().tolist(), image.size)
