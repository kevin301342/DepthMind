"""SAM session API shared by question-target preparation and online anchor lookup."""
from contextlib import contextmanager

import numpy as np

from tcot.relation.geometry import resize_mask
from .queries import build_sam_query_candidates


class CategorySegmenter:
    def __init__(self, checkpoint, max_objects=256):
        self.checkpoint = checkpoint
        self.max_objects = max_objects
        self.predictor = None

    @contextmanager
    def session(self, path):
        if self.predictor is None:
            from sam3.model_builder import build_sam3_predictor
            self.predictor = build_sam3_predictor(checkpoint_path=str(self.checkpoint), version='sam3.1',
                compile=False, warm_up=False, use_fa3=False, async_loading_frames=False,
                max_num_objects=self.max_objects, multiplex_count=16)
        sid = self.predictor.handle_request(dict(type='start_session', resource_path=str(path)))['session_id']
        try:
            yield sid
        finally:
            self.predictor.handle_request(dict(type='close_session', session_id=sid))

    def query(self, sid, text, size):
        outputs = self.predictor.handle_request(dict(type='add_prompt', session_id=sid, frame_index=0,
            text=text, output_prob_thresh=.5)).get('outputs', {})
        def array(key):
            value = outputs.get(key, [])
            if value is None:
                return np.array([])
            return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)
        masks = array('out_binary_masks')
        w,h = size
        if masks.size:
            masks = np.stack([resize_mask(m > 0,(h,w)) for m in masks.reshape((-1, *masks.shape[-2:]))])
        else:
            masks = np.empty((0,h,w), bool)
        scores = array('out_probs').reshape(-1).tolist()
        if scores and len(scores) != len(masks):
            raise ValueError('SAM instance scores and masks disagree')
        return dict(native_masks=masks, masks=masks, scores=scores, identity='separate_predicted_instances')

    def __call__(self, path, category, size):
        with self.session(path) as sid:
            return self.query(sid, category, size)

    def targets(self, path, roles, size):
        records = {}
        with self.session(path) as sid:
            for role, phrase in roles.items():
                if role == 'reference' and phrase == roles.get('subject'):
                    continue
                for query in build_sam_query_candidates(phrase):
                    pred = self.query(sid, query, size)
                    if len(pred['masks']):
                        records[role] = dict(prompt=phrase, query=query, masks=pred['masks'][:3], scores=pred['scores'][:3])
                        break
        return records
