"""Read scene-relative predictions. Model depth and geometric tool depth are independent inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tcot.relation.geometry import GeometryPolicy, project, resize_mask
from tcot.relation.grounding import mask_aggregation_policy
from tcot.metric.measurement import bbox_mask, filter_outliers, metric_value, select_question_anchors, uav_value
from tcot.relation.offline import AssetIdentityError, OfflineRelationTool, normalize
from tcot.question_parser import UAV_METRIC_TASKS, parse_uav_metric_question
from tcot.metric.selection import axis_rule


def asset(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('Expected a relative asset path')
    path = (root / name).resolve()
    if not path.is_relative_to(root) or '..' in Path(name).parts:
        raise ValueError('Asset outside input directory')
    if not path.is_file():
        raise ValueError('Missing input asset: ' + name)
    return path


def read_predictions(root, row, *, direct=False):
    allowed = {'id', 'image', 'model_depth', 'tool_depth', 'depth_backend', 'question', 'mcq_question',
               'answer_mode', 'dataset', 'targets', 'anchor_masks', 'target_boxes'}
    if not isinstance(row, dict) or set(row) - allowed - {'baseline_question'}:
        raise ValueError('Unexpected sample fields: supply questions and predicted assets only')
    if 'baseline_question' in row and (not isinstance(row['baseline_question'], str) or
            row['baseline_question'].strip() != row.get('question') or row.get('answer_mode') != 'freeform'):
        raise ValueError('Verbatim draft question must differ only by surrounding whitespace')
    required = ('id','image','question','model_depth','dataset') + (() if direct else ('tool_depth','depth_backend'))
    for key in required:
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError('Missing sample field: ' + key)
    if row['dataset'] not in ('open3dvqa', 'uavscenes') or (not direct and row['depth_backend'] not in ('moge2', 'unidepth')):
        raise ValueError('Unsupported dataset or predicted depth backend')
    if row.get('answer_mode', 'freeform') not in ('freeform', 'mcq'):
        raise ValueError('Invalid answer mode')
    if row.get('answer_mode') == 'mcq' and not isinstance(row.get('mcq_question'), str):
        raise ValueError('MCQ mode needs the original question with options')
    for key in (('image', 'model_depth') if direct else ('image', 'model_depth', 'tool_depth')):
        path = asset(root, row[key])
        if key != 'image' and path.suffix.lower() == '.npz':
            with np.load(path, allow_pickle=False) as data:
                if 'cache_config' in data:
                    meta = json.loads(str(data['cache_config'].item()))
                    if meta.get('uses_gt') or meta.get('uses_gt_depth'):
                        raise AssetIdentityError('GT depth cache is not permitted')
    if 'target_boxes' in row:
        boxes = row['target_boxes']
        if (row['dataset'] != 'uavscenes' or not isinstance(boxes, list) or len(boxes) > 2 or
                any(not isinstance(box, list) or len(box) != 4 or
                    not all(type(v) in (int, float) and np.isfinite(v) for v in box) or
                    not (0 <= box[0] < box[2] and 0 <= box[1] < box[3]) for box in boxes)):
            raise ValueError('Expected predicted UAVScenes xyxy boxes only')
    targets = row.get('targets', {})
    if not isinstance(targets, dict) or set(targets) - {'subject', 'reference'}:
        raise ValueError('Expected predicted subject/reference descriptions and masks')
    for value in targets.values():
        if set(value) != {'prompt', 'mask'} or not isinstance(value['prompt'], str) or not value['prompt'].strip():
            raise ValueError('Invalid predicted target record')
        asset(root, value['mask'])
    for key, path in row.get('anchor_masks', {}).items():
        if not normalize(key):
            raise ValueError('Empty anchor category')
        asset(root, path)
    return dict(row, rgb_path=str(asset(root, row['image'])), scene='input', image_name=Path(row['image']).name,
                image_path=row['image'], answer_mode=row.get('answer_mode', 'freeform'))


class Predictions(OfflineRelationTool):
    def __init__(self, root, sample, segmenter=None):
        self.root, self.sample, self.segmenter = root, sample, segmenter
        self.index_path = Path('predictions')
        self.policy = GeometryPolicy()
        self.geometry = self.legacy_relation_cues = True
        self.explicit_depth_cues = self.minimal_relation_cues = False
        self.mask_aggregation = mask_aggregation_policy()
        self.depth_backend, self.depth_root = sample['depth_backend'], None
        objects = [dict(role=role, prompt=v['prompt'], mask_path=v['mask']) for role, v in sample.get('targets', {}).items()]
        self.entries = {sample['id']: dict(dataset=sample['dataset'], scene=sample['scene'], question=sample['question'],
            image_name=sample['image_name'], rgb_sha256=None, objects=objects, target_error=None,
            predicted_objects=[dict(role=o['role'], description=o['prompt'], source='prediction') for o in objects])}

    def mask_path(self, obj):
        return asset(self.root, obj['mask_path'])

    def load_mask(self, obj, image_size, preserve_native=False):
        pred = super().load_mask(obj, image_size, preserve_native)
        pred['path'] = obj['mask_path']
        return pred

    def depth_arrays(self):
        with np.load(asset(self.root, self.sample['tool_depth']), allow_pickle=False) as data:
            if 'cache_config' in data:
                config = json.loads(str(data['cache_config'].item()))
                if config.get('uses_gt') or config.get('uses_gt_depth'):
                    raise AssetIdentityError('Predicted depth required')
            if 'backend' in data and str(data['backend'].item()) != self.depth_backend:
                raise AssetIdentityError('Depth backend mismatch')
            depth = np.asarray(data['depth'], dtype=np.float64)
            k = data['K'] if 'K' in data else data['intrinsics']
            valid = data['valid_mask'].astype(bool) if 'valid_mask' in data else np.ones_like(depth, dtype=bool)
        if depth.ndim != 2 or depth.shape != valid.shape:
            raise ValueError('Expected depth and optional validity mask on the same 2D canvas')
        return depth, k, valid

    def load_depth(self, sample):
        depth, k, valid = self.depth_arrays()
        valid &= np.isfinite(depth) & (depth > self.policy.min_depth) & (depth < self.policy.max_depth)
        return np.where(valid, depth, np.nan), k, valid, dict(backend=self.depth_backend, path=sample['tool_depth'], uses_gt=False)

    def metric(self, image, choices):
        s = self.sample
        d, k, valid_cache = self.depth_arrays()
        uav = s['dataset'] == 'uavscenes'
        if abs(d.shape[1] / d.shape[0] - image.width / image.height) > .02 or (uav and d.shape != (image.height, image.width)):
            raise ValueError('Predicted depth is not aligned with the RGB canvas')
        valid = np.isfinite(d) & (d > .5) & (d < (65000 if uav else 10000))
        xyz = project(np.where(valid, d, np.nan), k)
        req, why = parse_uav_metric_question(s['question']) if uav else self.parse_task('metric', s)
        if not req or req['interpretation']['frame'] in {'world','object_facing'}:
            raise ValueError('Unresolved metric task: ' + str(why.get('reason', 'unsupported frame')))
        intent = req['interpretation']['intent']
        if uav:
            boxes = s.get('target_boxes', [])
            expected = 2 if intent == 'distance_between_objects' else 1
            if len(boxes) != expected:
                raise ValueError('Missing predicted target boxes')
            targets = [bbox_mask(box, image.size, d.shape) for box in boxes]
            value = uav_value(UAV_METRIC_TASKS[intent], d, k, *boxes)
        else:
            targets = []
            for target in req['objects']:
                matches = [o for o in self.record(s)['objects'] if normalize(o['prompt']) == normalize(target['description'])]
                if len(matches) != 1:
                    raise ValueError('Cannot uniquely bind predicted target mask')
                prediction = self.load_mask(matches[0], image.size)
                targets.append(resize_mask(np.any(prediction['masks'], axis=0), d.shape))
            value = metric_value(intent, *(filter_outliers(xyz[m & valid]) for m in targets))
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Nonpositive raw target measurement')
        candidates = []
        for choice in choices:
            category = choice['category']
            paths = {p for label,p in s.get('anchor_masks', {}).items() if normalize(label) == normalize(category)}
            if len(paths) > 1:
                raise ValueError('Ambiguous predicted category masks')
            if paths:
                pred = self.load_mask(dict(prompt=category, mask_path=paths.pop()), image.size, True)
            elif self.segmenter is not None:
                pred = self.segmenter(s['rgb_path'], category, image.size)
            else:
                continue
            if pred['identity'] != 'separate_predicted_instances' or pred['native_masks'].shape[1:] != (image.height, image.width):
                raise ValueError('Anchor masks must be separate instances on the original RGB canvas')
            rule = axis_rule(choice)
            for index, mask in enumerate(pred['masks']):
                ys, xs = np.nonzero(mask)
                if not len(xs):
                    continue
                rec = dict(id=f"{choice['selection_id']}:{index}", size_axis=choice['size_axis'],
                    description=choice['description'], stability_reason=choice['stability_reason'],
                    bbox_xyxy=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1],
                    touches_image_border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()),
                    score=float(pred['scores'][index]) if pred['scores'] else None,
                    mask_pixel_sha256=hashlib.sha256(mask.tobytes()).hexdigest())
                rec.update(physical_axis_assumption=rule['assumption'], selection_id=choice['selection_id'],
                           inventory_object_ids=choice['inventory_object_ids'])
                candidates.append(dict(record=rec, category=category, rule=rule, mask=resize_mask(mask, d.shape)))
        chosen = select_question_anchors(xyz, valid & valid_cache, targets, candidates)
        if not chosen['selected']:
            raise ValueError('No eligible independent predicted anchor instance')
        # Keep internal mask fingerprints and ranking diagnostics out of the model context.
        anchors = []
        for selected in chosen['selected']:
            anchor = {key: selected[key] for key in ('id', 'class_name', 'physical_axis', 'measurement', 'raw_extent',
                      'measured_axis_xyz', 'valid_point_count', 'bbox_xyxy', 'physical_axis_assumption')}
            anchor['status'] = 'predicted_candidate_not_verified_anchor'
            anchor.update({key: selected[key] for key in ('size_axis', 'description', 'stability_reason',
                                                         'selection_id', 'inventory_object_ids')})
            anchor['instance_binding_verified'] = False
            anchors.append(anchor)
        semantics = ('legacy_predicted_bbox_center_median_depth_and_max_pixel_span_times_z_over_fx; not_SAM_target_masks'
                     if uav else 'legacy_open3dvqa_camera_AABB_extents_pair_AABB_centers_ego_mean; not_certified_full_object_geometry')
        return dict(status='available', reason=None, intent=intent, raw_target_measurement=value,
                    measurement_units='shared_predicted_geometry_units', anchors=anchors,
                    scale_power=3 if intent == 'volume' else 1, measurement_semantics=semantics,
                    candidate_selection=chosen['selection'], plane_status=chosen['plane_status'],
                    anchor_selection_source='frozen_model_categories', depth_backend=self.depth_backend,
                    priors_source='model_generated_not_cached_typical_sizes', uses_gt=False, calibrated_answer_supplied=False)
