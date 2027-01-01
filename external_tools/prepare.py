"""Run one independent perception stage and bind its predictions to a portable manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tcot.assets import asset, read_predictions

FIELDS = {'id','dataset','image','question','baseline_question','mcq_question','answer_mode','model_depth','tool_depth','depth_backend',
          'targets','anchor_masks','target_boxes','target_phrases'}


def token(*values):
    return hashlib.sha256(json.dumps(values,ensure_ascii=False).encode()).hexdigest()[:32]


def prepare(rows, root, directory, stage, predictor, *, categories=()):
    seen, depths, anchors = set(), {}, {}
    result = []
    def save(key, arrays):
        path = directory / (key+'.npz')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:
            np.savez_compressed(f, **arrays)
        return path.relative_to(root).as_posix()
    for original in rows:
        r = dict(original)
        if set(r)-FIELDS or not all(isinstance(r.get(k),str) and r[k].strip() for k in ('id','image','question')):
            raise ValueError('Expected question-only input with portable assets, not raw benchmark annotations')
        if r['id'] in seen or r.get('dataset') not in ('open3dvqa','uavscenes'):
            raise ValueError('Duplicate ID or unsupported dataset')
        seen.add(r['id'])
        path = asset(root,r['image'])
        image_key = r['image']
        if stage in ('da3','moge2','unidepth'):
            key = (r['dataset'], image_key) if stage == 'da3' else image_key
            if key not in depths:
                name = Path(image_key).with_suffix('')
                if stage == 'da3' and r['dataset'] == 'uavscenes':
                    arrays = predictor(path, dataset='uavscenes')
                    name = Path('uavscenes') / name
                else:
                    arrays = predictor(path)
                depths[key] = save(str(name), arrays)
            if stage == 'da3':
                r['model_depth'] = depths[key]
            else:
                r.update(tool_depth=depths[key],depth_backend=stage)
        elif stage == 'phrases' and r['dataset']=='open3dvqa':
            r['target_phrases'] = predictor(r['question'])
        elif stage == 'masks' and r['dataset']=='open3dvqa':
            if 'target_phrases' not in r:
                raise ValueError('Run the phrases stage first')
            roles = r.pop('target_phrases')
            if set(roles)-{'subject','reference'}:
                raise ValueError('Unexpected target role')
            with Image.open(path) as image:
                masks = predictor.targets(path,roles,image.size) if roles else {}
            r['targets'] = {}
            for role, rec in masks.items():
                arrays = {k:rec[k] for k in ('masks','prompt','query')}
                if rec['scores']:
                    arrays['scores'] = rec['scores']
                r['targets'][role] = dict(prompt=rec['prompt'],mask=save(token(r['id'],role),arrays))
        elif stage == 'boxes' and r['dataset']=='uavscenes':
            if r['question'] != r['mcq_question'].splitlines()[0].strip():
                raise ValueError('Target grounding requires the unmodified MCQ stem')
            r['target_boxes'] = predictor(path,r['question'])
        elif stage == 'anchors':
            r['anchor_masks'] = dict(r.get('anchor_masks',{}))
            with Image.open(path) as image:
                for category in categories:
                    key = (image_key,category)
                    if key not in anchors:
                        pred = predictor(path,category,image.size)
                        arrays = dict(prompt=category,masks=pred['masks'])
                        if pred['scores']:
                            arrays['scores'] = pred['scores']
                        anchors[key] = save(token(*key),arrays)
                    r['anchor_masks'][category] = anchors[key]
        elif stage == 'finalize':
            read_predictions(root,r)
        result.append(r)
    if not result:
        raise ValueError('Empty input')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('da3','moge2','unidepth','phrases','masks','boxes','anchors','finalize'))
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='New JSONL in the same directory as the input')
    parser.add_argument('--weights',help='Upstream model identifier or user-supplied checkpoint')
    parser.add_argument('--device',default='cuda:0',help='DA3, MoGe, UniDepth, Qwen and DINO device; for SAM use CUDA_VISIBLE_DEVICES')
    parser.add_argument('--category',action='append',default=[],help='Anchor cache only; repeat for each category')
    parser.add_argument('--fp16',action=argparse.BooleanOptionalAction,default=True,help='MoGe CUDA inference only')
    args = parser.parse_args(argv)
    root = args.input.resolve().parent
    out = args.output.resolve()
    if out.parent != root or out.exists():
        parser.error('Output must be a new JSONL beside the input to preserve relative paths')
    directory = out.with_name(out.name+'.assets')
    if directory.exists():
        parser.error('Asset destination already exists; choose a new output name')
    if args.stage!='finalize' and not args.weights:
        parser.error('Model stages need --weights')
    if args.stage=='anchors' and not args.category:
        parser.error('Supply at least one --category, or use online SAM at inference')
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    predictor = None
    if args.stage in ('da3','moge2','unidepth'):
        from .depth.extract import DepthPredictor
        predictor = DepthPredictor(args.stage,args.weights,args.device,fp16=args.fp16)
    elif args.stage=='phrases':
        from .targets.phrases import PhraseExtractor
        predictor = PhraseExtractor(args.weights,args.device)
    elif args.stage in ('masks','anchors'):
        from .segmentation.sam import CategorySegmenter
        predictor = CategorySegmenter(args.weights,max_objects=16 if args.stage=='masks' else 256)
    elif args.stage=='boxes':
        from .targets.boxes import BoxPredictor
        predictor = BoxPredictor(args.weights,args.device)
    if args.stage in ('da3','moge2','unidepth','masks','anchors'):
        directory.mkdir()
    result = prepare(rows,root,directory,args.stage,predictor,categories=args.category)
    with out.open('x',encoding='utf8') as f:
        for row in result:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    print(f'{args.stage}: wrote {len(result)} records to {out.name}')


if __name__=='__main__':
    main()
