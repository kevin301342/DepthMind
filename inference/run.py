import argparse
import json
from pathlib import Path

from PIL import Image

from tcot.assets import Predictions, asset, read_predictions
from inference.pipeline import infer


def main(argv=None):
    parser = argparse.ArgumentParser(description='DRoPE + TCOT spatial question answering')
    parser.add_argument('--input', required=True, type=Path, help='JSONL; assets are relative to its directory')
    parser.add_argument('--check-inputs', action='store_true', help='Validate input records and paths without loading models')
    parser.add_argument('--model', help='Base model directory or supported Hugging Face identifier')
    parser.add_argument('--adapter', type=Path, help='Local matching PEFT + DRoPE adapter')
    parser.add_argument('--output', type=Path, help='New output JSONL (never overwrite)')
    parser.add_argument('--entry', choices=('auto','relation','metric','drope'), default='auto',
                        help='Restrict tool execution for separate benchmark subsets; does not override model routing')
    parser.add_argument('--max-pixels', type=int, help='Tool processor budget; default depends on entry')
    parser.add_argument('--device-map', default='auto')
    parser.add_argument('--sam-checkpoint', type=Path, help='Optional SAM checkpoint for uncached anchor categories')
    args = parser.parse_args(argv)
    root = args.input.resolve().parent
    with args.input.open(encoding='utf8') as f:
        samples = [read_predictions(root,json.loads(line),direct=args.entry=='drope') for line in f if line.strip()]
    if not samples or len({s['id'] for s in samples}) != len(samples):
        parser.error('Expected at least one sample and unique IDs')
    if args.check_inputs:
        print(f'Validated {len(samples)} input records and referenced asset paths. No inference performed.')
        return
    if not args.model or not args.adapter or not args.output:
        parser.error('Inference requires --model, --adapter and --output')
    if args.output.exists():
        parser.error('Choose a new output file')
    budget = args.max_pixels if args.max_pixels is not None else (16777216 if args.entry == 'metric' else 1003520)
    if budget < 1:
        parser.error('--max-pixels must be positive')
    if args.sam_checkpoint and not args.sam_checkpoint.is_file():
        parser.error('Missing SAM checkpoint')
    from inference.runtime import Runtime
    from external_tools.segmentation.sam import CategorySegmenter
    runtime = Runtime.load(args.model,args.adapter,mode='drope',max_pixels=budget,device_map=args.device_map,baseline_context=True)
    segmenter = CategorySegmenter(args.sam_checkpoint) if args.sam_checkpoint else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:
        for s in samples:
            with Image.open(s['rgb_path']) as source:
                image = source.convert('RGB')
            try:
                tool = None if args.entry == 'drope' else Predictions(root,s,segmenter)
                result = infer(runtime,image,s,tool,str(asset(root,s['model_depth'])),args.entry)
                f.write(json.dumps(result,allow_nan=False,ensure_ascii=False)+'\n')
                f.flush()
            finally:
                image.close()


if __name__ == '__main__':
    main()
