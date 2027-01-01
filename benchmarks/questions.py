"""Project a benchmark onto question-only inputs. Do not copy GT boxes, dimensions or answers."""
import argparse
import json
from pathlib import Path

from tcot.assets import asset


def component(name):
    if not isinstance(name,str) or not name or name in {'.','..'} or Path(name).name != name or '\\' in name:
        raise ValueError('Invalid scene or dataset path component')
    return name


def rows(data, dataset, mode):
    if dataset == 'open3dvqa':
        for group, scenes in data.items():
            for scene, items in scenes.items():
                for item in items:
                    ref = Path(item['image_info']['image_path'].replace('\\','/'))
                    if ref.is_absolute() or '..' in ref.parts:
                        raise ValueError('Unsafe benchmark RGB path')
                    if len(ref.parts)==1:
                        ref = Path('rgb')/ref
                    stem = item.get('query_question') or next(t['value'] for t in item['conversation'] if t['from']=='human')
                    r = dict(id=item['id'], dataset=dataset, image=(Path(component(group))/component(scene)/ref).as_posix(),
                             question=stem.replace('<image>','').strip(),answer_mode=mode)
                    if mode=='mcq':
                        r['mcq_question'] = item['mcq_question']
                    elif item.get('query_question') and stem.strip() == r['question'] and stem != r['question']:
                        r['baseline_question'] = stem
                    yield r
    else:
        if mode != 'mcq':
            raise ValueError('UAVScenes metric requires the original interval MCQ')
        for item in data:
            ref = Path(item['image_path'].replace('\\','/'))
            expected = Path('interval5_'+component(item['scene']))/'interval5_CAM'/ref.name
            if ref != expected and (len(ref.parts)!=1 or ref.name in {'.','..'}):
                raise ValueError('UAVScenes RGB reference disagrees with scene')
            stem = item['question'].splitlines()[0].strip()
            if not stem or item.get('question_short', stem).strip() != stem:
                raise ValueError('UAVScenes short question differs from the MCQ stem')
            yield dict(id=item['id'], dataset=dataset, image=expected.as_posix(), question=stem,
                       answer_mode=mode,mcq_question=item['question'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('open3dvqa','uavscenes'),required=True)
    p.add_argument('--qa',type=Path,required=True)
    p.add_argument('--mode',choices=('mcq','freeform'),required=True)
    p.add_argument('--output',type=Path,required=True,help='New JSONL in the root of the RGB dataset')
    a = p.parse_args(argv)
    out = list(rows(json.loads(a.qa.read_text()),a.dataset,a.mode))
    if not out or len({r['id'] for r in out})!=len(out):
        raise ValueError('Empty dataset or duplicate IDs')
    for r in out:
        asset(a.output.resolve().parent,r['image'])
    with a.output.open('x',encoding='utf8') as f:
        for r in out:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')


if __name__=='__main__':
    main()
