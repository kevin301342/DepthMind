"""Join saved answers with the designated benchmark for evaluation only; never recompute answers."""
import argparse
import json
from pathlib import Path

from benchmarks.questions import rows


def convert(data, predictions, dataset, mode):
    expected = list(rows(data,dataset,mode))
    indexed = {r['id']:r for r in predictions}
    if len(indexed)!=len(predictions) or len(expected)!=len(indexed) or {r['id'] for r in expected}!=set(indexed):
        raise ValueError('Expected complete, unique matching IDs')
    for r in expected:
        pred = indexed[r['id']]
        if pred['image']!=r['image'] or not isinstance(pred['answer'],str):
            raise ValueError('Saved response/image mismatch')
    if dataset=='uavscenes':
        return [dict(id=r['id'],response=indexed[r['id']]['answer'],branch=indexed[r['id']].get('branch','unknown')) for r in expected]
    questions = {r['id']:r for r in expected}
    result = {}
    for group,scenes in data.items():
        result[group] = {}
        for scene,items in scenes.items():
            dest = result[group][scene] = []
            for item in items:
                sid = item['id']
                out = dict(id=sid,qa_info=item.get('qa_info',{}),question=questions[sid]['question'],response=indexed[sid]['answer'])
                if mode=='mcq':
                    out.update(mcq_question=item['mcq_question'],mcq_answer=item['mcq_answer'],mcq_tier=item.get('mcq_tier'))
                else:
                    out['answer'] = next(turn['value'] for turn in item['conversation'] if turn['from']=='gpt')
                dest.append(out)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('open3dvqa','uavscenes'),required=True)
    p.add_argument('--mode',choices=('freeform','mcq'),required=True)
    p.add_argument('--qa',required=True,type=Path)
    p.add_argument('--responses',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args(argv)
    pred=[json.loads(s) for s in a.responses.read_text().splitlines() if s.strip()]
    result=convert(json.loads(a.qa.read_text()),pred,a.dataset,a.mode)
    with a.output.open('x',encoding='utf8') as f:
        if a.dataset=='uavscenes':
            for row in result:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
        else:
            json.dump(result,f,ensure_ascii=False)


if __name__=='__main__':
    main()
