import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from inference.run import main
from tcot.assets import Predictions, read_predictions
from inference.pipeline import infer
from tcot.metric.reports import parse_final_report


class PublicInferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.image = Image.new('RGB', (64,64))
        self.addCleanup(self.image.close)
        self.image.save(self.root/'frame.png')
        d = np.full((64,64),10.)
        np.save(self.root/'model.npy',d)
        np.savez(self.root/'depth.npz',depth=d,K=[[60.,0,32],[0,60,32],[0,0,1]])
        for name,x in [('car',3),('lamp',38)]:
            masks = np.zeros((1,64,64),bool)
            masks[0,18:32,x:x+12] = True
            np.savez(self.root/(name+'.npz'),masks=masks,prompt=name)
        self.row = dict(id='one',dataset='open3dvqa',image='frame.png',question='How wide is the car?',
            answer_mode='mcq',mcq_question='How wide is the car?\nA. 1 m\nB. 2 m\nC. 3 m\nD. 4 m',
            model_depth='model.npy', tool_depth='depth.npz',depth_backend='moge2',
            targets=dict(subject=dict(prompt='car', mask='car.npz')), anchor_masks={'lamp':'lamp.npz'})
        self.choice = dict(category='lamp',description='standing lamp',size_axis='height',physical_axis='base to top',
            measurement='dominant_3d_pca_extent',stability_reason='common design',inventory_object_ids=['inventory_1'])

    def make(self):
        s = read_predictions(self.root,self.row)
        return s, Predictions(self.root,s)

    def test_check_inputs_no_model(self):
        path = self.root/'input.jsonl'
        path.write_text(json.dumps(self.row)+'\n')
        with patch('inference.runtime.Runtime.load',side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
            main(['--input',str(path),'--check-inputs'])

    def test_relative_assets_and_no_answers(self):
        for changes in (dict(image='../external.png'),dict(model_depth=str(self.root/'model.npy')),dict(answer='D')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                read_predictions(self.root,dict(self.row,**changes))

    def test_reject_gt_depth_or_additional_draft_text(self):
        np.savez(self.root/'labels.npz',depth=np.ones((4,4)),cache_config=json.dumps({'uses_gt_depth':True}))
        for changes in (dict(model_depth='labels.npz'), dict(tool_depth='labels.npz'),
                        dict(answer_mode='freeform',baseline_question=self.row['question']+' Answer: D'),
                        dict(dataset='uavscenes',target_boxes=[{'bbox_px':[0,0,3,3],'answer':'A'}])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                read_predictions(self.root,dict(self.row,**changes))

    def test_partial_relation_keeps_verbatim_independent_draft(self):
        stem = 'Is the car to the left of the lamp in the image?'
        self.row.update(question=stem, baseline_question=stem+' ',answer_mode='freeform')
        s, tool = self.make()
        rt = Mock(model_type='qwen3_vl')
        rt.generate.return_value = '<tool_call>{"name":"relation"}</tool_call>'
        rt.generate_baseline.return_value = 'Independent answer'
        partial = dict(task={'intent':'lateral'}, status='partial', observations=[dict(kind='image_displacement',value=1)])
        with patch.object(tool, 'run', return_value=(partial,None)):
            out = infer(rt,self.image,s,tool,'model.npy','relation')
        self.assertEqual(out['answer'],'Independent answer')
        self.assertTrue(rt.generate_baseline.call_args.args[0][-1]['content'][-1]['text'].endswith(stem+' '))
        rt.generate.assert_called_once()

    def test_relation_fusion_uses_only_applicable_cues(self):
        self.row.update(question='Is the car to the left of the lamp in the image?',answer_mode='freeform')
        self.row['targets']['reference'] = dict(prompt='lamp',mask='lamp.npz')
        s, tool = self.make()
        rt = Mock(model_type='qwen35')
        rt.generate.side_effect = ['<tool_call>{"name":"relation"}</tool_call>', 'Yes, the car is on the left.']
        rt.generate_baseline.return_value = 'Independent answer'
        result = infer(rt,self.image,s,tool,'model.npy','relation')
        self.assertEqual(result['branch'],'relation')
        self.assertEqual(result['cue_kinds'],['image_displacement'])
        self.assertEqual(result['anchors_used'],0)
        serialized = str(rt.generate.call_args.args[0])
        self.assertNotIn('lamp.npz', serialized)
        self.assertNotIn(str(self.root), serialized)
        self.assertIn('image_displacement', serialized)

    def test_wrong_route_uses_draft(self):
        s,tool = self.make()
        rt = Mock()
        rt.generate.return_value = '<tool_call>{"name":"relation"}</tool_call>'
        rt.generate_baseline.return_value = 'B'
        out = infer(rt,self.image,s,tool,'model.npy','metric')
        self.assertEqual((out['branch'],out['answer'],out['anchors_used']),('direct','B',0))
        self.assertEqual(rt.generate.call_count,1)

    def test_frozen_selector_contracts_and_fallbacks(self):
        from tcot.metric.selection import MEASUREMENTS, PCA_MEASUREMENTS
        for dataset, model, profile, native in [
            ('open3dvqa','qwen3_vl','inventory_v6',False), ('open3dvqa','qwen3_5','six',True),
            ('uavscenes','qwen3_vl','pca',False), ('uavscenes','qwen3_5','pca',False),
        ]:
            with self.subTest(dataset=dataset, model=model):
                s = read_predictions(self.root, dict(self.row,dataset=dataset))
                rt = Mock(model_type=model)
                rt.generate.side_effect = ['<tool_call>{"name":"metric"}</tool_call>',
                    '{"objects":[{"category":"lamp"}]}', '{"anchor_candidates":[]}', 'C']
                rt.generate_baseline.return_value = 'B'
                out = infer(rt,self.image,s,Mock(),'model.npy','metric')
                self.assertEqual(out['anchor_profile'],profile)
                self.assertEqual(out['answer'],'B' if native else 'C')
                route,inventory,selection = rt.generate.call_args_list[:3]
                self.assertNotIn('A. 1 m',str(route.args[0]))
                self.assertNotIn('A. 1 m',str(selection.args[0]))
                self.assertTrue(inventory.kwargs['selection'] and selection.kwargs['selection'])
                fields = selection.kwargs['json_schema']['properties']['anchor_candidates']['items']['properties']
                self.assertEqual(fields['measurement']['enum'],list(PCA_MEASUREMENTS if profile=='pca' else MEASUREMENTS))
                if profile != 'inventory_v6':
                    self.assertEqual(fields['inventory_object_ids']['items']['enum'],['inventory_1'])
                if native:
                    self.assertEqual(rt.generate_baseline.call_args.args[1],8)
                else:
                    self.assertEqual(rt.generate.call_args.args[1],32)

    def test_metric_end_to_end_mock_model(self):
        s,tool = self.make()
        rt = Mock(model_type='qwen3_5')
        evidence = dict(anchors=[dict(id='anchor_1:0',prior_size_m=2.,raw_extent=2.,s_i=1.)],
            scale_s=1.,scale_power=1,raw_target_measurement=2.,calibrated_estimate=2.,verified_estimate=2.,
            option_comparisons=[dict(letter=l,value=i,absolute_difference=abs(i-2),verified_absolute_difference=abs(i-2)) for i,l in enumerate('ABCD',1)],answer='D')
        rt.generate.side_effect = ['<tool_call>{"name":"metric"}</tool_call>',json.dumps(dict(objects=[dict(category='lamp')])),
            json.dumps(dict(anchor_candidates=[self.choice])),json.dumps(dict(priors=[dict(id='anchor_1:0',size_m=2.,reason='typical lamp height')])),json.dumps(evidence)]
        with patch('tcot.assets.filter_outliers',side_effect=lambda points:points), patch('tcot.metric.measurement.filter_outliers',side_effect=lambda points:points):
            out = infer(rt,self.image,s,tool,'model.npy','metric')
        self.assertEqual((out['branch'],out['answer'],out['anchors_used']),('metric','D',1))
        self.assertFalse(out['report']['selection_checks']['answer_matches_reported_minimum'])
        self.assertEqual(rt.generate.call_args_list[-1].args[1],1024)

    def test_metric_recall_inputs_by_dataset_and_answer_mode(self):
        open3d_calls = []
        for dataset, mode in [('open3dvqa','mcq'), ('open3dvqa','freeform'), ('uavscenes','mcq')]:
            with self.subTest(dataset=dataset, mode=mode):
                self.row.update(dataset=dataset, answer_mode=mode)
                visual = dataset == 'open3dvqa'
                if not visual:
                    self.row.update(question='How far is the car from the drone?', target_boxes=[[3,18,15,32]])
                s, tool = self.make()
                rt = Mock()
                record = dict(size_m=None, reason='declined')
                if visual and mode=='mcq':
                    record['id'] = 'anchor_1:0'
                rt.generate.side_effect = ['<tool_call>{"name":"metric"}</tool_call>',
                    json.dumps(dict(objects=[dict(category='lamp')])), json.dumps(dict(anchor_candidates=[self.choice])),
                    json.dumps(dict(priors=[record])), 'B']
                with patch('tcot.assets.filter_outliers',side_effect=lambda points:points), patch('tcot.metric.measurement.filter_outliers',side_effect=lambda points:points):
                    out = infer(rt,self.image,s,tool,'model.npy','metric')
                self.assertEqual(out['reason'], 'model declined all candidate priors')
                expected = ('class_axis_rgb_v1' if mode=='freeform' else
                            'visual_candidates_v2' if visual else 'class_axis_only_v1')
                self.assertEqual(out['prior_profile'], expected)
                if mode == 'freeform':
                    self.assertEqual(rt.generate.call_args.args[1],256)
                    self.assertNotIn('option letter', str(rt.generate.call_args.args[0]))
                prior = rt.generate.call_args_list[3]
                messages, budget, depth = prior.args
                self.assertEqual((budget, depth), (512, 'model.npy' if visual else None))
                self.assertEqual(prior.kwargs.get('text_only', False), not visual)
                parts = [p for msg in messages for p in msg['content']]
                self.assertEqual([p['type'] for p in parts], ['text','image','text'] if visual else ['text','text'])
                prompt = parts[-1]['text']
                self.assertNotIn(s['question'], prompt)
                self.assertNotIn('A. 1 m', prompt)
                candidate, = json.loads(prompt.split('Candidates:\n')[1])
                fields = {'class_name','size_axis'}
                if visual:
                    self.assertIs(parts[1]['image'], self.image)
                    open3d_calls.append(prior)
                    if mode == 'mcq':
                        fields.update(('id','bbox_xyxy','physical_axis','physical_axis_assumption','description','measurement','stability_reason'))
                        self.assertEqual(candidate['bbox_xyxy'], [38,18,50,32])
                self.assertEqual(set(candidate), fields)
                self.assertEqual((candidate['class_name'], candidate['size_axis']), ('lamp','height'))
                prior_fields = prior.kwargs['json_schema']['properties']['priors']['items']['required']
                self.assertEqual(set(prior_fields), set(record))
        self.assertNotEqual(open3d_calls[0], open3d_calls[1])

    def test_visual_priors_match_by_id_not_response_order(self):
        from tcot.metric.fusion import parse_priors
        anchors = [dict(id='lamp:0'), dict(id='lamp:1')]
        first = dict(id='lamp:0', size_m=3., reason='tall lamp')
        second = dict(id='lamp:1', size_m=None, reason='unknown')
        def parse(rows):
            return parse_priors(json.dumps(dict(priors=rows)), anchors, visual=True)
        self.assertEqual(parse([second, first]), [first, second])
        for invalid in ([first], [first, first], [first, dict(second, id='lamp:2')], [first, dict(size_m=1., reason='no id')]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse(invalid)

    def test_no_self_calibration(self):
        masks = np.load(self.root/'car.npz')['masks']
        np.savez(self.root/'overlap.npz',masks=masks,prompt='lamp')
        self.row['anchor_masks']['lamp'] = 'overlap.npz'
        _, tool = self.make()
        with patch('tcot.assets.filter_outliers',side_effect=lambda points:points), self.assertRaisesRegex(ValueError,'No eligible'):
            tool.metric(self.image,[dict(self.choice,selection_id='anchor_1')])

    def test_uav_rectangles_and_interval_prompt(self):
        from tcot.metric.fusion import final_messages
        self.row.update(dataset='uavscenes',question='How far is the car from the drone?',target_boxes=[[3,18,15,32]])
        _,tool = self.make()
        with patch('tcot.metric.measurement.filter_outliers',side_effect=lambda points:points):
            evidence = tool.metric(self.image,[dict(self.choice,selection_id='anchor_1')])
        self.assertEqual(evidence['intent'],'distance_to_camera')
        messages = final_messages(self.image,'question','mcq',evidence,'fixed_interval_left_closed_right_open')
        self.assertIn('left-closed and right-open',messages[-1]['content'][1]['text'])

    def test_report_requires_all_original_letters(self):
        with self.assertRaises(ValueError):
            parse_final_report('{}',dict(anchors=[]))


if __name__ == '__main__':
    unittest.main()
