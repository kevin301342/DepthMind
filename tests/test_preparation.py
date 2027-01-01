import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from benchmarks.questions import rows
from external_tools.prepare import prepare
from external_tools.depth.extract import metric_arrays
from external_tools.segmentation.sam import CategorySegmenter
from external_tools.targets.boxes import GRID, caption, ordered_queries, rank_boxes, select_boxes
from evaluation.format_predictions import convert
from tcot.assets import read_predictions, Predictions


class PreparationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        Image.new('RGB',(12,8)).save(self.root/'frame.png')
        self.rows = [dict(id=i,image='frame.png',dataset='open3dvqa',question='How wide is the car?') for i in ('a','b')]

    def stage(self, name, records, fn=None, **kwargs):
        dest = self.root/name
        dest.mkdir()
        return prepare(records,self.root,dest,name,fn,**kwargs)

    def test_stages_produce_consumable_independent_assets(self):
        model = Mock(return_value=dict(depth=np.ones((4,6),np.float32)))
        records = self.stage('da3',self.rows,model)
        model.assert_called_once()
        geom = Mock(return_value=metric_arrays(np.ones((8,12)),np.eye(3),(12,8),'moge2'))
        records = self.stage('moge2',records,geom)
        geom.assert_called_once()
        records = self.stage('phrases',records,lambda stem:{'subject':'car'})
        masks = np.ones((2,8,12),bool)
        seg = Mock(); seg.targets.return_value={'subject':dict(prompt='car',query='car',masks=masks,scores=[.8,.9])}
        records = self.stage('masks',records,seg)
        anchor = Mock(return_value=dict(masks=masks,scores=[.9,.8]))
        records = self.stage('anchors',records,anchor,categories=['truck'])
        anchor.assert_called_once()
        records = self.stage('finalize',records)
        self.assertNotIn('target_phrases',records[0])
        self.assertNotEqual(records[0]['model_depth'],records[0]['tool_depth'])
        sample=read_predictions(self.root,records[0]); tool=Predictions(self.root,sample)
        self.assertEqual(tool.depth_arrays()[0].shape,(8,12))
        obj=tool.record(sample)['objects'][0]
        self.assertEqual(tool.load_mask(obj,(12,8))['masks'].shape,(2,8,12))

    def test_da3_dataset_specific_input_and_resolution(self):
        from external_tools.depth.extract import DepthPredictor
        predictor = DepthPredictor.__new__(DepthPredictor)
        predictor.backend, predictor.process_res, predictor.model = 'da3', 504, Mock()
        native = np.array([[1.25, 9.5, 3.75], [4.5, 2.25, 7.5]], dtype=np.float64)
        predictor.model.inference.return_value.depth = [native]
        Image.new('L', (12, 8), 73).save(self.root / 'frame.png')
        inputs = [self.rows[0], dict(self.rows[1], dataset='uavscenes'), dict(self.rows[1], id='c', dataset='uavscenes')]
        o3d, uav, repeated = self.stage('da3', inputs, predictor)
        self.assertEqual(uav['model_depth'], repeated['model_depth'])
        self.assertNotEqual(o3d['model_depth'], uav['model_depth'])
        first, second = predictor.model.inference.call_args_list
        self.assertEqual(first.args[0], [str(self.root / 'frame.png')])
        rgb = second.args[0][0]
        self.assertEqual((rgb.mode, rgb.size, rgb.getpixel((0,0))), ('RGB', (12,8), (73,73,73)))
        self.assertEqual(second.kwargs, dict(process_res=504, process_res_method='upper_bound_resize'))
        with np.load(self.root / o3d['model_depth']) as data:
            np.testing.assert_array_equal(data['depth'], native.astype(np.float32))
        expected = Image.fromarray(native.astype(np.float32)).resize((12,8), Image.Resampling.BILINEAR)
        with np.load(self.root / uav['model_depth']) as data:
            self.assertEqual(data['depth'].dtype, np.float32)
            np.testing.assert_array_equal(data['depth'], np.asarray(expected))
        predictor.model.inference.return_value.intrinsics = [np.eye(3)]
        drone = predictor(self.root / 'frame.png', dataset='dronepur')
        np.testing.assert_array_equal(drone['depth'], np.asarray(expected))
        np.testing.assert_array_equal(drone['intrinsics'], np.diag([4., 4., 1.]))

    def test_drope_only_needs_no_tool_cache_or_router(self):
        from inference.pipeline import infer
        np.save(self.root/'model.npy',np.ones((4,6)))
        s = read_predictions(self.root,dict(self.rows[0],model_depth='model.npy'),direct=True)
        runtime = Mock(); runtime.generate_baseline.return_value='Two meters.'
        with Image.open(self.root/'frame.png') as img:
            result = infer(runtime,img,s,None,'model.npy',entry='drope')
        self.assertEqual(result['answer'],'Two meters.')
        runtime.generate.assert_not_called()

    def test_backend_intrinsics_and_invalid_depth(self):
        z=np.ones((8,12)); z[0,0]=np.inf
        k=np.array([[.8,0,.5],[0,.6,.5],[0,0,1]])
        a=metric_arrays(z,k,(12,8),'moge2'); b=metric_arrays(z,a['intrinsics'],(12,8),'unidepth')
        np.testing.assert_allclose(a['intrinsics'],np.diag([12,8,1])@k)
        np.testing.assert_array_equal(a['intrinsics'],b['intrinsics'])
        self.assertEqual(a['valid_mask'][0,0],0); self.assertEqual(b['depth'][0,0],0)
        with self.assertRaises(ValueError): metric_arrays(z.T,k,(12,8),'moge2')

    def test_sam_role_query_fallback_not_anchor_truncation(self):
        seg=CategorySegmenter('unused'); seg.predictor=Mock()
        def handle(request):
            if request['type']=='start_session': return {'session_id':'x'}
            if request['type']=='close_session': return {}
            hit=request['text']=='car'
            return {'outputs':{'out_binary_masks':np.ones((5,8,12)) if hit else []}}
        seg.predictor.handle_request.side_effect=handle
        target=seg.targets('frame.png',{'subject':'the car'},(12,8))['subject']
        self.assertEqual((target['prompt'],target['query'],len(target['masks'])),('the car','car',3))
        self.assertEqual(len(seg('frame.png','car',(12,8))['masks']),5)

    def test_uav_queries_boxes_and_no_gt_input(self):
        q='Roughly how far away is the roof from the camera?'
        data=[dict(id='u',scene='town',image_path='frame.png',question_short=q,question=q+'\n(A) <50 m',
                   meta={'bbox_px':[0,0,5,5]},answer_letter='A')]
        r=list(rows(data,'uavscenes','mcq'))[0]; self.assertNotIn('meta',r); self.assertNotIn('answer_letter',r)
        self.assertNotIn('bottom',ordered_queries(q)[0]); self.assertEqual(len(ordered_queries(q)),1)
        ranked=rank_boxes('roof in the top-left region',[[0,0,3,3],[9,6,12,8]],[.8,.81],(12,8))
        self.assertEqual(ranked[0][1],[0,0,3,3])
        self.assertEqual(select_boxes(['the roof'],[[0,0,3,3],[9,6,12,8]],[.8,.81],(12,8)),[[9,6,12,8]])
        self.assertEqual(select_boxes(['the roof'],[[-.1,0,3,3],[9,6,12,8]],[.9,.81],(12,8)),[])
        with self.assertRaises(ValueError): self.stage('boxes',[dict(r,image='frame.png',meta=data[0]['meta'])],Mock())
        pred=dict(id='u',image=r['image'],answer='A')
        self.assertEqual(convert(data,[pred],'uavscenes','mcq')[0]['response'],'A')

    def test_grounding_rejects_short_question_with_extra_location(self):
        q = 'Roughly how far away is the roof from the camera?'
        extra = q.replace('roof', 'roof in the bottom-left region of the image')
        row = dict(id='u', scene='town', image_path='frame.png', question=q+'\n(A) <50 m',
                   question_short=extra, meta={'grid_pos': 'bottom-left'})
        with self.assertRaises(ValueError):
            list(rows([row], 'uavscenes', 'mcq'))
        sample = next(rows([dict(row,question_short=q)], 'uavscenes', 'mcq'))
        predictor = Mock(return_value=[])
        with self.assertRaises(ValueError):
            self.stage('boxes', [dict(sample,image='frame.png',question=extra)], predictor)
        predictor.assert_not_called()

    def test_uav_all_regions_and_exclusive_pair(self):
        pool = [[x-1,y-1,x+1,y+1] for y in (15,45,75) for x in (15,45,75)]
        for index, region in enumerate(GRID):
            query = f'the roof in the {region} region of the image'
            self.assertEqual(select_boxes([query],pool,[.8]*9,(90,90)), [pool[index]])
        q = 'How far apart are the sedan in the top region of the image and the truck?'
        pair = ordered_queries(q)
        self.assertEqual(caption(pair), 'the sedan in the top region of the image. the truck.')
        self.assertEqual(select_boxes(pair,pool,[.8]*9,(90,90)), [pool[1],pool[4]])
        self.assertEqual(select_boxes(pair,pool[:1],[.8],(90,90)), [])
        self.assertEqual(select_boxes(['the roof','the truck'],pool[:2],[.8,.8],(90,90)), [pool[1],pool[0]])

    def test_open3d_input_and_eval_are_separate(self):
        data={'D':{'S':[dict(id='1',query_question='Width?',image_info={'image_path':'x.png','depth_path':'gt.npy'},
                    mcq_question='Width?\nA. 1 m',mcq_answer='A',qa_info={},conversation=[{'from':'gpt','value':'1 m'}])]}}
        r=list(rows(data,'open3dvqa','mcq'))[0]; self.assertEqual(r['image'],'D/S/rgb/x.png')
        self.assertNotIn('gt.npy',json.dumps(r)); self.assertNotIn('mcq_answer',r)
        pred=dict(id='1',image=r['image'],answer='A'); out=convert(data,[pred],'open3dvqa','mcq')['D']['S'][0]
        self.assertEqual((out['mcq_answer'],out['response']),('A','A'))
        with self.assertRaises(ValueError): convert(data,[dict(pred,image='other.png')],'open3dvqa','mcq')
