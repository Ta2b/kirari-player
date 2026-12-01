import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

import gmflow_m3 as m


def inspector():
    rows = []
    for name, shape in {'frames': m.SHAPE, **m.OUTPUTS}.items():
        profile = {'Format': 'Row major linear FP16 format (kLINEAR)'}
        if name == 'frames':
            profile.update({k:list(shape) for k in ('MinShape','OptShape','MaxShape')})
        rows.append({'Name':name,'IOMode':'Input' if name=='frames' else 'Output','DataType':'Half',
                     'Dimensions':list(shape),'Location':'Device','IsShapeInferenceIO':False,'ProfileInfo':[profile]})
    return {'I/O Tensors':rows,'Layers':[{'LayerType':'kgen','TacticName':'_gemm_mha_v2_hash','Inputs':[], 'Outputs':[]}]}


class GmflowM3(unittest.TestCase):
    def test_production_onnx_outputs_without_declared_shape(self):
        import onnx
        from onnx import helper, TensorProto
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'flow.onnx'
            inputs = [helper.make_tensor_value_info('frames', TensorProto.FLOAT16, [1, 6, 1152, 1920])]
            outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT16, None) for name in m.OUTPUTS]
            graph = helper.make_graph([], 'flow', inputs, outputs)
            onnx.save(helper.make_model(graph), path)
            m.graph_contract(path)
            # An explicit incompatible shape is not the same as absent metadata.
            outputs[-1] = helper.make_tensor_value_info('half1', TensorProto.FLOAT16, [1, 3, 12, 12])
            onnx.save(helper.make_model(helper.make_graph([], 'flow', inputs, outputs)), path)
            with self.assertRaises(RuntimeError):
                m.graph_contract(path)

    def test_exact_contract_names_and_shape(self):
        doc = inspector()
        self.assertEqual(len(m.contract(doc)),10)
        for change in ('omit','rename','layout','dtype','profile','duplicate'):
            bad = copy.deepcopy(doc)
            rows = bad['I/O Tensors']
            if change=='omit': rows.pop()
            elif change=='rename': rows[-1]['Name']='wrong'
            elif change=='layout': rows[-1]['ProfileInfo'][0]['Format']='kHWC8'
            elif change=='dtype': rows[-1]['DataType']='Float'
            elif change=='profile': rows[0]['ProfileInfo'][0]['MaxShape']=[1,6,100,100]
            else: rows[-1]=copy.deepcopy(rows[-2])
            with self.subTest(change=change),self.assertRaises(RuntimeError): m.contract(bad)

    def test_mha_not_by_layer_name(self):
        doc = inspector()
        doc['Layers'].append({'Name':'_gemm_mha_v2','LayerType':'Other','TacticName':'_gemm_mha_v2'})
        got = m.inspection(doc)
        self.assertEqual(got['mha_count'],1)
        doc['Layers'][0]['TacticName']='_gemm_mha_v2_other_hash'
        self.assertNotEqual(m.inspection(doc)['mha_signature'],got['mha_signature'])
        self.assertEqual(m.inspection(doc)['mha_structure'],got['mha_structure'])

    def test_slashed_output_and_all_names_unique(self):
        all_names = [m.raw_filename(k,'output',v) for k,v in m.OUTPUTS.items()]
        self.assertIn('_metricnet_Concat_30_output_0.output.1.14.576.960.fp16.raw',all_names)
        self.assertEqual(len(set(all_names)),9)

    def test_bad_channel_cannot_hide(self):
        ref = np.ones((1,14,2,3),np.float32)
        got = ref.copy(); got[:,0]+= .01
        row = m.metrics(got,ref,'/metricnet/Concat_30_output_0')
        self.assertGreater(row['psnr_db'],45)
        self.assertFalse(m.eligible(row,None,'/metricnet/Concat_30_output_0'))

    def test_nonfinite_and_rgb_guard(self):
        ref = np.ones((1,3,2,3),np.float32)
        got = ref.copy(); got[0,0,0,0]=np.nan
        self.assertFalse(m.eligible(m.metrics(got,ref,'half0'),None,'half0'))
        got=ref+.003
        self.assertFalse(m.eligible(m.metrics(got,ref,'half0'),None,'half0'))
        self.assertTrue(m.eligible(m.metrics(got,ref,'/Div_1_output_0'),None,'/Div_1_output_0'))

    def test_relative_guard_rejects_worse_while_absolute_passes(self):
        ref=np.ones((1,2,3,3),np.float32)
        base=m.metrics(ref+.0001,ref,'/Div_1_output_0')
        got=m.metrics(ref+.001,ref,'/Div_1_output_0')
        self.assertTrue(m.eligible(got,None,'/Div_1_output_0'))
        self.assertFalse(m.eligible(got,base,'/Div_1_output_0'))
        self.assertTrue(m.eligible(base,base,'/Div_1_output_0'))

    def test_routes_are_exact_sets(self):
        self.assertEqual(len(m.expected_routes('fast')),4)
        self.assertEqual(len(m.expected_routes('full')),8)
        self.assertTrue(m.expected_routes('fast') < m.expected_routes('full'))
        for key in m.expected_routes('full'):
            route=' '.join(f'-{name}={value}' for (name,_),value in zip(m.AXES,key))
            self.assertEqual(m.route_key(route),key)
        with self.assertRaises(RuntimeError): m.route_key('-mha_fusion:v2:flash_tiled=off')

    def test_abba_requires_gain_on_each_pair_and_unchanged_tails(self):
        rows=[]
        for case in m.CASE_NAMES[:2]:
            for variant,p50 in [('base',10.),('candidate',8.),('candidate',8.1),('base',10.2)]:
                rows.append({'case':case,'variant':variant,'p50_ms':p50,'p95_ms':p50+1,'p99_ms':p50+2})
        self.assertTrue(all(r['robust'] and r['tails_ok'] for r in m.compare_timing(rows)))
        rows[5]['p99_ms']=50
        self.assertFalse(m.compare_timing(rows)[1]['tails_ok'])
        with self.assertRaises(RuntimeError): m.compare_timing(rows[:-1])


if __name__=='__main__':
    unittest.main()
