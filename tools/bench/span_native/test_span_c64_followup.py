import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

import span_c64_followup as s


class SpanFollowup(unittest.TestCase):
    def test_named_span_block_has_exact_piece_counts(self):
        dims=lambda name,shape:helper.make_tensor_value_info(name,TensorProto.FLOAT16,shape)
        init=[numpy_helper.from_array(np.zeros((64,3,1,1),np.float16),'prefix_weight')]
        nodes=[helper.make_node('Conv',['input','prefix_weight'],[s.X],name='prefix',strides=[2,2])]
        for i,(inp,out) in enumerate(((s.X,'c1'),('r1','c2'),(s.HEAD,'c3'),('c3','att'))):
            name=f'w{i}'; init.append(numpy_helper.from_array(np.zeros((64,64,1,1),np.float16),name))
            nodes.append(helper.make_node('Conv',[inp,name],[out],name=f'/block_4/conv{i}'))
            if i<2:
                nodes.append(helper.make_node('Relu',[out],['r1' if i==0 else s.HEAD],name=f'/block_4/relu{i}'))
        nodes.extend([helper.make_node('Add',[s.X,'c3'],['sum'],name='/block_4/add'),
                      helper.make_node('Tanh',['att'],['tanh'],name='/block_4/tanh'),
                      helper.make_node('Mul',['sum','tanh'],[s.GATE],name='/block_4/mul')])
        model=helper.make_model(helper.make_graph(nodes,'synthetic',[dims('input',s.SRC)],[dims(s.GATE,s.FEATURE)],init),
                                opset_imports=[helper.make_opsetid('',18)])
        got=s.block_models(model)
        self.assertEqual({name:len(got[name].graph.node) for name in ('whole','head','tail')},{'whole':9,'head':4,'tail':5})
        self.assertEqual([v.name for v in got['oracle'].graph.output],[s.HEAD,s.GATE])

    def test_exact_extraction_does_not_rewrite_weights_or_nodes(self):
        shape=(1,2,3,3)
        dims=lambda name:helper.make_tensor_value_info(name,TensorProto.FLOAT16,shape)
        w=numpy_helper.from_array(np.ones((2,2,1,1),dtype=np.float16),'weight')
        nodes=[helper.make_node('Identity',['source'],['x'],name='prefix'),
               helper.make_node('Conv',['x','weight'],['y'],name='conv'),
               helper.make_node('Relu',['y'],['output'],name='relu')]
        graph=helper.make_graph(nodes,'test',[dims('source')],[dims('output')],[w])
        model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',18)])
        got=s.extract_exact(model,['x'],['output'],{'x':shape,'output':shape})
        self.assertEqual([n.name for n in got.graph.node],['conv','relu'])
        self.assertEqual(got.graph.initializer[0].SerializeToString(),w.SerializeToString())
        self.assertEqual(model.graph.node[0].name,'prefix')
        self.assertEqual(got.graph.input[0].name,'x')

    def test_split_extraction_stops_at_both_real_inputs(self):
        shape=(1,2,3,3)
        f=lambda n:helper.make_tensor_value_info(n,TensorProto.FLOAT16,shape)
        nodes=[helper.make_node('Relu',['source'],['head'],name='head'),
               helper.make_node('Add',['head','source'],['out'],name='gate')]
        model=helper.make_model(helper.make_graph(nodes,'split',[f('source')],[f('out')]),opset_imports=[helper.make_opsetid('',18)])
        got=s.extract_exact(model,['source','head'],['out'],{k:shape for k in ('source','head','out')})
        self.assertEqual([n.name for n in got.graph.node],['gate'])
        self.assertEqual([n.name for n in got.graph.input],['source','head'])

    def test_hwc8_contract_checks_every_binding(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'layers.json'
            def row(name,mode):
                profile={'Format':'kHWC8'}
                if mode=='Input': profile.update({k:list(s.FEATURE) for k in ('MinShape','OptShape','MaxShape')})
                return {'Name':name,'IOMode':mode,'Dimensions':list(s.FEATURE),'DataType':'Half','Location':'Device',
                        'IsShapeInferenceIO':False,'ProfileInfo':[profile]}
            rows=[row(s.X,'Input'),row(s.HEAD,'Input'),row(s.GATE,'Output')]
            path.write_text(json.dumps({'I/O Tensors':rows}))
            self.assertEqual(len(s.bindings_contract(path,[s.X,s.HEAD],s.GATE,s.FEATURE,s.FEATURE,'hwc8')),3)
            rows[1]['ProfileInfo'][0]['Format']='kLINEAR'
            path.write_text(json.dumps({'I/O Tensors':rows}))
            with self.assertRaises(RuntimeError): s.bindings_contract(path,[s.X,s.HEAD],s.GATE,s.FEATURE,s.FEATURE,'hwc8')

    def test_feature_guard_per_channel_and_relative(self):
        groups=((0,1),(1,2))
        ref=np.ones((1,2,2,2),np.float32)
        baseline=s.feature_metrics(ref+.0001,ref,groups)
        suspect=ref.copy();suspect[:,1]+=.001
        candidate=s.feature_metrics(suspect,ref,groups)
        self.assertTrue(s.classify(baseline,None,groups))
        self.assertTrue(s.classify(candidate,None,groups))
        self.assertFalse(s.classify(candidate,baseline,groups))
        suspect[:,0]+=0.01
        self.assertFalse(s.classify(s.feature_metrics(suspect,ref,groups),None,groups))

    def test_rgb_crête_one_does_not_raise_peak(self):
        ref=np.full((1,3,2,2),2.,np.float32)
        got=s.rgb_metrics(ref+.003,ref)
        self.assertFalse(s.classify(got,None,s.RGB))

    def test_abba_gate_requires_both_cases(self):
        rows=[]
        for case in s.CASES:
            for variant,t in [('base',10.),('candidate',9.),('candidate',9.1),('base',10.1)]:
                rows.append({'case':case,'variant':variant,'p50_ms':t,'p95_ms':t+.1,'p99_ms':t+.2})
        self.assertTrue(all(r['robust'] and r['tails_ok'] for r in s.assess_abba(rows)))
        rows[5]['p50_ms']=10.1
        self.assertFalse(s.assess_abba(rows)[1]['robust'])
        with self.assertRaises(RuntimeError): s.assess_abba(rows[:-1])


if __name__=='__main__':
    unittest.main()
