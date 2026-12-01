import unittest

import numpy as np
import onnx
from onnx import helper,numpy_helper,TensorProto

import gmflow_precision_islands as g


def model(nodes,inputs,outputs,weights=()):
    return helper.make_model(helper.make_graph(nodes,'test',inputs,outputs,list(weights)),opset_imports=[helper.make_opsetid('',18)])


def h(name,shape=(1,2)):
    return helper.make_tensor_value_info(name,TensorProto.FLOAT16,shape)


class GmflowPrecision(unittest.TestCase):
    def test_full_fp32_control_disables_tf32_without_changing_local_ablation(self):
        self.assertEqual(g.precision_flags('full-control'), ['--noTF32'])
        self.assertEqual(g.precision_flags('mha-core-half'), ['--noTF32'])
        self.assertEqual(g.precision_flags('global-acc'), [])

    def test_mha_core_selection_keeps_only_score_to_value_matmuls(self):
        prefix='/flownet/transformer/layers.0/self_attn'
        nodes=[helper.make_node('MatMul',['q','k'],['score'],name=prefix+'/MatMul'),
               helper.make_node('Div',['score','scale'],['scaled'],name=prefix+'/Div_6'),
               helper.make_node('Add',['scaled','mask'],['masked'],name=prefix+'/Add_12'),
               helper.make_node('Softmax',['masked'],['prob'],name=prefix+'/Softmax'),
               helper.make_node('MatMul',['prob','v'],['value'],name=prefix+'/MatMul_1'),
               helper.make_node('Add',['value','q'],['out'],name='outside')]
        original=model(nodes,[h(x) for x in ('q','k','scale','mask','v')],[h('out')])
        self.assertEqual(g.mha_core_half_nodes(original,expected=1),{n.name for n in nodes[:-1]})
        original.graph.node[2].input[0]='q'  # le masque ne suit plus le score
        with self.assertRaisesRegex(RuntimeError,'masque MHA déformé'):
            g.mha_core_half_nodes(original,expected=1)

    def test_promote_only_between_selected_nodes(self):
        w=numpy_helper.from_array(np.array([[1,2],[3,4]],dtype=np.float16),'w')
        nodes=[helper.make_node('MatMul',['input','w'],['a'],name='matmul'),
               helper.make_node('Sub',['a','input'],['b'],name='sub'),
               helper.make_node('Add',['b','input'],['out'],name='outside')]
        original=model(nodes,[h('input')],[h('out')],[w])
        rewritten,receipt=g.rewrite(original,{'matmul','sub'})
        actual={n.name:n for n in rewritten.graph.node if not n.name.startswith(g.PREFIX)}
        self.assertEqual(actual['outside'].SerializeToString(),nodes[-1].SerializeToString())
        self.assertEqual(actual['matmul'].output[0],actual['sub'].input[0])
        self.assertNotEqual(actual['matmul'].output[0],'a')
        self.assertEqual(receipt['downcasts'],['b'])
        self.assertEqual(set(receipt['upcasts']),{'input','w'})
        self.assertEqual(rewritten.graph.initializer[0].SerializeToString(),w.SerializeToString())
        self.assertEqual(g.boundaries(rewritten),g.boundaries(original))

    def test_boolean_threshold_and_integer_cast_not_changed(self):
        nodes=[helper.make_node('Greater',['input','input'],['mask'],name='compare'),
               helper.make_node('Cast',['mask'],['out'],name='to_half',to=TensorProto.FLOAT16),
               helper.make_node('Cast',['mask'],['integer'],name='to_int',to=TensorProto.INT64)]
        integer=helper.make_tensor_value_info('integer',TensorProto.INT64,(1,2))
        original=model(nodes,[h('input')],[h('out'),integer])
        rewritten,receipt=g.rewrite(original,{'compare','to_half'})
        self.assertEqual(g.types(rewritten)['mask'],TensorProto.BOOL)
        self.assertEqual(g.types(rewritten)['integer'],TensorProto.INT64)
        self.assertTrue(receipt['discrete_types_identical'])
        current={n.name:n for n in rewritten.graph.node}
        self.assertEqual(current['to_int'].SerializeToString(),nodes[-1].SerializeToString())

    def test_constant_widen_preserves_value_and_unselected_branch(self):
        t=numpy_helper.from_array(np.array([.1,.2],dtype=np.float16),'v')
        nodes=[helper.make_node('Constant',[],['c'],name='constant',value=t),
               helper.make_node('Add',['input','c'],['out'],name='selected'),
               helper.make_node('Sub',['input','c'],['other'],name='outside')]
        original=model(nodes,[h('input')],[h('out'),h('other')])
        rewritten,receipt=g.rewrite(original,{'constant','selected'})
        actual={n.name:n for n in rewritten.graph.node}
        value=actual['constant'].attribute[0].t
        self.assertEqual(value.data_type,TensorProto.FLOAT)
        np.testing.assert_array_equal(numpy_helper.to_array(value),numpy_helper.to_array(t).astype(np.float32))
        self.assertEqual(actual['outside'].SerializeToString(),nodes[-1].SerializeToString())
        self.assertIn('c',receipt['downcasts'])

    def test_ancestors_stop_at_real_frontier(self):
        nodes=[helper.make_node('Relu',['input'],['x'],name='a'),helper.make_node('Relu',['x'],['y'],name='b'),
               helper.make_node('Relu',['y'],['out'],name='c')]
        original=model(nodes,[h('input')],[h('out')])
        self.assertEqual(g.ancestors(original,['out'],['x']),{'b','c'})

    def test_binary_stats_are_not_continuous_error(self):
        oracle=np.zeros((1,14,2,3),np.float32);actual=oracle.astype(np.float16)
        actual[0,12,0,0]=1;actual[0,13,1,1]=.5
        rows=g.mask_stats(actual,oracle)
        self.assertEqual(rows[0],{'channel':12,'pixels':6,'flips':1,'actual_nonbinary':0,'oracle_nonbinary':0})
        self.assertEqual(rows[1]['actual_nonbinary'],1)


if __name__=='__main__':unittest.main()
