import unittest

from recipe import qualify_capture, render_dispatches, render_conv_config


RECIPE={'resources':{'a':{'external':True},'b':{'external':True},'tmp':{'external':False},'out':{'external':False}},
        'operations':[{'id':'first','op':'warp','reads':['a','b'],'writes':['tmp']},
                      {'id':'second','op':'warp','reads':['tmp','b'],'writes':['out']}]}
CAPTURE={'nodes':[{'id':7,'type':'kernel','symbol':'warp_kernel'}, {'id':3,'type':'kernel','symbol':'warp_kernel'}],
         'edges':[[3,7]]}


class TestNeutralRecipe(unittest.TestCase):
    def test_topological_match_not_enumeration_order(self):
        result=qualify_capture(RECIPE,CAPTURE,{'warp':'warp_kernel'})
        self.assertEqual(result['mapping'],{'first':3,'second':7})
        self.assertEqual(result['barriers'],[['first','second']])
        self.assertEqual(result['last_consumer']['tmp'],'second')

    def test_refuses_opaque_node_type(self):
        bad={'nodes':[CAPTURE['nodes'][0],{**CAPTURE['nodes'][1],'type':'childgraph'}],'edges':[[3,7]]}
        with self.assertRaisesRegex(RuntimeError,'opaque'):
            qualify_capture(RECIPE,bad,{'warp':'warp_kernel'})

    def test_refuses_missing_dependency(self):
        with self.assertRaisesRegex(RuntimeError,'ambigu|dépendance'):
            qualify_capture(RECIPE,{**CAPTURE,'edges':[]},{'warp':'warp_kernel'})

    def test_branches_preserve_both_final_readers(self):
        recipe = {
            'resources': {**RECIPE['resources'], 'out2': {'external': False}},
            'operations': [*RECIPE['operations'],
                           {'id': 'third', 'op': 'blend', 'reads': ['tmp'], 'writes': ['out2']}],
        }
        capture = {'nodes': [*CAPTURE['nodes'], {'id': 42, 'type': 'kernel', 'symbol': 'blend_kernel'}],
                   'edges': [[3, 42], [3, 7]]}
        result = qualify_capture(recipe, capture, {'warp': 'warp_kernel', 'blend': 'blend_kernel'})
        self.assertEqual(result['mapping'], {'first': 3, 'second': 7, 'third': 42})
        self.assertEqual(result['last_consumers']['tmp'], ['second', 'third'])
        self.assertNotIn('tmp', result['last_consumer'])

        capture['nodes'][-1]['symbol'] = 'warp_kernel'
        with self.assertRaisesRegex(RuntimeError, 'ambiguë'):
            qualify_capture(recipe, capture, {'warp': 'warp_kernel', 'blend': 'blend_kernel'})

    def test_refuses_unknown_operation(self):
        with self.assertRaisesRegex(RuntimeError,'non mappée'):
            qualify_capture(RECIPE,CAPTURE,{})

    def test_refuses_inplace_alias(self):
        bad={**RECIPE,'operations':[{'id':'first','op':'warp','reads':['a','b'],'writes':['a']},RECIPE['operations'][1]]}
        with self.assertRaisesRegex(RuntimeError,'alias|producteur'):
            qualify_capture(bad,CAPTURE,{'warp':'warp_kernel'})

    def test_generates_only_explicit_supported_warps(self):
        recipe={'resources':{'a':{},'b':{},'flow':{},'mask':{},'tmp':{}},
                'operations':[{'id':'first','op':'warp_blend_bilinear','reads':['a','b','flow','mask'],
                               'writes':['tmp'],'time':0.5}]}
        self.assertIn('{"a", "b", "flow", "mask", "tmp", 0.5F}',render_dispatches(recipe))
        recipe['operations'][0]['op']='opaque_tensorrt'
        with self.assertRaisesRegex(RuntimeError,'non mappée'):
            render_dispatches(recipe)

    def test_conv_recipe_abi_and_launch(self):
        import json
        from pathlib import Path
        recipe=json.loads(Path(__file__).with_name('conv-recipe.json').read_text())
        self.assertIn('kCudaGridY = 68',render_conv_config(recipe))
        self.assertIn('kVkGridY = 135',render_conv_config(recipe))
        recipe['operations'][0]['bindings'][2]='weights'
        with self.assertRaisesRegex(RuntimeError,'bindings'):
            render_conv_config(recipe)


if __name__=='__main__':unittest.main()
