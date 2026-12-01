"""Trace synthétique de trois paires et plaque : aucun lecteur ni GPU."""

import json
from pathlib import Path
import tempfile
import unittest

import lumieres_layer_trace_compare as trace


ACTIVE = 'trace calques : activée, calques true, plaque true, fusion false, garde NVOF false\n'
A = '[1,1,0,0,0,1]'
IDENTITY = '[0,1,0,0,0,1]'
HASH = '0123456789abcdef'


def pair(a, b, ticket, read='relue', mask=HASH, camera=A):
    if read != 'relue':
        return (f'trace calques : paire {a}→{b} carte {read} ticket {ticket} '
                'continues true scène - voisin - emprunt false primaire sans carte secondaire -\n')
    return (f'trace calques : paire {a}→{b} carte {read} ticket {ticket} '
            f'continues true scène ajustée true affinée true résidu 0.1 tuiles 20 coupe false fondu false affine {camera} '
            f'voisin - emprunt false primaire 4x3@16 64x48 part 0.9 masque {mask} affine {camera} secondaire -\n')


def plate(action, at, copied='-', pending='-', camera=IDENTITY, ready='false'):
    return (f'trace plaque : {action} source {at} clé copiée {copied} clé prévue {pending} '
            f'prête {ready} affine clé→b {camera}\n')


class LayerTraceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def put(self, name, text):
        p = self.root/name
        p.write_text(text)
        return p

    def test_tickets_local_and_exact_scene_mask(self):
        a, b = '2:10@1000', '2:11@2000'
        left = self.put('a.log', ACTIVE+pair(a, b, 7)+plate('Refresh', b, pending=b)+plate('Refresh-copiée', b, copied=b, ready='true'))
        right = self.put('b.log', ACTIVE+pair(a, b, 999)+plate('Refresh', b, pending=b)+plate('Refresh-copiée', b, copied=b, ready='true'))
        res = trace.compare_logs(left, right, 64, 48)
        self.assertEqual(res['common_pairs'], 1)
        self.assertIsNone(res['first_exact_difference'])
        self.assertEqual(res['pairs'][0]['base']['primary']['mask'], HASH)

    def test_first_late_pair_and_key_divergence_persists(self):
        a, b, c, d = ('2:10@1000', '2:11@2000', '2:12@3000', '2:13@4000')
        left = ACTIVE+pair(a,b,1)+plate('Refresh',b,pending=b)+plate('Refresh-copiée',b,copied=b,ready='true')
        right = left
        left += pair(b,c,2)+plate('Use',c,copied=b,camera=A,ready='true')+plate('Use-composée',c,copied=b,camera=A,ready='true')
        right += pair(b,c,2,'trop-tard')+f'trace plaque : Forget source {c} clé copiée {b} clé prévue - motif sans carte\n'+plate('None',c)
        left += pair(c,d,3)+plate('Use',d,copied=b,camera='[2,1,0,0,0,1]',ready='true')
        right += pair(c,d,3)+plate('Refresh',d,pending=d)+plate('Refresh-copiée',d,copied=d,ready='true')
        quality = {'comparisons':[{'pts_us':3500,'both_quiet':True,'source_left_pts_us':3000,'source_right_pts_us':4000,
                                   'halo_roi':{'p95':2.,'p99.9':3.},'outside':{'p95':1.8}}]}
        report = self.put('quality.json', json.dumps(quality))
        got = trace.compare_logs(self.put('a.log',left),self.put('b.log',right),64,48,report=report)
        self.assertEqual(got['first_material_difference'], [2,2000,2,3000])
        self.assertIn('carte-disponibilité', got['pairs'][1]['material'])
        self.assertIn('plaque-actions-clés', got['pairs'][2]['material'])
        self.assertEqual(got['first_quiet_image_gate_failure']['trace_pair'], [2,3000,2,4000])

    def test_affine_threshold_not_coefficient_difference(self):
        a,b = '2:10@1000','2:11@2000'
        left = self.put('a.log',ACTIVE+pair(a,b,1,camera=IDENTITY))
        right = self.put('b.log',ACTIVE+pair(a,b,1,camera='[0,1.0001,0,0,0,1]'))
        small = trace.compare_logs(left,right,64,48)
        self.assertIsNotNone(small['first_exact_difference'])
        self.assertIsNone(small['first_material_difference'])
        large = trace.compare_logs(left,right,1920,1080)
        self.assertIn('affine-carte', large['pairs'][0]['material'])

    def test_missing_activation_duplicate_and_mask_change(self):
        a,b = '2:10@1000','2:11@2000'
        with self.assertRaises(ValueError):
            trace.parse_log(self.put('no.log',pair(a,b,1)))
        with self.assertRaises(ValueError):
            trace.parse_log(self.put('duplicate.log',ACTIVE+pair(a,b,1)+pair(a,b,1)))
        res = trace.compare_logs(self.put('a.log',ACTIVE+pair(a,b,1)),
                                 self.put('b.log',ACTIVE+pair(a,b,1,mask='f'*16)),64,48)
        self.assertIn('primary-masque', res['pairs'][0]['material'])


if __name__ == '__main__':
    unittest.main()
