"""Contrats CPU du protocole GMFSS, sans ouverture du GPU."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import nvidia_gmfss_compare as bench
from nvidia_gmfss_compare import assess, order
from nvidia_ablation_e2e import STATS_COLUMNS, SCREEN_COLUMNS


BASE = """GMFSS union : à chaque instant en 1920x1080
gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62.onnx
stabilisation temporelle light fusionnée : modèle en 1920x1080, réseau à demi-taille
SDR output
calques et plaque de décor : sans --scene-map, pas de carte de la scène, éteints
GMFSS union : 10 paires, 9 fusions, 0 passes de RIFE entre clés, 0 paires fortes laissées à RIFE en retard, 0 clés sous le seuil, 0 clés de plus sur les grands mouvements, 0 paires en avance dont 0 reprises et 0 sans clé, 0 clés composées, 0 paires par la caméra (0 images)
GMFSS union ×2 : 10 paires, 9 interpolées, 0 coupes de scène, 0 dessins tenus
"""
NATIVE = """GMFSS natif retenu pour la paire (576×960, contre TensorRT 51 dB)
GMFSS natif retenu pour la fusion (576×960, contre TensorRT 51 dB)
GMFlow natif écarté : 39.3 dB sur flot (seuil 45), flot TensorRT
"""


def reading(*stages):
    return {"engine": "cuda", "span_variant": "FP16 native", "work_height": 1080,
            "gpu": "NVIDIA GeForce RTX 4070 Ti", "driver": "620.70.06", "new_frames": 19, "dropped": 0, "missing": 0,
            "gpu_stage": [{"name": name, "count": count, "median_ms": 1.0, "p95_ms": 2.0} for name, count in stages]}


def prepared(*extra):
    return bench.parse_args(['prepare', '--kirari', 'kirari', '--models', 'models', '--video', 'clip',
                             '--baseline-cache', 'cache', '--out', 'out', *extra])


def manifest(**overrides):
    result = dict(schema=2, grade=False, system_hdr=False, scene_map=False, temporal=True, dense_span=False,
                  present='wayland', motion_factor=2, start=220., seconds=6., target_fps=48000/1001, window='1280x720')
    result.update(overrides)
    return result


def make_stats(base, start=220_000_000, confirmations=True, level='wayland'):
    with Path(f'{base}.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, STATS_COLUMNS, delimiter='\t')
        writer.writeheader()
        for index in range(289):
            row = dict.fromkeys(STATS_COLUMNS, '0')
            row.update(seq=str(index+1), host_us=str(10_000_000+index*20833), pts_us=str(start+index*20833),
                       fresh='1', present_id=str(index+1), feedback_id=str(index+1), visible_us=str(10_000_000+index*20833), level=level)
            writer.writerow(row)
    with Path(f'{base}.screen.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, SCREEN_COLUMNS, delimiter='\t')
        writer.writeheader()
        for index in range(289):
            writer.writerow(dict(seq=index+1, presented_us=10_000_000+index*20833 if confirmations else 0,
                                 refresh_ns=6060606, msc=index+1, flags='0x7'))


class GmfssCompareTests(unittest.TestCase):
    def test_abba_paths_and_reuse(self):
        self.assertEqual(order("paths", 1, False), ["native", "whole", "whole", "native"])
        self.assertEqual(order("reuse", 1, True), ["native", "no-reuse", "native", "no-reuse", "no-reuse", "native"])

    def test_native_needs_actual_reuse_and_verdicts(self):
        good = reading(("GMFSS paire native 1920×1152", 1),
                       ("GMFSS paire native, A reprise sans copie 1920×1152", 9),
                       ("GMFSS fusion native, splats directs 1920×1152", 9))
        result = assess("native", BASE + NATIVE, good, temporal=True)
        self.assertEqual(result["validation"], [])
        self.assertEqual(result["gmfss"]["pairs"], 10)
        self.assertEqual(result["feature_reuse"], 9)
        self.assertEqual(result["gmflow"], "TensorRT")
        self.assertTrue(assess("no-reuse", BASE + NATIVE, good, temporal=True)["validation"])
        self.assertTrue(assess("native", BASE, good, temporal=True)["validation"])

    def test_whole_cannot_hide_native_or_rife_fallback(self):
        full = reading(("moteur 6×1152×1920", 10), ("moteur 3×576×960", 9))
        self.assertEqual(assess("whole", BASE, full, temporal=True)["validation"], [])
        self.assertTrue(assess("whole", BASE + NATIVE, full, temporal=True)["validation"])
        self.assertTrue(assess("whole", BASE.replace("0 passes de RIFE", "3 passes de RIFE"), full, temporal=True)["validation"])

    def test_options_are_explicit_and_sdr_default(self):
        a = prepared()
        self.assertFalse(a.grade)
        self.assertFalse(a.system_hdr)
        self.assertFalse(a.scene_map)
        b = prepared('--grade', '--system-hdr', '--scene-map')
        self.assertTrue(b.grade and b.system_hdr and b.scene_map)
        with self.assertRaises(SystemExit):
            prepared('--present', 'open')
        with self.assertRaises(SystemExit):
            prepared('--start', 'nan')
        options = bench.plan_options(b)
        self.assertEqual(options['motion_factor'], 2)
        self.assertTrue(options['grade'] and options['system_hdr'] and options['scene_map'])
        bench.validate_plan_options(options)
        del options['scene_map']
        with self.assertRaises(ValueError):
            bench.validate_plan_options(options)

    def test_command_keeps_single_gmfss_factor_and_output_identity(self):
        m = manifest()
        a = bench.play_command(Path('kirari'), Path('clip'), Path('models'), Path('p'), Path('s'), m, 'native')
        self.assertIn('--rife=2', a)
        self.assertIn('--sdr', a)
        self.assertIn('--no-scene-map', a)
        m.update(system_hdr=True, grade=True, scene_map=True)
        native = bench.play_command(Path('kirari'), Path('clip'), Path('models'), Path('p'), Path('s'), m, 'native')
        whole = bench.play_command(Path('kirari'), Path('clip'), Path('models'), Path('p'), Path('s'), m, 'whole')
        self.assertNotIn('--sdr', native)
        self.assertIn('--scene-map', native)
        self.assertEqual(set(native)-set(whole), {'--gmfss-native'})
        self.assertEqual(set(whole)-set(native), {'--no-gmfss-native'})
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/'settings'
            bench.configure(target, True, True)
            import tomllib
            self.assertTrue(tomllib.loads((target/'play.toml').read_text())['grade']['enabled'])

    def test_actual_hdr_grade_and_scene_not_inferred_from_flags(self):
        full = reading(("moteur 6×1152×1920", 10), ("moteur 3×576×960", 9))
        hdr = BASE.replace('SDR output', 'HDR10 output (PQ BT.2020) · HDR · grade')
        self.assertFalse(assess('whole', hdr, full, True, grade=True, system_hdr=True)['validation'])
        self.assertTrue(assess('whole', BASE, full, True, grade=True, system_hdr=True)['validation'])
        self.assertTrue(assess('whole', hdr.replace(' · grade', ' · grade unavailable'), full, True, grade=True, system_hdr=True)['validation'])
        self.assertTrue(assess('whole', hdr.replace(' · grade', ' · grade off: HDR source'), full, True, grade=True, system_hdr=True)['validation'])
        self.assertTrue(assess('whole', hdr, full, True)['validation'])
        self.assertTrue(assess('whole', hdr, full, True, grade=True, system_hdr=True, scene_map=True)['validation'])
        scene = hdr.replace('calques et plaque de décor : sans --scene-map, pas de carte de la scène, éteints',
                            'carte de la scène : 21 paires lancées, 20 relues')
        self.assertFalse(assess('whole', scene, full, True, grade=True, system_hdr=True, scene_map=True)['validation'])
        french = hdr.replace('HDR10 output', 'sortie HDR10').replace(' · grade', ' · étalonnage')
        self.assertFalse(assess('whole', french, full, True, grade=True, system_hdr=True)['validation'])
        self.assertTrue(assess('whole', hdr+'SDR output\n', full, True, grade=True, system_hdr=True)['validation'])
        self.assertTrue(assess('whole', hdr.replace('GMFSS union ×2', 'GMFSS union ×3'), full, True, grade=True, system_hdr=True)['validation'])
        self.assertTrue(assess('whole', hdr, full, False, grade=True, system_hdr=True)['validation'])

    def test_feedback_must_be_real_wayland_and_same_media_pts(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'a', Path(d)/'b'
            m = manifest()
            make_stats(a)
            log = BASE + 'présentation : niveau wayland, 289 présentées, 289 revenues ; 165.000 Hz mesurés\n'
            info = bench.presentation_for_pass(a, {'new_frames':289, 'dropped':0, 'missing':0}, log, m)
            self.assertEqual(info['validation'], [])
            self.assertEqual(info['feedback'], 289)
            self.assertEqual(info['feedback_coverage'], 1.)
            make_stats(b, confirmations=False)
            bad = bench.presentation_for_pass(b, {'new_frames':289, 'dropped':0, 'missing':0}, log, m)
            self.assertTrue(bad['validation'])
            self.assertIsNone(bad['visible_fps'])
            make_stats(b, start=220_200_000)
            shifted = bench.presentation_for_pass(b, {'new_frames':289, 'dropped':0, 'missing':0}, log, m)
            self.assertTrue(shifted['validation'])
            self.assertTrue(bench.compare_passes({'presentation': info, 'recipe_signature':['same']},
                                                {'presentation': shifted, 'recipe_signature':['same']})['validation'])
            Path(f'{b}.screen.tsv').unlink()
            with self.assertRaises(FileNotFoundError):
                bench.presentation_for_pass(b, {'new_frames':289, 'dropped':0, 'missing':0}, log, m)

    def test_reuse_only_after_valid_paths_same_manifest_and_abba(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'resultats-paths.json'
            rows = [dict(variant=v, plan_sha256='one', validation=[], warmup=False) for v in order('paths', 1, False)]
            path.write_text(json.dumps(rows))
            self.assertTrue(bench.paths_ready(path, 'one'))
            self.assertFalse(bench.paths_ready(path, 'other'))
            rows[-1]['variant'] = 'whole'
            path.write_text(json.dumps(rows))
            self.assertFalse(bench.paths_ready(path, 'one'))


if __name__ == "__main__":
    unittest.main()
