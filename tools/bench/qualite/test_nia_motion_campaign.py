import argparse
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nia_motion_campaign as n


class Campaign(unittest.TestCase):
    def test_only_parallax_differs(self):
        a = argparse.Namespace(binary=Path('/fake/kirari'), video=Path('/fake/nia.mkv'),
                               models=Path('/fake/models'), window='640x360',
                               start='1266.557', end='1270.019', preroll='2.057',
                               grade_order='screen', trace=False)
        root = Path('/tmp/campaign')
        off = n.command(a, root/'A', False)
        on = n.command(a, root/'B', True)
        self.assertEqual(n.common_command(off, root/'A'), n.common_command(on, root/'B'))
        self.assertNotIn('--scene-parallax', off)
        self.assertIn('--scene-parallax', on)
        for argv in (off, on):
            self.assertIn('--rife=2', argv)
            self.assertIn('--snapshot-video-only', argv)
            self.assertIn('--snapshot-frames=240', argv)
            self.assertNotIn('--snapshot-interpolated', argv)
            self.assertIn('--grade-at-screen', argv)
            self.assertIn('--trt-cache-only', argv)

    def test_restore_even_switch_or_capture_refusal(self):
        for fail_switch in (True, False):
            calls = []
            def mode(hz, _):
                calls.append(hz)
                if fail_switch and hz == 60:
                    raise RuntimeError('switch refusé')
            def body():
                calls.append('capture')
                raise RuntimeError('capture refusée')
            with self.assertRaises(RuntimeError):
                n.with_display(mode, Path('/tmp'), body)
            self.assertEqual(calls, [60, 165] if fail_switch else [60, 'capture', 165])

    def test_budget_and_wrong_dpi_fail_before_next_arm(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frames = root/'frames'; frames.mkdir()
            frame = frames/'frame-001.ppm'
            frame.write_bytes(b'P6\n4 2\n255\n'+b'\0'*24)
            with self.assertRaisesRegex(RuntimeError, 'dimensions'):
                n.check_storage(root, 1000, (2, 2), set(), min_free=0)
            self.assertTrue(frame.exists())
            with self.assertRaisesRegex(RuntimeError, 'budget'):
                n.check_storage(root, 10, (4, 2), set(), min_free=0)
            self.assertTrue(frame.exists())

    def test_cut_at_end_is_not_accepted(self):
        self.assertEqual(n.scene_points('pts_time:1.556\npts_time:6.060\n', 1264000000),
                         [1265556000, 1270060000])
        self.assertEqual(n.cuts_inside([1265556000, 1270060000], 1266557000, 1270019000), [])
        self.assertEqual(n.cuts_inside([1265556000, 1270060000], 1266557000, 1270557000),
                         [1270060000])

    def test_cache_lru_touch_only_if_sidecar_content_and_engine_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root/'profil/.cache/kirari/engines'; cache.mkdir(parents=True)
            engine = cache/'fake.engine'; engine.write_bytes(b'engine')
            sidecar = cache/'fake.engine.sha256'; sidecar.write_bytes(b'abc')
            initial = n.plans(root)
            stamp = sidecar.stat()
            os.utime(sidecar,ns=(stamp.st_atime_ns,stamp.st_mtime_ns+1000000))
            diff = n.plan_changes(initial,n.plans(root))
            self.assertEqual(diff['changed'],{})
            self.assertEqual(set(diff['lru_touches']),{'engines/fake.engine.sha256'})
            sidecar.write_bytes(b'xyz')  # même taille, même inode ; mutation interdite
            os.utime(sidecar,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
            self.assertIn('engines/fake.engine.sha256',n.plan_changes(initial,n.plans(root))['changed'])
            sidecar.write_bytes(b'abc')
            stamp = engine.stat()
            os.utime(engine,ns=(stamp.st_atime_ns,stamp.st_mtime_ns+1000000))
            self.assertIn('engines/fake.engine',n.plan_changes(initial,n.plans(root))['changed'])

    def test_recipe_requires_cache_route_and_effective_parallax(self):
        with tempfile.TemporaryDirectory() as temp:
            arm = Path(temp)
            (arm/'reglages').mkdir(); (arm/'frames').mkdir()
            log = arm/'reglages/kirari.log'
            body = '\n'.join([n.CACHE_MARKER, n.compare.VIDEO_ONLY, 'sortie SDR',
                              'SPAN FP16 natif chargé : 1920×1080, sommes f16',
                              'RIFE fusionné chargé : 1920×1088', 'RIFE mouvement : estimé',
                              'RIFE natif repris du verdict gardé (1920×1088, bloc f16 ; essai 1s)',
                              'RIFE ×2 : 12 paires, 10 interpolées',
                              'carte de la scène : 12 paires lancées',
                              'calques : 10 paires avec calques (10 %), 10 images composées',
                              *(f'[prepare] bloc{i} : moteur en cache {i}.engine' for i in range(6))])
            (arm/'bench.toml').write_text("engine='cuda'\nspan_variant='FP16 native'\nwork_height=1080\n"
                                         "rife_model='rife_v4.25.onnx'\ngpu='RTX 4070 Ti'\ndriver='test'\n"
                                         "[[gpu_stage]]\nname='SPAN'\ncount=1\n")
            log.write_text(body)
            with patch('nvidia_ablation_e2e.presentation_evidence',return_value={'screen_hz':60}):
                self.assertEqual(n.validate_arm(arm,False,'prewarp')['secondary_pairs'],0)
                with self.assertRaisesRegex(RuntimeError,'parallax'):
                    n.validate_arm(arm,True,'prewarp')
                log.write_text(body+'\ncalques : 8 paires avec un second plan rigide')
                self.assertEqual(n.validate_arm(arm,True,'prewarp')['secondary_pairs'],8)
                log.write_text(body+'\nrepli Vulkan')
                with self.assertRaisesRegex(RuntimeError,'repli'):
                    n.validate_arm(arm,False,'prewarp')


if __name__ == '__main__':
    unittest.main()
