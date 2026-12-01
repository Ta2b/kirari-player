"""Contrôles A0-only, sans accès matériel."""

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('a0', Path(__file__).with_name('run-rife-crd-stock-a0.py'))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


class StockTest(unittest.TestCase):
    def test_only_five_seconds_stock_cache_only_can_start(self):
        valid = [str(A.P.STAGE / 'kirari'), 'play', '--trt-cache-only', '--seconds=5']
        stock = {'KIRARI_AB_RIFE_D1_CRD': '0'}
        A.stock_command(valid, stock)
        for argv, env in ((['nsys', 'profile', *valid], stock), (valid, {'KIRARI_AB_RIFE_D1_CRD': '425'}),
                          (valid[:-2], stock), (valid[:-1] + ['--seconds=6'], stock)):
            with self.assertRaisesRegex(RuntimeError, 'interdite'):
                A.stock_command(argv, env)

    def test_space_reserves_the_floor_and_the_remaining_growth(self):
        def check(used, free):
            with patch.object(A.P, 'apparent_size', return_value=100 + used), \
                    patch.object(A.shutil, 'disk_usage', return_value=SimpleNamespace(free=free)):
                A.free_guard(Path('/tmp'), 100)

        check(0, A.FLOOR + A.MAX_NEW)
        check(A.MAX_NEW, A.FLOOR)
        with self.assertRaisesRegex(RuntimeError, 'réserve'):
            check(A.MAX_NEW, A.FLOOR - 1)
        with self.assertRaisesRegex(RuntimeError, 'budget'):
            check(A.MAX_NEW + 1, A.FLOOR + A.MAX_NEW)

    def test_pristine_rejects_a_preexisting_verdict(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            manifest = {'plans': {}}
            (out / 'seed-proof.json').write_text(json.dumps(manifest))
            (out / 'refusal.json').write_text(json.dumps(A.ORIGINAL_REFUSAL))
            (out / A.P.CACHE).mkdir(parents=True)
            self.assertEqual(len(A.pristine(out, manifest)), 2)
            verdict = out / A.P.CACHE / 'rife-natif-0123456789abcdef.verdict'
            verdict.write_text('ne pas retirer')
            with self.assertRaisesRegex(RuntimeError, 'verdict'):
                A.pristine(out, manifest)
            self.assertEqual(verdict.read_text(), 'ne pas retirer')


if __name__ == '__main__':
    unittest.main()
