"""The indexed callback guard must never mistake an overwritten dump for three proofs."""
import json
import tempfile
import unittest
from pathlib import Path

from indexed_callbacks import verify_callbacks, verify_case_receipt


class TestIndexedCallbacks(unittest.TestCase):
    def fixture(self, directory, *, changed=False, reused=False):
        rows = []
        for i in range(3):
            raw = f'{i:04d}__flow.raw'
            value = b'\x00\x3c\x00\x40' if i != 1 or not changed else b'\x00\x3c\x00\x42'
            (directory / raw).write_bytes(value)
            rows.append({'name': '/flow', 'shape': [2], 'type': 'HALF',
                         'files': {'assigned': 'flow.f16', 'raw': '0000__flow.raw' if reused else raw}})
        (directory / 'flow.f16').write_bytes(b'\x00\x3c\x00\x40')
        return rows

    def test_three_independent_identical_callbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            result = verify_callbacks(d, self.fixture(d), {'/flow': ('flow.f16', (2,))})
            self.assertEqual(len(result['/flow']['callbacks']), 3)
            self.assertEqual(result['/flow']['shared_sha256'],
                             '6b60ada811679b7b8aeee509afcdd89fde521eef8c3686639eb8c923d109c639')

    def test_rejects_different_callback_bytes_even_if_last_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, 'divergents'):
                verify_callbacks(d, self.fixture(d, changed=True), {'/flow': ('flow.f16', (2,))})

    def test_rejects_reused_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, 'index'):
                verify_callbacks(d, self.fixture(d, reused=True), {'/flow': ('flow.f16', (2,))})

    def test_rejects_incomplete_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, 'nombre'):
                verify_callbacks(d, self.fixture(d)[:2], {'/flow': ('flow.f16', (2,))})

    def test_rejects_wrong_tensor_filename_even_with_correct_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = self.fixture(d)
            (d/'0000__flow.raw').rename(d/'0000__unrelated.raw')
            rows[0]['files']['raw'] = '0000__unrelated.raw'
            with self.assertRaisesRegex(RuntimeError, 'index'):
                verify_callbacks(d, rows, {'/flow': ('flow.f16', (2,))})

    def test_requires_complete_global_and_matching_local_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            taps = {'/flow': ('flow.f16', (2,))}
            rows = self.fixture(d)
            result = verify_callbacks(d, rows, taps)
            (d/'tensor_summary.json').write_text(json.dumps({'tensors':rows}))
            (d/'callback-receipt.json').write_text(json.dumps(result))
            receipt = {'status':'completed','plan_sha256':'exact','cases':{'real':{'bindings_bit_identical':True,'callbacks':result}}}
            self.assertEqual(verify_case_receipt(d, 'real', taps, receipt, 'exact'), result)
            receipt['status'] = 'stopped'
            with self.assertRaisesRegex(RuntimeError,'global'):
                verify_case_receipt(d, 'real', taps, receipt, 'exact')
            receipt['status'] = 'completed'
            (d/'0001__flow.raw').write_bytes(b'\x00\x3c\x00\x42')
            with self.assertRaisesRegex(RuntimeError,'divergents'):
                verify_case_receipt(d, 'real', taps, receipt, 'exact')


if __name__ == '__main__':
    unittest.main()
