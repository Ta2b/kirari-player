"""Contrats de décodage testables sans CUDA."""

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from decode_capture import decode, save_npz
from prepare_runner import instrument


def packet(counts=(0, 12, 13, 128), *, bad_status=0, repeat_key=False, bad_output=False):
    # Grille 16x16, ROI 2x2 commençant à (4,7), 2 canaux et couverture.
    data = bytearray(struct.pack('<8s8I', b'KGSPLT1\0', 16, 16, 2, 4, 7, 2, 2, 1))
    for row, count in enumerate(counts):
        status = bad_status if row == 0 else 0
        data.extend(struct.pack('<II', count, status))
        if count > 128 or status != 0:
            continue
        output = (2, 4, 1) if count else (0, 0, 0)
        if bad_output and row == 1:
            output = (2, 5, 1)
        data.extend(np.asarray(output, dtype='<f2').tobytes())
        for rank in range(count):
            key = 128 * row + count - rank - 1
            if repeat_key and row == 1 and rank == 1:
                key += 1
            # Garder les FP16 bruts ; un poids nul est lui aussi une contribution.
            data.extend(struct.pack('<If', key, 0 if rank else 2.0))
            data.extend(np.asarray((2, 4), dtype='<f2').tobytes())
    return bytes(data)


class CaptureTest(unittest.TestCase):
    def test_slots_then_actual_overflow_with_exact_witness(self):
        cap = decode(packet())
        self.assertEqual(cap.pixels, 4)
        self.assertEqual(cap.arrays['dst'].dtype, np.dtype(np.int64))
        self.assertEqual(cap.arrays['key'].dtype, np.dtype(np.uint64))
        self.assertEqual(cap.arrays['weights'].dtype, np.dtype(np.float32))
        self.assertEqual(cap.arrays['values'].dtype, np.dtype(np.float16))
        np.testing.assert_array_equal(cap.global_dst, [116, 117, 132, 133])
        np.testing.assert_array_equal(cap.arrays['dst'], np.repeat([1, 2, 3], [12, 13, 128]))
        np.testing.assert_array_equal(cap.arrays['key'][12:25], np.arange(268, 255, -1))
        self.assertEqual(np.count_nonzero(cap.arrays['weights'] == 0), 150)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'capture.npz'
            result = save_npz(cap, path)
            self.assertEqual(result['gpu_stock_words_mismatch'], 0)
            self.assertEqual(result['destinations'], {'empty': 1, 'slots': 1, 'overflow': 2, 'dense': 0})
            with np.load(path, allow_pickle=False) as archive:
                for name in cap.arrays:
                    np.testing.assert_array_equal(archive[name], cap.arrays[name])

    def test_dense_is_an_explicit_refusal(self):
        with self.assertRaisesRegex(ValueError, r'dense.*117.*129'):
            decode(packet((0, 129, 0, 0)))

    def test_empty_capture_and_work_limit(self):
        empty = decode(packet((0, 0, 0, 0)))
        self.assertEqual(empty.arrays['values'].shape, (0, 2))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(save_npz(empty, Path(tmp) / 'empty.npz')['destinations']['empty'], 4)
        data = bytearray(packet())
        struct.pack_into('<I', data, 28, 9)  # 9 × 2 au lieu de 2 × 2
        with self.assertRaisesRegex(ValueError, 'ROI'):
            decode(data)

    def test_corrupt_packet_refused(self):
        for data, message in [(packet()[:-1], 'tronqu'), (packet() + b'\0', 'surplus'),
                              (packet(bad_status=1), 'statut'), (packet(repeat_key=True), 'unique'),
                              (b'badmagic' + packet()[8:], 'signature')]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                decode(data)

    def test_mismatched_stock_output_does_not_publish_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'capture.npz'
            with self.assertRaisesRegex(ValueError, r'GPU.*1 mot'):
                save_npz(decode(packet(bad_output=True)), path)
            self.assertFalse(path.exists())

    def test_prepared_runner_stays_cache_only_and_reads_real_pair_tensors(self):
        root = Path(__file__).resolve().parents[3]
        original = (root / 'tools/bench/gmfss_same_route.cpp').read_text()
        shadow = instrument(original)
        self.assertIn('kTrialTrtCacheOnly', shadow)
        self.assertIn('submit(*backend, ops, *engine, images[0], images[1]', shadow)
        self.assertIn('bc[order[kFirstFeature + 1]]', shadow)
        self.assertIn('bc[order[kFirstMotion + 1]]', shadow)
        self.assertIn('capture_job(', shadow)
        self.assertNotIn('constexpr std::array variants', shadow)
        with self.assertRaisesRegex(ValueError, 'ancre'):
            instrument(original.replace('  Host witness;', '  Host témoin;'))


if __name__ == '__main__':
    unittest.main()
