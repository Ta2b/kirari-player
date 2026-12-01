"""Tests CPU sans CUDA : garde d'identité de source, delta minimal et permutation."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import header
from oracle_crop import CROP, SOURCE, overlay
from summarize import summarize

STABLE = Path('/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer')


class TestRemap(unittest.TestCase):
    def test_overlay(self):
        raw = (STABLE / 'src/gpu/cuda/backend/rife_native_kernels.cuh').read_bytes()
        transformed = header.generate(raw)
        # Restauration exacte de la source et donc absence de modification de l'arithmétique source.
        original = transformed.replace(', bool ReverseSpatial = false>', '>', 1).replace(header.REMAP, header.COORD, 1)
        self.assertEqual(original.encode(), raw)
        with self.assertRaises(ValueError):
            header.generate(raw + b'\n')

    def test_permutation_and_valid_pixels(self):
        for h, w in [(1, 1), (3, 31), (4, 32), (5, 33), (13, 19), (13, 35), (576, 960)]:
            gx, gy = (w + 31)//32, (h + 3)//4
            forward = [(x, y) for y in range(gy) for x in range(gx)]
            reverse = [(gx-1-x, gy-1-y) for x, y in forward]
            self.assertEqual(reverse, forward[::-1])
            self.assertEqual(len(set(reverse)), gx*gy)
            # Vérifie les pixels logiques, y compris tuiles de bord et absence de chevauchement.
            seen = bytearray(h*w)
            for bx, by in reverse:
                for y in range(4*by,min(4*by+4,h)):
                    for x in range(32*bx,min(32*bx+32,w)):
                        seen[y*w+x] += 1
            self.assertEqual(seen, bytes([1])*(h*w))

    def test_oracle_overlay(self):
        raw = SOURCE.read_bytes()
        self.assertEqual(overlay(raw).replace(b'x[:, :, 3:16, 5:40]', CROP, 1), raw)
        with self.assertRaises(ValueError):
            overlay(raw + b'\n')

    def test_abba_gate(self):
        order = 'ABBABAAB'
        def samples(b=.90, p99=.90):
            return [f'sample,block,{arm},{w},{i},{1 if arm == "A" else p99 if i == 23 else b}'
                    for w, arm in enumerate(order) for i in range(24)]
        with redirect_stdout(StringIO()):
            self.assertTrue(summarize(samples()))
            self.assertFalse(summarize(samples(b=.96)))
            self.assertFalse(summarize(samples(p99=1.01)))
            with self.assertRaises(ValueError):
                summarize(samples()[:-1])
            with self.assertRaises(ValueError):
                summarize(samples()+samples()[:1])


if __name__ == '__main__':
    unittest.main()
