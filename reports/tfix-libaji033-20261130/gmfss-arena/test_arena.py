"""Test CPU : conservation des données vivantes sous écriture du scratch."""
import unittest
from arena import Region, align, partial, plan


class ArenaTest(unittest.TestCase):
    def test_inclusive_and_fallback_poison(self):
        # La région 1 est encore lue lorsque la région 2 est écrite (step 1).
        regions = [Region(0, 1, 0, 256), Region(1, 2, 256, 256),
                   Region(2, 3, 0, 256)]
        requests = [(0, 0, 256), (1, 1, 256), (2, 2, 500), (3, 3, 256)]
        offsets, fallback = plan(512, regions, requests)
        self.assertEqual(offsets, [256, 512, 512, 256])
        self.assertEqual(fallback, 512)
        buf = bytearray(512 + fallback)
        for (first, last, size), offset in zip(requests, offsets):
            active = [r for r in regions if r.active(first, last)]
            for i, region in enumerate(active):
                buf[region.offset:region.offset + region.size] = bytes([i + 1]) * region.size
            saved = [(r, bytes(buf[r.offset:r.offset+r.size])) for r in active]
            buf[offset:offset + align(size)] = b'\xff' * align(size)
            for r, before in saved:
                self.assertEqual(buf[r.offset:r.offset+r.size], before)

    def test_fused_range_union(self):
        # Un appel multi-couches ne peut pas utiliser les trous des sous-étapes.
        regions = [Region(0, 0, 0, 256), Region(1, 1, 256, 256)]
        self.assertEqual(plan(512, regions, [(0, 1, 256)]), ([512], 256))

    def test_no_split(self):
        self.assertEqual(partial(1, 576, 960, 1, 64), 0)
        self.assertEqual(plan(512, [], [(0, 0, 0)]), ([None], 0))

    def test_partial_real_geometry_hypothetical_split(self):
        self.assertEqual(partial(2, 576, 960, 1, 64), 283115520)
        self.assertEqual(partial(2, 576, 960, 4, 64), 1132462080)

    def test_reject_invalid_lifetime_or_address(self):
        with self.assertRaises(AssertionError):
            plan(512, [Region(0, 1, 0, 256), Region(1, 2, 0, 256)], [])
        with self.assertRaises(AssertionError):
            plan(512, [], [(0, 1, 256), (1, 2, 256)])


if __name__ == '__main__':
    unittest.main()
