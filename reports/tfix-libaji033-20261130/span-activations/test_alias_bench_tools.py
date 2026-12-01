import hashlib
from io import BytesIO
import struct
import unittest

import check_alias_bench as checks
from check_alias_bench import allocation, compare_gates, compare_output, matched
from make_alias_bench_patch import put
from prepare_fixture import synthetic


def log(c, h, w, rolling, alias, bad_offset=False):
    full = ((h * w * c * 2 + 255) // 256) * 256
    step = (((rolling or h) * w * c * 2 + 255) // 256) * 256
    x_slots = [0, 1, 1, 2, 3] if alias else list(range(5))
    offsets = [0, *(full + i * step for i in x_slots)]
    if bad_offset:
        offsets[-1] += 1
    requested = full + (max(x_slots) + 1) * step
    return (f"alias-layout c={c} fh={h} fw={w} blocks=5 rolling={rolling} fused=0 "
            f"step={step} bytes={requested} offsets={','.join(map(str, offsets))}\n"
            f"alias-allocation requested={requested} free_before=999999999 "
            f"free_after={999999999 - requested} total=1000000000\n")


class Verification(unittest.TestCase):
    def test_range_accounting(self):
        for c, expected in ((48, 49_766_400), (64, 66_355_200)):
            a = allocation(log(c, 540, 960, 0, False), "separate", c, 1080, 1920)
            b = allocation(log(c, 540, 960, 0, True), "alias", c, 1080, 1920)
            matched(a, b)
            self.assertEqual(a["allocation"]["requested"] - b["allocation"]["requested"], expected)
        c = allocation(log(64, 540, 960, 128, False), "compact", 64, 1080, 1920)
        self.assertEqual(c["layout"]["rolling"], 128)

    def test_invalid_range(self):
        with self.assertRaisesRegex(ValueError, "offsets"):
            allocation(log(48, 17, 31, 0, True, bad_offset=True), "alias", 48, 34, 62)
        with self.assertRaisesRegex(ValueError, "anneau"):
            allocation(log(48, 17, 31, 2, False), "separate", 48, 34, 62)

    def test_gates_exact_and_coverage(self):
        layout = {"c": 48, "fw": 3, "fh": 2, "blocks": 2, "fused": 0}
        header = struct.Struct("<5I")
        row = b"\x00\x3c" * (48 * 3)
        g0 = header.pack(0, 0, 2, 3, 48) + row * 2
        g1 = header.pack(1, 0, 2, 3, 48) + row * 2
        both = g0 + g1
        self.assertEqual(compare_gates(BytesIO(both), BytesIO(both), layout), hashlib.sha256(both).hexdigest())
        with self.assertRaisesRegex(ValueError, "couverture"):
            compare_gates(BytesIO(g0), BytesIO(g0), layout)
        with self.assertRaisesRegex(ValueError, "différence brute"):
            compare_gates(BytesIO(both), BytesIO(both[:-1] + b"\xbd"), layout)
        layout["fused"] = 1
        self.assertEqual(compare_gates(BytesIO(g0), BytesIO(g0), layout), hashlib.sha256(g0).hexdigest())

    def test_output_rejects_nonfinite_and_sign_zero(self):
        zero = b"\x00\x00" * 12
        self.assertEqual(compare_output(BytesIO(zero), BytesIO(zero), 1), hashlib.sha256(zero).hexdigest())
        with self.assertRaisesRegex(ValueError, "différence brute"):
            compare_output(BytesIO(zero), BytesIO(zero[:-1] + b"\x80"), 1)
        for high in (0x7c, 0x7d, 0xfc, 0xff):
            value = zero[:-1] + bytes([high])
            with self.assertRaisesRegex(ValueError, "NaN ou Inf"):
                compare_output(BytesIO(value), BytesIO(value), 1)

    def test_patch_anchors(self):
        self.assertEqual(put("abc", "b", "B"), "aBc")
        with self.assertRaisesRegex(ValueError, "ancrage"):
            put("abbc", "b", "B")

    def test_effective_route_refuses_silent_fallback(self):
        evidence = {"layout": {"vertical": 1, "unrolled": 0, "c2_direct": 0,
                               "direct_relu": 0, "fused": 0}}
        check = checks.require_route
        check(evidence, "vertical", 0)
        with self.assertRaises(ValueError):
            check(evidence, "vertical-unrolled", 0)
        with self.assertRaises(ValueError):
            check(evidence, "vertical", 1)
        with self.assertRaises(ValueError):
            check(evidence, "direct", None)

    def test_synthetic_layout_is_little_endian_nchw(self):
        values = struct.unpack("<12f", synthetic(2, 2))
        self.assertEqual(values, (0, 17/1024, 29/1024, 46/1024, 101/1024, 135/1024,
                                  130/1024, 164/1024, 202/1024, 253/1024, 231/1024, 282/1024))

if __name__ == "__main__":
    unittest.main()
