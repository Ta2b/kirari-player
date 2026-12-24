#!/usr/bin/env python3
"""Tests of the quality bench, without a shipped model or video: python3 -I tools/bench/quality/test_bench.py"""
import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp32  # noqa: E402
import measures  # noqa: E402
import models  # noqa: E402
import report  # noqa: E402
import sources  # noqa: E402
import chroma444  # noqa: E402
import work  # noqa: E402
import rife_instants  # noqa: E402
import rife_size  # noqa: E402
import flicker  # noqa: E402
import tiles_check  # noqa: E402
import tiles_pan  # noqa: E402

F16 = TensorProto.FLOAT16


def save(nodes, inputs, outputs, initializers, folder, name):
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info(n, F16, s) for n, s in inputs],
                              [helper.make_tensor_value_info(n, F16, s) for n, s in outputs], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = os.path.join(folder, name)
    onnx.save(model, path)
    return path


def fake_rife(folder, planes=11):
    """An FP16 "RIFE" that returns (a + b) × gain: enough to follow the input, the window and the precision."""
    def const(name, values):
        return numpy_helper.from_array(np.array(values, np.int64), name)

    gain = numpy_helper.from_array(np.array([1 / 3], np.float16).reshape(1, 1, 1, 1), "gain")
    nodes = [helper.make_node("Slice", ["input", "a0", "a1", "axis"], ["a"]),
             helper.make_node("Slice", ["input", "b0", "b1", "axis"], ["b"]),
             helper.make_node("Add", ["a", "b"], ["sum"]),
             helper.make_node("Mul", ["sum", "gain"], ["output"])]
    inits = [const("a0", [0]), const("a1", [3]), const("b0", [3]), const("b1", [6]), const("axis", [1]), gain]
    return save(nodes, [("input", [1, planes, "h", "w"])], [("output", [1, 3, "h", "w"])], inits, folder, "rife.onnx")


def fake_warp(folder):
    """An FP16 "RIFE" with the warp grid's two casts to FP32: it returns (width step × (w - 1) / 2 - 1) × 512 + 0.5,
    hence 0.5 for the exact step of 128 columns, and the step's rounding otherwise."""
    def scalar(name, value, dtype):
        return numpy_helper.from_array(np.array([value], dtype).reshape(1, 1, 1, 1), name)

    f32, one = TensorProto.FLOAT, numpy_helper.from_array(np.array([0], np.int64), "x")
    nodes = [helper.make_node("Split", ["input", "parts"], ["images", "instant", "base", "step"], axis=1),
             helper.make_node("Cast", ["base"], ["base32"], to=f32),
             helper.make_node("Cast", ["step"], ["step32"], to=f32),
             helper.make_node("Gather", ["step32", "x"], ["wide"], axis=1),
             helper.make_node("Gather", ["base32", "x"], ["left"], axis=1),
             helper.make_node("Mul", ["left", "zero"], ["nothing"]),
             helper.make_node("Mul", ["wide", "half"], ["whole"]),
             helper.make_node("Sub", ["whole", "unit"], ["gap"]),
             helper.make_node("Mul", ["gap", "zoom"], ["zoomed"]),
             helper.make_node("Add", ["zoomed", "middle"], ["shown"]),
             helper.make_node("Add", ["shown", "nothing"], ["gray"]),
             helper.make_node("Concat", ["gray", "gray", "gray"], ["rgb"], axis=1),
             helper.make_node("Cast", ["rgb"], ["output"], to=F16)]
    inits = [numpy_helper.from_array(np.array([6, 1, 2, 2], np.int64), "parts"), one,
             scalar("zero", 0.0, np.float32), scalar("half", 63.5, np.float32), scalar("unit", 1.0, np.float32),
             scalar("zoom", 512.0, np.float32), scalar("middle", 0.5, np.float32)]
    return save(nodes, [("input", [1, 11, "h", "w"])], [("output", [1, 3, "h", "w"])], inits, folder, "warp.onnx")


def fake_drba(folder):
    """An FP16 "DistilDRBA": the sum of the centre frames of the two pairs (planes 3 to 5 and 0 to 2)."""
    def const(name, values):
        return numpy_helper.from_array(np.array(values, np.int64), name)

    nodes = [helper.make_node("Slice", ["pair01", "b0", "b1", "axis"], ["x"]),
             helper.make_node("Slice", ["pair12", "a0", "a1", "axis"], ["y"]),
             helper.make_node("Add", ["x", "y"], ["s"]),
             helper.make_node("Mul", ["s", "half"], ["out"])]
    inits = [const("a0", [0]), const("a1", [3]), const("b0", [3]), const("b1", [6]), const("axis", [1]),
             numpy_helper.from_array(np.array([0.5], np.float16).reshape(1, 1, 1, 1), "half")]
    return save(nodes, [("pair01", [1, 7, "h", "w"]), ("pair12", [1, 7, "h", "w"])], [("out", [1, 3, "h", "w"])],
                inits, folder, "drba.onnx")


def picture(seed, h=1080, w=1920):
    return np.random.default_rng(seed).random((3, h, w), dtype=np.float32)


class Measures(unittest.TestCase):
    def test_identical_images(self):
        a = picture(1, 64, 64)
        m = measures.compare(a, a)
        self.assertEqual(m["psnr"], 200.0)
        self.assertAlmostEqual(m["ssim"], 1.0)
        self.assertEqual(m["gap_worst"], 0.0)
        self.assertEqual(m["itp_p999"], 0.0)

    def test_one_code_apart(self):
        a = np.full((3, 64, 64), 0.5, np.float32)
        m = measures.compare(a, a + 1 / 255)
        self.assertAlmostEqual(m["psnr"], 20 * np.log10(255), places=3)
        self.assertAlmostEqual(m["gap_worst"], 1.0, places=4)
        self.assertAlmostEqual(m["gap_mean"], 1.0, places=4)
        self.assertGreater(m["itp_mean"], 0.3)  # a mean grey code: below the visible threshold, but not zero
        self.assertLess(m["itp_mean"], 3.0)

    def test_sdr_white_in_ictcp(self):
        i, ct, cp = measures.ictcp(np.ones((3, 2, 2), np.float32))[:, 0, 0]
        self.assertAlmostEqual(i, 0.5807, places=3)  # PQ of 203 cd/m²
        self.assertAlmostEqual(ct, 0.0, places=3)
        self.assertAlmostEqual(cp, 0.0, places=3)


class Sources(unittest.TestCase):
    def test_background_slides_by_a_whole_number_of_pixels(self):
        win = sources.scene(picture(2), picture(3), (640, 384), (6, 2), (0, 0))
        self.assertEqual(len(win), sources.STEPS)
        # Outside the character (top left corner), frame k+1 is frame k shifted by (6, 2).
        np.testing.assert_array_equal(win[1][:, 0:40, 0:40], win[0][:, 2:42, 6:46])
        np.testing.assert_array_equal(win[2][:, 0:40, 0:40], win[1][:, 2:42, 6:46])

    def test_character_holds_the_pose_or_slides(self):
        back, fig = picture(4), picture(5)
        held = sources.scene(back, fig, (640, 384), (8, 0), (0, 0))
        np.testing.assert_array_equal(held[0][:, 180:200, 310:330], held[4][:, 180:200, 310:330])
        moved = sources.scene(back, fig, (640, 384), (0, 0), (-4, 0))
        np.testing.assert_array_equal(moved[1][:, 180:200, 300:320], moved[0][:, 180:200, 304:324])

    def test_motion_outside_the_frame_refused(self):
        with self.assertRaises(SystemExit):
            sources.scene(picture(6), picture(7), (1920, 1080), (2, 0), (0, 0))

    def test_reduction_and_bicubic(self):
        flat = np.full((3, 16, 16), 0.25, np.float32)
        np.testing.assert_allclose(sources.halve(flat), 0.25)
        np.testing.assert_allclose(sources.bicubic2(flat), 0.25, atol=1e-6)
        self.assertEqual(sources.bicubic2(flat).shape, (3, 32, 32))

    def test_windows_of_a_video(self):
        images = [picture(i, 16, 16) for i in range(8)]
        images[3] = images[2]  # a held drawing: windows 1 and 2 do not have three different frames
        names = [n for n, _ in sources.windows(images, 10, cut=2.0)]
        self.assertEqual(names, ["image-0", "image-3"])
        cut = sources.windows(images, 10, cut=0.0)[0][1]
        self.assertIs(cut[4], cut[2])  # cut before k+4: the edge is repeated


class Models(unittest.TestCase):
    def test_window_like_rife_window(self):
        out, (top, left) = models.pad(np.ones((3, 720, 1280), np.float32), models.DRBA_ALIGN)
        self.assertEqual((out.shape, top, left), ((3, 768, 1280), 24, 0))
        self.assertEqual(float(out[:, :24].max()), 0.0)
        _, (top, left) = models.pad(np.ones((3, 90, 150), np.float32), models.DRBA_ALIGN)
        self.assertEqual((top, left), (18, 20))  # (128 − 90) / 2 = 19 and (192 − 150) / 2 = 21, rounded to
                                                 # even

    def test_v1_grid(self):
        x = models.rife_input(np.zeros((3, 64, 128), np.float32), np.zeros((3, 64, 128), np.float32), 0.5, 11)
        self.assertEqual((x[0, 7, 0, 0], x[0, 7, 0, -1], x[0, 8, 0, 0], x[0, 8, -1, 0]), (-1.0, 1.0, -1.0, 1.0))
        self.assertAlmostEqual(float(x[0, 9, 0, 0]), 2 / 127)
        self.assertEqual(float(x[0, 6].min()), 0.5)

    def test_rife_gets_k_and_k_plus_2(self):
        with tempfile.TemporaryDirectory() as d:
            net = models.Network(fake_rife(d))
            self.assertEqual((net.kind, net.planes), ("rife", 11))
            win = [np.full((3, 90, 150), v, np.float32) for v in (0.3, 0.9, 0.6, 0.9, 0.9)]
            out = net.middle(win)
            self.assertEqual(out.shape, (3, 90, 150))
            np.testing.assert_allclose(out, 0.3, atol=2e-3)  # (0,3 + 0,6) / 3

    def test_the_warp_grid_stays_in_fp32(self):
        # As in the player's kernels, which recompute it (rife_fused.glsl): rounded to FP16 it moves the picture.
        with tempfile.TemporaryDirectory() as d:
            net = models.Network(fake_warp(d))
            self.assertEqual((net.kind, net.dtype), ("rife", np.float16))
            win = [picture(i, 64, 128) for i in range(5)]
            np.testing.assert_allclose(net.middle(win), 0.5, atol=1e-3)

    def test_drba_gets_k_plus_2_in_the_middle(self):
        with tempfile.TemporaryDirectory() as d:
            net = models.Network(fake_drba(d))
            self.assertEqual(net.kind, "drba")
            win = [np.full((3, 64, 64), v, np.float32) for v in (0.1, 0.9, 0.5, 0.9, 0.2)]
            np.testing.assert_allclose(net.middle(win), 0.5, atol=1e-3)

    def test_reference_fp32(self):
        with tempfile.TemporaryDirectory() as d:
            path = fake_rife(d)
            promoted = fp32.promote(onnx.load(path))
            self.assertTrue(fp32.has_fp16(onnx.load(path)))
            self.assertFalse(fp32.has_fp16(promoted))
            # The weight keeps the value of the shipped file: 1/3 rounded to half precision.
            gain = [numpy_helper.to_array(t) for t in promoted.graph.initializer if t.name == "gain"][0]
            self.assertEqual(gain.dtype, np.float32)
            self.assertEqual(float(gain.ravel()[0]), float(np.float16(1 / 3)))
            ref, shipped = models.Network(path, reference=True), models.Network(path)
            self.assertEqual((ref.dtype, shipped.dtype), (np.float32, np.float16))
            win = [picture(i, 64, 64) for i in range(5)]
            m = measures.compare(ref.middle(win), shipped.middle(win))
            self.assertGreater(m["psnr"], 60.0)
            self.assertLess(m["psnr"], 200.0)  # FP16 rounds: the two outputs are not identical


class Thresholds(unittest.TestCase):
    def report(self, psnr=60.0, codes=4.0, truth=40.0):
        return {"config": {"size": "1280x720", "scenes": 8, "shots": 6, "source": "synthetic"},
                "networks": [{"model": "r.onnx", "fidelity_psnr_worst": psnr, "fidelity_gap_worst": codes,
                             "truth_psnr": truth}]}

    def test_a_drop_crosses_the_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "thresholds.json")
            report.write_gates(path, self.report())
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["networks"]["r.onnx"]["fidelity_psnr_worst_min"], 59.0)
            self.assertEqual(report.check_gates(path, self.report()), [])
            self.assertEqual(len(report.check_gates(path, self.report(psnr=58.5))), 1)
            self.assertEqual(len(report.check_gates(path, self.report(codes=6.0))), 1)
            self.assertEqual(len(report.check_gates(path, self.report(truth=39.5))), 1)

    def test_a_worse_measure_does_not_loosen_without_asking(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "thresholds.json")
            report.write_gates(path, self.report())
            looser = report.write_gates(path, self.report(codes=40.0))
            self.assertEqual(len(looser), 1)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["networks"]["r.onnx"]["fidelity_gap_worst_max"], 5.5)
            report.write_gates(path, self.report(codes=40.0), loosen=True)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["networks"]["r.onnx"]["fidelity_gap_worst_max"], 50.5)
            report.write_gates(path, self.report(psnr=70.0))  # a better measure tightens
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["networks"]["r.onnx"]["fidelity_psnr_worst_min"], 69.0)

    def test_a_partial_run_keeps_the_other_thresholds(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "thresholds.json")
            both = self.report()
            both["networks"].append(dict(both["networks"][0], model="s.onnx"))
            report.write_gates(path, both)
            report.write_gates(path, self.report())  # --only r: s.onnx keeps its threshold
            with open(path, encoding="utf-8") as f:
                self.assertEqual(sorted(json.load(f)["networks"]), ["r.onnx", "s.onnx"])
            regressed = self.report()
            regressed["networks"].append(dict(both["networks"][1], fidelity_psnr_worst=10.0))
            self.assertEqual(len(report.check_gates(path, regressed)), 1)

    def test_a_network_without_threshold_fails(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "thresholds.json")
            report.write_gates(path, self.report())
            other = self.report()
            other["networks"][0]["model"] = "new.onnx"
            self.assertIn("no threshold", report.check_gates(path, other)[0])

    def test_other_configuration_fails_unless_asked(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "thresholds.json")
            report.write_gates(path, self.report())
            other = self.report(psnr=10.0)
            other["config"]["size"] = "640x360"
            failures = report.check_gates(path, other)  # staying silent made the bench green without a
                                                         # verdict
            self.assertEqual(len(failures), 1)
            self.assertIn("thresholds not applied", failures[0])
            self.assertEqual(report.check_gates(path, other, no_thresholds=True), [])


class Work(unittest.TestCase):
    def test_resampling(self):
        flat = np.full((3, 54, 96), 0.25, np.float32)
        for size in ((64, 36), (96, 54), (144, 81), (192, 108)):
            out = work.resize(flat, size, work.hermite, 1)
            self.assertEqual(out.shape, (3, size[1], size[0]))
            self.assertLess(float(np.abs(out - 0.25).max()), 1e-6)  # a flat area stays a flat area, edges
                                                                    # included
        img = picture(3, 54, 96)
        self.assertIs(work.resize(img, (96, 54), work.hermite, 1), img)  # same size: nothing
        # A horizontal ramp halved stays the same ramp (half-pixel centres, no shift).
        ramp = np.broadcast_to(np.linspace(0.0, 1.0, 96, dtype=np.float32), (3, 54, 96)).copy()
        half = work.resize(ramp, (48, 27), work.hermite, 1)
        want = ramp.reshape(3, 27, 2, 48, 2).mean((2, 4))
        self.assertLess(float(np.abs(half - want)[:, :, 2:-2].max()), 1e-3)
        # Upwards, Lanczos gives back the starting image once brought down by averaging: no phase drift.
        up = work.to_screen(ramp, (192, 108))
        back = up.reshape(3, 54, 2, 96, 2).mean((2, 4))
        self.assertLess(float(np.abs(back - ramp)[:, :, 4:-4].max()), 2e-3)

    def test_even_width(self):
        self.assertEqual(work.width_of(540), 960)
        self.assertEqual(work.width_of(360), 640)
        self.assertEqual(work.width_of(270), 480)


class Chroma444(unittest.TestCase):
    def test_color_round_trip(self):
        rgb = picture(3, 54, 96)
        back = chroma444.to_rgb(*chroma444.to_yuv10(rgb).astype(np.float32))
        self.assertLess(float(np.abs(back - rgb).max()), 2.0 / 876.0)  # rounding to 10 bits, no more

    def test_upsampling_in_place(self):
        # A chroma ramp read one column in two (left chroma) gives the ramp back; read at the vertical centre
        # (mean of two lines), it gives it back too.
        ramp = np.broadcast_to(np.arange(96, dtype=np.float64), (54, 96))
        wide = chroma444.up_axis(ramp[:, ::2], 1, 0.0)
        self.assertLess(float(np.abs(wide - ramp)[:, 6:-6].max()), 1e-6)
        rows = np.broadcast_to(np.arange(54, dtype=np.float64)[:, None], (54, 96))
        tall = chroma444.up_axis(rows.reshape(27, 2, 96).mean(1), 0, 0.5)
        self.assertLess(float(np.abs(tall - rows)[6:-6].max()), 1e-6)
        flat = np.full((27, 48), 512.0)
        self.assertLess(float(np.abs(chroma444.up_axis(flat, 0, 0.5) - 512.0).max()), 1e-9)  # edges included


class RifeSize(unittest.TestCase):
    def test_area_mean(self):
        ramp = np.tile(np.arange(6, dtype=np.float32), (1, 3, 1))  # 1 × 3 × 6
        out = rife_size.resize(ramp, 4, 2, rife_size._area_axis)  # 6 → 4 columns: 1.5 pixels per output
        np.testing.assert_allclose(out[0, 0], [1 / 3, 5 / 3, 10 / 3, 14 / 3], atol=1e-6)
        np.testing.assert_allclose(out.sum(), ramp.mean() * 8, rtol=1e-6)  # the mean is kept

    def test_bilinear_keeps_a_flat_image(self):
        flat = np.full((4, 9, 16), 3.0, np.float32)
        np.testing.assert_allclose(rife_size.resize(flat, 48, 27, rife_size._linear_axis), 3.0, atol=1e-6)

    def test_warp(self):
        img = picture(3, 32, 48)
        zero = np.zeros((32, 48), np.float32)
        np.testing.assert_allclose(rife_size.warp(img, zero, zero), img, atol=1e-6)
        moved = rife_size.warp(img, zero + 2.0, zero - 1.0)  # reads 2 px to the right, 1 px higher
        np.testing.assert_allclose(moved[:, 1:, :-2], img[:, :-1, 2:], atol=1e-6)
        half = rife_size.warp(img, zero + 0.5, zero)
        np.testing.assert_allclose(half[:, :, :-1], (img[:, :, :-1] + img[:, :, 1:]) / 2, atol=1e-6)


class RifeInstants(unittest.TestCase):
    def test_middle_given_back_as_is(self):
        a, b = picture(3, 16, 24), picture(3, 16, 24)[:, ::-1, :].copy()
        flow = np.zeros((4, 16, 24), np.float32)
        mask = np.full((1, 16, 24), 0.3, np.float32)
        np.testing.assert_allclose(rife_instants.blend_at(a, b, flow, mask, 0.5), a * 0.3 + b * 0.7, atol=1e-5)

    def test_blend_law_outside_the_middle(self):
        a, b = np.zeros((3, 8, 8), np.float32), np.ones((3, 8, 8), np.float32)
        flow, mask = np.zeros((4, 8, 8), np.float32), np.full((1, 8, 8), 0.5, np.float32)
        # logit(m) = logit(0.5) + B ln((1 − t) / t): at t = 1/3, m = σ(2.591 ln 2), weight of a.
        m = 1 / (1 + np.exp(-rife_instants.BLEND_LAW_B * np.log(2)))
        np.testing.assert_allclose(rife_instants.blend_at(a, b, flow, mask, 1 / 3), 1 - m, atol=1e-5)

    def test_motion_extended_in_a_straight_line(self):
        # A uniform 6 px motion (a towards b) at the middle: at t = 1/3, a is read 2 px back.
        a = picture(3, 16, 32)
        flow = np.zeros((4, 16, 32), np.float32)
        flow[0], flow[2] = -3.0, 3.0
        mask = np.full((1, 16, 32), 1.0, np.float32)
        out = rife_instants.blend_at(a, a, flow, mask, 1 / 3)
        np.testing.assert_allclose(out[:, :, 4:], a[:, :, 2:-2], atol=1e-4)


class Flicker(unittest.TestCase):
    def test_shots_cuts_fades_and_gate(self):
        """A pan of 3 px per frame (12 frames), a cut, a held drawing ending in a fade (12 frames). The "calm"
        output shakes less than the "lively" one: it must win every shot, the cut must close the first and the fade
        be excluded. The flow is exact (0 or 3 px, the better of the two), read in batches of 10 frames. Then: an
        output shifted by one frame is refused, a shorter one reported, and the file of a fake nvof_dump (S10.5
        format, forward then backward) aligns the pan exactly, the grid of 4 falling on its blocks."""
        rng = np.random.default_rng(1)
        tex = [flicker.box(rng.uniform(0, 255, (60, 160)).astype(np.float32), 2) for _ in range(2)]
        refs = [tex[0][5:45, 3 * n:3 * n + 64] for n in range(12)]
        refs += [tex[1][5:45, 40:104] * (1.0 - 0.02 * max(0, n - 8)) for n in range(12)]
        refs = [np.repeat(np.clip(r, 0, 255)[..., None], 3, 2).astype(np.uint8) for r in refs]

        def flow_of(imgs):
            out = []
            for a, b in zip(imgs, imgs[1:]):
                ya, yb = flicker.luma(a), flicker.luma(b)
                d = min((0, 3), key=lambda d: np.abs(ya[:, d:] - yb[:, :64 - d]).mean())
                fa = np.zeros((2, 40, 64), np.float32)
                fa[0] = d
                out.append(flicker.Aligned(fa, None))
            return out

        def noisy(amp):
            return [flicker.luma(r) + rng.uniform(-amp, amp, (40, 64)) for r in refs]

        outs = {"lively": noisy(4.0), "calm": noisy(1.0)}
        plans, count = flicker.run(refs, outs, flow_of, chunk=10)
        self.assertEqual(count, {"ok": 19, "cut": 1, "fade": 3, "uneven": False})
        self.assertEqual([(p["start"], p["end"], p["pairs"], p["excluded"]) for p in plans],
                         [(0, 11, 11, 0), (12, 23, 8, 3)])
        self.assertTrue(all(p["best"] == "calm" for p in plans))
        self.assertEqual(flicker.verdict(plans, "lively", "calm"), 1.0)
        self.assertEqual(flicker.verdict(plans, "calm", "lively"), 0.0)
        self.assertIn("100%", flicker.markdown(plans, ["lively", "calm"], count, 1.0))
        with self.assertRaises(SystemExit):
            flicker.run(refs, {"lively": outs["lively"][1:], "calm": outs["calm"]}, flow_of, chunk=10)
        self.assertTrue(flicker.run(refs, {"lively": outs["lively"][:-1], "calm": outs["calm"]}, flow_of,
                                          chunk=10)[1]["uneven"])

        with tempfile.TemporaryDirectory() as tmp:
            tool = os.path.join(tmp, "nvof_dump")
            with open(tool, "w", encoding="utf-8") as f:
                f.write(f"#!{sys.executable}\nimport sys\nimport numpy as np\nfor line in sys.stdin:\n"
                        "    w, h, a, b, o = line.rstrip('\\n').split('\\t')\n"
                        "    n = (int(w) + 3) // 4 * ((int(h) + 3) // 4)\n"
                        "    v = np.zeros((2, n, 2), np.int16)\n    v[0, :, 0], v[1, :, 0] = -3 * 32, 3 * 32\n"
                        "    v.tofile(o)\n    print('ok ' + o)\n")
            os.chmod(tool, 0o755)
            pairs = [make() for make in flicker.flow_nvof(tool)(refs[:4])]
        for k, al in enumerate(pairs):
            ra, rb = al.pair(flicker.luma(refs[k]), flicker.luma(refs[k + 1]))
            self.assertLess(float(np.abs(ra - rb)[al.inside].max()), 1.0)
            self.assertGreater(float(al.inside.mean()), 0.9)
        f = np.array([[[0.0, 10.0, 20.0]]], np.float32)  # three blocks of 4 over 10 pixels: centres at 1.5
                                                         # and 5.5
        self.assertTrue(np.allclose(flicker.scale(f, 10, 1, 4)[0, 0, [1, 2, 5, 6]], [0, 1.25, 8.75, 11.25]))


class TilesPan(unittest.TestCase):
    def test_real_or_ghost_camera(self):
        """A smooth texture sliding by 0.6 px per frame: 0.6 read within 0.03, consistent direction, direct
        translation equal to the sum. The same texture held under noise: nothing moves, inconsistent
        direction."""
        rng = np.random.default_rng(2)
        tex = flicker.box(rng.uniform(0, 255, (96, 128)), 3).astype(np.float64)
        rgb = np.repeat(tex[..., None], 3, 2)
        pan = [tiles_pan.shift(rgb, 0.6 * k, 0.0, "lanczos3") for k in range(8)]
        cam = tiles_pan.camera(pan)
        self.assertAlmostEqual(cam["mediane"][0], 0.6, delta=0.03)
        self.assertAlmostEqual(cam["mediane"][1], 0.0, delta=0.03)
        self.assertGreater(cam["coherence"], 0.95)
        self.assertAlmostEqual(cam["direct"][0], 4.2, delta=0.15)
        still = [rgb + rng.normal(0, 2.0, rgb.shape) for _ in range(8)]
        cam = tiles_pan.camera(still)
        self.assertLess(cam["median_norm"], 0.05)

    def test_exact_whole_offset_and_gate(self):
        """A network that doubles each pixel commutes with an integer shift: reuses shifted by 2δ are exact
        there, the reuse without a shift is not."""
        class Double:
            def upscale(self, img):
                return np.repeat(np.repeat(img, 2, axis=1), 2, axis=2)

        rng = np.random.default_rng(3)
        frame = np.repeat(flicker.box(rng.uniform(0, 255, (160, 160)), 2)[..., None], 3, 2).astype(np.float64)
        rows = tiles_pan.subpixel(Double(), frame, 128, (0.25, 1.0, 2.0))
        by = {(d, what.split(" (")[0]): worst for d, what, worst, _, _ in rows}
        for d in (1.0, 2.0):
            self.assertLess(by[(d, "output shifted by 2δ")], 1e-6)
            self.assertGreater(by[(d, "output recomputed without shift")], 1.0)
        self.assertGreater(by[(0.25, "output recomputed without shift")], 1.0)
        self.assertEqual(tiles_pan.gate(frame, frame, 8), (0.0, 0.0, 0.0))


class TilesCheck(unittest.TestCase):
    def test_composed_output(self):
        """A network that doubles each pixel, four frames of 128 × 64 (grid of 2 × 4 tiles of 64 × 16): a reuse
        of an identical frame, then tiles that cover the change, are exact; tiles that miss it leave the
        change's difference, in the worst block as on average."""
        class Double:
            def upscale(self, img):
                return np.repeat(np.repeat(img, 2, axis=1), 2, axis=2)

        rng = np.random.default_rng(4)
        base = rng.integers(40, 200, (64, 128), dtype=np.uint8)
        changed = base.copy()
        changed[4:12, 70:90] = 20  # in the first two rows of tiles, column 1
        with tempfile.TemporaryDirectory() as folder:
            for k, img in enumerate((base, base, changed, changed)):
                img.tofile(os.path.join(folder, f"{k}.y"))
            with open(os.path.join(folder, "taches.tsv"), "w", encoding="utf-8") as fh:
                fh.write("128\t64\t0.y\t1.y\t0.flux\t0.carte\n")

            def run(masks):
                for k, mask in enumerate(masks, start=1):
                    np.array(mask, np.uint8).tofile(os.path.join(folder, f"{k}.core"))
                args = types.SimpleNamespace(folder=folder, masks=folder, divisor=1, images=len(masks),
                                             detail=False)
                return tiles_check.control(args, Double())

            covered = run([[0] * 8, [1, 1, 1, 1, 0, 0, 0, 0], [0] * 8])
            self.assertEqual([r[1] for r in covered], ["R", "T", "R"])
            self.assertTrue(all(r[3] == 0.0 and r[4] == 0.0 for r in covered))
            missed = run([[0] * 8, [1, 0, 1, 0, 0, 0, 0, 0], [1] * 8])
            self.assertGreater(missed[1][3], 1.0)
            self.assertGreater(missed[1][4], 0.0)
            self.assertEqual(missed[2][1:], ("C", 8, 0.0, 0.0))

    def test_flicker(self):
        """The PC's flow (a vector of 1 pixel to the right) upscaled to the output is worth 2. Over ten frames of a
        background sliding by one pixel per frame, with grain that changes on every frame: a frozen tile does not
        pass the gate, the same sequence passes it, a sequence that shakes more does not."""
        class Double:
            def upscale(self, img):
                return np.repeat(np.repeat(img, 2, axis=1), 2, axis=2)

        rng = np.random.default_rng(7)
        background = rng.integers(40, 200, (64, 160)).astype(np.float32)
        background = (background + np.roll(background, 1, 1) + np.roll(background, 1, 0) + np.roll(background, (1, 1), (0, 1))) / 4
        with tempfile.TemporaryDirectory() as folder:
            vectors = np.zeros((16, 32, 2), np.int16)
            vectors[..., 0] = 32  # S10.5: 1 pixel
            for k in range(10):
                img = background[:, k:k + 128] + rng.normal(0, 1.0, (64, 128))
                np.clip(np.rint(img), 0, 255).astype(np.uint8).tofile(os.path.join(folder, f"{k}.y"))
                np.concatenate([vectors.ravel(), np.zeros(16 * 32, np.int16)]).tofile(
                    os.path.join(folder, f"{k}.flux"))
                if k > 0:
                    np.array([1] * 7 + [0], np.uint8).tofile(os.path.join(folder, f"{k}.core"))
            with open(os.path.join(folder, "taches.tsv"), "w", encoding="utf-8") as fh:
                fh.write("128\t64\t0.y\t1.y\t0.flux\t0.carte\n")
            flow = tiles_check.pc_flow(folder, 0, (128, 64), (256, 128))
            self.assertEqual(flow.shape, (2, 128, 256))
            self.assertTrue(np.allclose(flow[0], 2.0) and np.allclose(flow[1], 0.0))
            args = types.SimpleNamespace(folder=folder, masks=folder, divisor=1, images=9, detail=False)
            keep = ([], [])
            tiles_check.control(args, Double(), keep)
            self.assertEqual(len(keep[0]), 10)
            # Tile 7, never recomputed, stays in place when the background slides: it shakes, the gate sees
            # it.
            text, held = tiles_check.flicker(args, *keep)
            self.assertIn("| 1 | 0–9 | 9 |", text)
            self.assertFalse(held)
            self.assertTrue(tiles_check.flicker(args, keep[0], keep[0])[1])
            shaky = [y + rng.normal(0, 3.0, y.shape).astype(np.float32) for y in keep[0]]
            self.assertFalse(tiles_check.flicker(args, keep[0], shaky)[1])


if __name__ == "__main__":
    unittest.main()
