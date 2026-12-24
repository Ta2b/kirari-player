#!/usr/bin/env python3
"""Tests of the measurement and model tools, without a GPU or a shipped model: python3 -I tools/common/test_tools.py

Covers the fixes of the measurement tools: shared PPM reader and PQ, dark threshold in nits of the step count,
verdict of the ring's gate, noise of bench_summary.py; and the summary of the GPU profile of an A/B bench
(bench_gpu_summary.py)."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "common"))
import hdr  # noqa: E402


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, TOOLS / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_ppm16(path, pixels):
    h, w, _ = pixels.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n65535\n".encode())
        f.write(pixels.astype(">u2").tobytes())


class Hdr(unittest.TestCase):
    def test_pq_round_trip_and_known_values(self):
        nits = np.array([0.1, 1.0, 100.0, 1000.0])
        self.assertTrue(np.allclose(hdr.pq_to_nits(hdr.nits_to_pq(nits)), nits, rtol=1e-6))
        self.assertAlmostEqual(float(hdr.nits_to_pq(203.0)), 0.58069, places=4)
        self.assertAlmostEqual(float(hdr.nits_to_pq(0.325)), 0.10, places=3)  # the old "--dark 0,10"

    def test_ppm_reader_refuses_a_truncated_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.ppm")
            with open(path, "wb") as f:
                f.write(b"P6\n2 2\n65535\n")
            with self.assertRaises(ValueError):
                hdr.read_ppm16(path)
            write_ppm16(path, np.full((2, 2, 3), 65535))
            self.assertEqual(hdr.read_ppm16(path).max(), 1.0)
            with open(path, "wb") as f:
                f.write(b"P6\n1 1\n255\n\x10\x20\x30")
            with self.assertRaises(ValueError):
                hdr.read_ppm16(path)  # strict: 65535 expected
            self.assertEqual(hdr.read_ppm16(path, strict16=False).shape, (1, 1, 3))
            # A cut header (without whitespace after the maximum, or in the middle of a comment): refused, not
            # an endless loop.
            for header in (b"P6\n4 4\n65535", b"P6\n4 4\n", b"P6\n# cut"):
                with open(path, "wb") as f:
                    f.write(header)
                with self.assertRaises(ValueError):
                    hdr.read_ppm16(path)


class Banding(unittest.TestCase):
    def gradient(self, nits, steps=40, plateau=20, height=4):
        """Plateaus one 10-bit code step apart, around the `nits` level."""
        step = 65535.0 / 1023.0
        base = float(hdr.nits_to_pq(nits)) * 65535.0
        row = np.concatenate([np.full(plateau, round(base + k * step)) for k in range(steps)])
        return np.repeat(row[None, :, None], 3, axis=2).repeat(height, axis=0).astype(np.float64)

    def test_5_nit_plateaus_counted_with_the_threshold_in_nits(self):
        banding = load("banding", "ring/banding.py")
        image = self.gradient(5.0)
        # The old threshold (PQ code 0.10 = 0.33 nit) saw nothing at 5 nits.
        self.assertEqual(banding.bands(image, 16, 0.10), 0.0)
        self.assertGreater(banding.bands(image), 0.0)
        self.assertGreater(banding.dark_code(20.0), 0.35)

    def test_no_plateau_above_the_threshold(self):
        banding = load("banding", "ring/banding.py")
        self.assertEqual(banding.bands(self.gradient(100.0)), 0.0)


@unittest.skipUnless(shutil.which("bash"), "bash absent")
class Scripts(unittest.TestCase):
    def test_ring_gate_fails_on_a_truncated_ppm(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "stub.sh"
            stub.write_text(
                '#!/bin/bash\nfor a in "$@"; do case $a in --snapshot=*) o=${a#--snapshot=};; esac; done\n'
                "printf 'P6\\n2 2\\n65535\\n' > \"$o\"\n")
            stub.chmod(0o755)
            (Path(tmp) / "cal.mkv").write_bytes(b"")
            (Path(tmp) / "shots.tsv").write_text("plan01\tcal\t3\tcalibration\n")
            env = dict(os.environ, L=str(stub), CAL=str(Path(tmp) / "cal.mkv"), STILLS=tmp,
                       SHOTS=str(Path(tmp) / "shots.tsv"))
            run = subprocess.run(["bash", str(TOOLS / "grade/compare_shots.sh"), "", "--x", str(Path(tmp) / "out")],
                                 env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)  # 0 before
            self.assertIn("measurement failed", (Path(tmp) / "out/resume.tsv").read_text(encoding="utf-8"))

    def test_ring_gate_gives_its_verdict_and_its_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            grey = np.full((8, 8, 3), 30000, np.uint16)
            write_ppm16(t / "a.ppm", grey)
            write_ppm16(t / "b.ppm", grey + 3000)
            stub = t / "stub.sh"  # --x: another image than without
            stub.write_text(
                f'#!/bin/bash\ni={t}/a.ppm\nfor a in "$@"; do case $a in --snapshot=*) o=${{a#--snapshot=}};; '
                f'--x) i={t}/b.ppm;; esac; done\ncp "$i" "$o"\n')
            stub.chmod(0o755)
            (t / "cal.mkv").write_bytes(b"")
            (t / "shots.tsv").write_text("cal01\tcal\t0\tcalibration\n")
            env = dict(os.environ, L=str(stub), CAL=str(t / "cal.mkv"), STILLS=tmp, SHOTS=str(t / "shots.tsv"))
            for options, code, verdict in (("", 0, "pass"), ("--x", 1, "FAIL")):
                run = subprocess.run(["bash", str(TOOLS / "grade/compare_shots.sh"), "", options, str(t / "out")],
                                     env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(run.returncode, code, run.stdout + run.stderr)
                row = (t / "out/resume.tsv").read_text(encoding="utf-8").splitlines()[1].split("\t")
                self.assertEqual(row[-1], verdict)
                self.assertEqual(all(row[2:-1]), True, row)  # the five figures kept


class Witness(unittest.TestCase):
    def test_an_export_sent_to_vulkan_proves_nothing(self):
        witness = load("witness", "bench/witness/witness.py")
        export = "[app] [info] export: a.mkv; SPAN · cuda · 1920x1080\n"
        self.assertIsNone(witness.engine_refusal(export, "cuda"))
        # The player's line (src/app/play/live/chain_verdict.cpp), after a chain that had started on CUDA.
        moved = "[app] [warning] kernel verdict: SPAN refused, the chain moves to kirari_backend_vulkan.so\n"
        self.assertIn("the chain moves to {}", (TOOLS.parent / "src/app/play/live/chain_verdict.cpp").read_text(
            encoding="utf-8"))
        self.assertIn("kernel verdict", witness.engine_refusal(export + moved, "cuda") or "")


class WrapLumaRgb(unittest.TestCase):
    def test_both_chroma_upsamplings_give_a_valid_model(self):
        try:
            import onnx
            import onnxruntime as ort
            from onnx import TensorProto, helper, numpy_helper
        except ImportError as error:
            self.skipTest(str(error))
        wrap = load("wrap_luma_rgb", "upscale/wrap_luma_rgb.py")
        weights = numpy_helper.from_array(np.full((4, 1, 3, 3), 0.1, np.float32), "w")
        graph = helper.make_graph(
            [helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]),
             helper.make_node("DepthToSpace", ["c"], ["y"], blocksize=2)],
            "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, "h", "w"])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, "h2", "w2"])], [weights])
        luma = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        luma.ir_version = 9
        image = np.random.default_rng(0).random((1, 3, 8, 8)).astype(np.float16)
        for mode in ("linear", "cubic"):
            out = wrap.wrap(luma, mode)
            sess = ort.InferenceSession(out.SerializeToString(), providers=["CPUExecutionProvider"])
            result = sess.run(None, {"input": image})[0]
            self.assertEqual(result.shape, (1, 3, 16, 16), mode)
            self.assertTrue(np.isfinite(result.astype(np.float32)).all())


class BenchSummary(unittest.TestCase):
    def test_cadence_joins_confirmations_by_identifier(self):
        resume = load("bench_summary", "bench/bench_summary.py")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "bench.tsv")
            path.with_suffix(".screen.tsv").write_text(
                "\t".join(resume.SCREEN_COLUMNS) + "\n"
                "14\t30000\t5000000\t104\t0x7\n"
                "12\t15000\t5000000\t101\t0x7\n"
                "11\t10000\t5000000\t100\t0x7\n"
                "13\t0\t0\t0\t0x0\n",
                encoding="utf-8",
            )
            rows = [{"present_id": str(seq), "fresh": str(int(seq != 12)), "feedback_id": "99"}
                    for seq in range(11, 16)]
            stats = resume.visible_stats(path, rows)
            self.assertEqual(stats["new_frames_s"], 50.0)
            self.assertEqual(stats["visible_p95_ms"], 20.0)
            self.assertEqual(stats["repetitions_confirmees"], 1)
            self.assertEqual(stats["compositor_discards"], 1)
            self.assertEqual(stats["no_feedback"], 1)
            self.assertIsNone(resume.visible_stats(Path(tmp, "old.tsv"), rows))

    def test_a_skipped_frame_counts_once(self):
        # A skipped frame raises both counters of --stats, as lost_frames (frame_stats.h) reads them.
        row = {"fresh": "1", "interval_us": "41667", "visible_us": "0", "acquire_us": "0", "render_us": "0",
               "why": "i", "input_us": "0"}
        rows = [{**row, "host_us": "0", "pts_us": "0", "dropped": "2", "missing": "0"},
                {**row, "host_us": "41667", "pts_us": "41667", "dropped": "3", "missing": "1"}]
        self.assertEqual(load("bench_summary", "bench/bench_summary.py").summarize(rows)["drops"], 3)
        interface = load("interface_bench", "bench/interface/interface_bench.py")
        self.assertEqual(interface.measure(rows)["lost"], [1])
        small = load("small_gpus", "bench/small_gpus.py")
        columns = [*rows[0], "display_gpu_us"]
        columns += [f"other{i}" for i in range(small.STATS_COLUMNS - len(columns))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "stats.tsv")
            path.write_text("".join("\t".join(line) + "\n" for line in
                                    [columns, *([r.get(c, "0") for c in columns] for r in rows)]),
                            encoding="utf-8")
            self.assertEqual(small.read_stats(path)[1], 3)

    def test_noise_on_both_sides_and_round_count(self):
        resume = load("bench_summary", "bench/bench_summary.py")
        calm = [10.0, 10.1, 10.0, 9.9, 10.0]
        self.assertEqual(resume.verdict(calm, [11.0, 15.0, 7.0, 13.0, 9.0], higher_is_better=False), "noise")
        self.assertTrue(resume.verdict([10.0, 10.1, 10.0], [12.0, 12.1, 12.0],
                                       higher_is_better=False).startswith("to confirm"))
        self.assertEqual(resume.verdict(calm, [12.0, 12.1, 12.0, 11.9, 12.0],
                                        higher_is_better=False), "regression")


class BenchGpuSummary(unittest.TestCase):
    def test_steps_sorted_by_family_and_median_gap(self):
        resume = load("bench_gpu_summary", "bench/bench_gpu_summary.py")
        header = "etape\tmesures\ttotal_ms\tmediane_ms\tp95_ms\n"
        with tempfile.TemporaryDirectory() as d:
            for name, rife, ms in [("excerpt1-round1-A-1.gpu.tsv", "rife_v4.22_lite", 1.0),
                                   ("excerpt1-round1-B-2.gpu.tsv", "rife_v4.25", 1.5),
                                   ("excerpt1-round2-A-3.gpu.tsv", "rife_v4.22_lite", 1.2),
                                   ("excerpt1-round2-B-4.gpu.tsv", "rife_v4.25", 1.3),
                                   ("prechauffage-1-A.gpu.tsv", "rife_v4.22_lite", 9.0)]:
                Path(d, name).write_text(header + f"RIFE · {rife}\t10\t10\t{ms}\t2\n", encoding="utf-8")
            text = resume.report(resume.collect(d))
        self.assertIn("RIFE (RIFE · rife_v4.22_lite / RIFE · rife_v4.25)", text)
        self.assertIn("median 1.10 ms", text)  # A: 1.0 and 1.2; the warm-up does not count
        self.assertIn("median 1.40 ms", text)
        self.assertIn("+27.3 %", text)


class AuditE16Grade(unittest.TestCase):
    def test_worst_signed_measure_is_the_largest_absolute_gap(self):  # C46-07
        check = load("check_hdr", "grade/check_hdr.py")
        self.assertEqual(check.worst("skin_diaph", [-0.8, 0.1]), -0.8)
        self.assertEqual(check.worst("skin_diaph", [0.2, -0.1]), 0.2)
        self.assertEqual(check.worst("peak", [3.0, 5.0, 4.0]), 5.0)

    def test_sequence_reference_falls_back_on_the_shot_frame(self):  # C46-08
        check = load("check_hdr", "grade/check_hdr.py")
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "plan.pq.ppm").write_bytes(b"x")
            self.assertEqual(check.reference_path(tmp, "plan", "c/plan-002.pq.ppm"), os.path.join(tmp, "plan.pq.ppm"))
            Path(tmp, "plan-002.pq.ppm").write_bytes(b"x")
            self.assertEqual(check.reference_path(tmp, "plan", "c/plan-002.pq.ppm"),
                             os.path.join(tmp, "plan-002.pq.ppm"))

    def test_banding_picks_the_dark_area_in_nits_not_codes(self):  # C46-10
        banding = load("banding", "ring/banding.py")
        step = 65535.0 / 1023.0

        def green(nits):  # plateaus of one 10-bit code on the green channel only
            base = float(hdr.nits_to_pq(nits)) * 65535.0
            row = np.zeros((40 * 20, 3))
            for k in range(40):
                row[k * 20:(k + 1) * 20, 1] = round(base + k * step)
            return np.repeat(row[None], 4, axis=0)

        # Pure green at 40 nits: 27 nits of BT.2020 luminance, outside the dark zone (20 nits). Weighting the
        # PQ codes gave 0.68 × 0.43 = 0.29 < 0.36: the zone looked dark.
        self.assertEqual(banding.bands(green(40.0)), 0.0)
        self.assertGreater(banding.bands(green(20.0)), 0.0)  # 13.6 nits of luminance: well inside the zone


class AuditE16Scripts(unittest.TestCase):
    def run_script(self, args, env, timeout=120):
        return subprocess.run(["bash", *args], env=env, capture_output=True, text=True, timeout=timeout)

    def test_capture_stays_in_the_named_shot(self):  # C46-01
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            stub = t / "stub.sh"
            stub.write_text('#!/bin/bash\necho "$@" >> "%s"\nfor a in "$@"; do case $a in --snapshot=*) o=${a#--snapshot=};; esac; done\n'
                            "printf 'P6\\n2 2\\n65535\\n' > \"$o\"\n" % (t / "appels.txt"))
            stub.chmod(0o755)
            # The clip and the list as they are: eighteen shots of 6 s, one chapter each.
            clip = TOOLS.parent / "data/calibration/calibration.mkv"
            chapters = [(6.0 * k, 6.0 * k + 6.0) for k in range(18)]
            if shutil.which("ffprobe"):
                probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "chapter=start_time,end_time",
                                        "-of", "csv=p=0", str(clip)], capture_output=True, text=True, check=True)
                self.assertEqual(chapters, [tuple(map(float, line.split(",")[:2]))
                                            for line in probe.stdout.splitlines()])
            env = dict(os.environ, L=str(stub), CAL=str(clip), STILLS=tmp)

            def captures():  # the instant of each capture with the options A
                calls = [line for line in (t / "appels.txt").read_text().splitlines() if "--x" not in line]
                (t / "appels.txt").unlink()
                option = lambda line, name: float(line.split(f"--{name}=")[1].split()[0])  # noqa: E731
                return [option(line, "start") + option(line, "snapshot-at") for line in calls]

            for snap_at in ("4", "10"):  # 10: beyond the shot, brought back to its duration minus 1 s
                env["SNAP_AT"] = snap_at
                self.run_script([str(TOOLS / "grade/compare_shots.sh"), "", "--x", str(t / "out")], env)
                taken = captures()
                self.assertEqual(len(taken), 18)
                if snap_at == "10" and not shutil.which("ffprobe"):
                    taken.pop()  # the last shot ends with the file, whose duration ffprobe gives
                for (start, end), instant in zip(chapters, taken):
                    self.assertTrue(start < instant < end, f"SNAP_AT={snap_at}: {instant} s, shot {start} to {end} s")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg absent")
    def test_excerpt_cut_at_the_shot_not_at_the_keyframe(self):  # C46-02
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            source = t / "e.mkv"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=d=30:r=24",
                            "-c:v", "libx264", "-g", "240", str(source)], check=True)
            (t / "ep.tsv").write_text(f"a\t{source}\t10\n")
            run = self.run_script([str(TOOLS / "grade/make_stills.sh"), str(t / "ep.tsv"), str(t / "o")], os.environ)
            self.assertEqual(run.returncode, 0, run.stderr)
            probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                    "stream=codec_name:format=duration", "-of", "csv=p=0", str(t / "o/a.mkv")],
                                   capture_output=True, text=True, check=True).stdout
            self.assertIn("ffv1", probe)
            self.assertIn("8.0", probe)  # exactly 8 s: not cut on the previous keyframe
            (t / "ep.tsv").write_text(f"a\t{source}\t1\n")
            self.assertNotEqual(self.run_script([str(TOOLS / "grade/make_stills.sh"), str(t / "ep.tsv"),
                                                 str(t / "o")], os.environ).returncode, 0)

    def test_bench_alternates_the_variant_order(self):  # C46-05
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            kirari = t / "kirari"
            resume = load("bench_summary", "bench/bench_summary.py")
            rows = ["\t".join(resume.COLUMNS),
                    "1\t1000\t0\t1\t0\t100\t0\t0\t0\ti\t0\t0\t0\t0",
                    "2\t1001000\t41667\t1\t0\t100\t0\t41667\t0\ti\t0\t0\t0\t0"]
            kirari.write_text(f'''#!/usr/bin/env python3
import sys
from pathlib import Path
for arg in sys.argv[1:]:
    if arg.startswith("--data-dir="):
        with Path({str(t / "order.txt")!r}).open("a") as file:
            print(arg.rsplit("data-", 1)[1], file=file)
    if arg.startswith("--stats="):
        Path(arg.split("=", 1)[1]).write_text({chr(10).join(rows) + chr(10)!r})
''')
            kirari.chmod(0o755)
            (t / "e.tsv").write_text("video.mkv\t0\n")
            run = self.run_script([str(TOOLS / "bench/bench.sh"), "--a=-a", "--b=-b", f"--excerpts={t / 'e.tsv'}",
                                   f"--output={t / 'out'}", "--rounds=2", "--seconds=1", f"--kirari={kirari}"],
                                  os.environ)
            self.assertEqual(run.returncode, 0, run.stderr)
            order = (t / "order.txt").read_text().split()[2:]  # without the two warm-up passes
            self.assertEqual("".join(order), "ABABBABA")

    def test_bench_gives_each_variant_its_environment_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            kirari = t / "kirari"
            resume = load("bench_summary", "bench/bench_summary.py")
            rows = ["\t".join(resume.COLUMNS),
                    "1\t1000\t0\t1\t0\t100\t0\t0\t0\ti\t0\t0\t0\t0",
                    "2\t1001000\t41667\t1\t0\t100\t0\t41667\t0\ti\t0\t0\t0\t0"]
            kirari.write_text(f'''#!/usr/bin/env python3
import os
import sys
from pathlib import Path
for arg in sys.argv[1:]:
    if arg.startswith("--data-dir="):
        data = Path(arg.split("=", 1)[1])
        with Path({str(t / "seen.txt")!r}).open("a") as file:
            print(data.name, os.environ.get("KIRARI_AB_TEST", "-"), (data / "play.toml").read_text().strip(),
                  file=file)
    if arg.startswith("--stats="):
        Path(arg.split("=", 1)[1]).write_text({chr(10).join(rows) + chr(10)!r})
''')
            kirari.chmod(0o755)
            (t / "e.tsv").write_text("video.mkv\t0\n")
            (t / "settings").mkdir()
            (t / "settings" / "play.toml").write_text("version = 2\n")
            run = self.run_script([str(TOOLS / "bench/bench.sh"), "--b-env=KIRARI_AB_TEST=0",
                                   f"--data={t / 'settings'}", f"--excerpts={t / 'e.tsv'}",
                                   f"--output={t / 'out'}", "--rounds=1", "--seconds=1", f"--kirari={kirari}"],
                                  os.environ)
            self.assertEqual(run.returncode, 0, run.stderr)
            seen = set((t / "seen.txt").read_text().splitlines())
            self.assertEqual(seen, {"data-A - version = 2", "data-B 0 version = 2"})

    def test_vulkan_presets_refuse_to_empty_the_table_without_source(self):  # C46-04
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "net_presets.cpp")
            out.write_text("// table en place\n")
            cmd = [sys.executable, "-I", str(TOOLS / "vk/presets_from_cache.py"), "--out", str(out)]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if (TOOLS / "vk/presets").is_dir() and list((TOOLS / "vk/presets").glob("*.tsv")):
                self.skipTest("caches are stored in tools/vk/presets")
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(out.read_text(), "// table en place\n")
            self.assertEqual(subprocess.run(cmd + ["--allow-empty"], capture_output=True, text=True, timeout=60).returncode, 0)


class PruneCaches(unittest.TestCase):
    def test_keeps_the_newest_copy_of_each_kind(self):
        q = load("prune_caches", "ci/prune-caches.py")
        sha_a, sha_b = "a" * 40, "b" * 40
        caches = [
            {"id": 1, "ref": "refs/heads/main", "key": f"ccache-player-cuda-{sha_a}", "createdAt": "2026-12-01"},
            {"id": 2, "ref": "refs/heads/main", "key": f"ccache-player-cuda-{sha_b}", "createdAt": "2026-12-03"},
            {"id": 3, "ref": "refs/heads/main", "key": "sccache-release-windows-win25-47405904145", "createdAt": "2026-12-02"},
            {"id": 4, "ref": "refs/heads/main", "key": "sccache-release-windows-win25-47405900000", "createdAt": "2026-12-04"},
            {"id": 5, "ref": "refs/heads/other", "key": f"ccache-player-cuda-{sha_a}", "createdAt": "2026-12-01"},
            {"id": 6, "ref": "refs/heads/main", "key": "deps-player-gcc-13", "createdAt": "2026-11-01"},
            # Under a tag: nobody else will read it back, even if alone of its kind.
            {"id": 7, "ref": "refs/tags/v1.0.0", "key": f"ccache-release-linux-{sha_a}", "createdAt": "2026-12-05"},
        ]
        self.assertEqual(sorted(c["id"] for c in q.stale(caches)), [1, 3, 7])

    def test_a_hashfiles_fingerprint_is_a_suffix(self):
        # The dependency and vcpkg keys end with hashFiles() (sha256): each fingerprint was its own kind, and the
        # old prefixes were never pruned.
        q = load("prune_caches", "ci/prune-caches.py")
        self.assertEqual(q.kind("deps-core-gcc-13-" + "c" * 64), "deps-core-gcc-13")
        caches = [
            {"id": 1, "ref": "refs/heads/main", "key": "deps-core-gcc-13-" + "a" * 64, "createdAt": "2026-12-01"},
            {"id": 2, "ref": "refs/heads/main", "key": "deps-core-gcc-13-" + "b" * 64, "createdAt": "2026-12-03"},
        ]
        self.assertEqual([c["id"] for c in q.stale(caches)], [1])


if __name__ == "__main__":
    unittest.main()
