"""Contrats de disposition et de parité du banc TensorRT (sans GPU)."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper

import qualify_trt_linear as bench


class LayoutTests(unittest.TestCase):
    def test_output_roles_can_protect_each_encoder_channel(self):
        self.assertEqual(bench.output_groups(4, False, True), ((0, 1), (1, 2), (2, 3), (3, 4)))
        self.assertEqual(bench.output_groups(52, True, False), ((0, 16), (16, 20), (20, 52)))
        with self.assertRaises(ValueError):
            bench.output_groups(4, True, False)

    def test_tuning_keeps_builder_and_tiling_levels_explicit(self):
        args = SimpleNamespace(builder_level=5, tiling_level=3, search="mixed")
        self.assertEqual(bench.search_flags(args), ["--builderOptimizationLevel=5", "--tilingOptimizationLevel=3",
                                                    "--tuningSearch=mixed"])

    def test_hwc8_preserves_pixel_channel_order_and_padding(self):
        logical = np.array([[[[1, 2]], [[3, 4]], [[5, 6]]]], dtype="<f2")
        packed = bench.pack(logical, "hwc8")
        np.testing.assert_array_equal(packed.ravel(), [1, 3, 5, 0, 0, 0, 0, 0,
                                                       2, 4, 6, 0, 0, 0, 0, 0])
        packed.ravel()[3] = 99  # le canal de remplissage n'est pas un canal logique
        np.testing.assert_array_equal(bench.unpack(packed, logical.shape, "hwc8"), logical)

    def test_linear_does_not_reorder_or_pad(self):
        logical = np.array([[[[1, 2]], [[3, 4]], [[5, 6]]]], dtype="<f2")
        np.testing.assert_array_equal(bench.pack(logical, "chw").ravel(), [1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(bench.unpack(logical.ravel(), logical.shape, "chw"), logical)

    def test_hwc_has_no_padding_for_four_encoder_channels(self):
        logical = np.arange(8, dtype='<f2').reshape(1, 4, 1, 2)
        packed = bench.pack(logical, 'hwc')
        np.testing.assert_array_equal(packed.ravel(), [0, 2, 4, 6, 1, 3, 5, 7])
        np.testing.assert_array_equal(bench.unpack(packed, logical.shape, 'hwc'), logical)
        self.assertEqual(bench.layout({'ProfileInfo': [{'Format': 'kHWC'}]}), 'hwc')
        self.assertEqual(bench.layout({'ProfileInfo': [{'Format': 'Non-vectorized channel-last FP16 format'}]}), 'hwc')

    def test_unpack_refuses_truncated_padded_buffer(self):
        with self.assertRaises(ValueError):
            bench.unpack(np.zeros(15, dtype="<f2"), (1, 3, 1, 2), "hwc8")

    def test_inspector_accepts_hwc8_but_not_hwc16(self):
        def tensor(name, mode, fmt):
            return {"Name": name, "IOMode": mode, "DataType": "Half", "Dimensions": [1, 3, 1, 2],
                    "ProfileInfo": [{"Format": fmt}]}

        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "layers.json"
            report.write_text(json.dumps({"I/O Tensors": [
                tensor("x", "Input", "Eight channel FP16 format (kHWC8)"),
                tensor("y", "Output", "Row major linear FP16 format (kLINEAR)")]}))
            source, output = bench.bindings(report)
            self.assertEqual(bench.layout(source), "hwc8")
            self.assertEqual(bench.layout(output), "chw")
            report.write_text(json.dumps({"I/O Tensors": [
                tensor("x", "Input", "(kHWC16)"), tensor("y", "Output", "(kLINEAR)")]}))
            with self.assertRaises(RuntimeError):
                bench.bindings(report)

    def test_mask_error_is_not_diluted_by_other_roles(self):
        oracle = np.ones((1, 52, 1, 1), dtype=np.float32)
        actual = oracle.copy()
        actual[:, 16:20] += 0.01
        got = bench.metrics(actual, oracle, ((0, 16), (16, 20), (20, 52)))
        self.assertAlmostEqual(got["min_psnr_db"], 40.0, places=3)
        self.assertEqual(len(got["psnr_per_role_db"]), 3)

    def test_real_case_uses_exact_nchw_values_and_checks_size(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.f16"
            np.array([1, 2], dtype="<f2").tofile(source)
            cases = list(bench.case_inputs((1, 1, 1, 2), [source]))
            self.assertEqual(len(cases), 2)  # une mire et une vraie entrée
            np.testing.assert_array_equal(cases[1].ravel(), [1, 2])
            with self.assertRaises(ValueError):
                list(bench.case_inputs((1, 1, 1, 3), [source]))

    def test_capture_model_exposes_only_requested_block_input_in_fp32(self):
        import prepare_rife_block_inputs as capture
        import onnxruntime as ort

        x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 1, 1, 2])
        z = helper.make_tensor_value_info("z", TensorProto.FLOAT16, [1, 1, 1, 2])
        model = helper.make_model(helper.make_graph([
            helper.make_node("Identity", ["x"], ["middle"]), helper.make_node("Neg", ["middle"], ["z"])],
            "test", [x], [z]), opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
        captured = capture.capture_model(model, {"middle": [1, 1, 1, 2]})
        sess = ort.InferenceSession(captured.SerializeToString(), providers=["CPUExecutionProvider"])
        self.assertEqual([o.name for o in sess.get_outputs()], ["middle"])
        exact = np.array([[[[1, -2]]]], dtype=np.float32)
        np.testing.assert_array_equal(sess.run(None, {"x": exact})[0], exact)
        self.assertEqual(model.graph.output[0].name, "z")

    def test_hwc8_uses_independent_validation_not_broken_builtin_filter(self):
        args = SimpleNamespace(output_layout="hwc8", input_name="x", output_name="y", min_psnr=50)
        flags, proof = bench.filter_flags(args, [{"input": Path("first.f16")}, {"input": Path("real.f16")}])
        self.assertEqual(flags, ["--loadInputs=x:real.f16"])
        self.assertFalse(proof["internal_filter"])

    def test_qualified_hwc8_filter_consumes_logical_reference(self):
        args = SimpleNamespace(output_layout="hwc8", input_name="x", output_name="y", min_psnr=50,
                               layout_aware_filter=Path("proof.json"))
        pairs = [{"input": Path(f"in{i}"), "ref_half": Path(f"out{i}"), "rounded_max": .02} for i in range(2)]
        flags, proof = bench.filter_flags(args, pairs)
        self.assertTrue(proof["internal_filter"])
        self.assertEqual(bench.reference_layout(args), "chw")
        self.assertIn("--loadRefOutputs=y:out1", flags)

    def test_layout_filter_requires_proof_for_same_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            binary, proof = root / "trtexec", root / "proof.json"
            binary.write_bytes(b"abc")
            proof.write_text(json.dumps({"trtexec_sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                                         "results": {"hwc8": [{"case": "exact", "actual_pass": True},
                                                              {"case": "last-pixel", "actual_pass": False}]}}))
            bench.require_layout_filter_proof(binary, proof)
            binary.write_bytes(b"different")
            with self.assertRaises(RuntimeError):
                bench.require_layout_filter_proof(binary, proof)

    def test_linear_still_uses_two_reference_pairs(self):
        args = SimpleNamespace(output_layout="chw", input_name="x", output_name="y", min_psnr=45)
        pairs = [{"input": Path(f"in{i}"), "ref_half": Path(f"out{i}"), "rounded_max": .02} for i in range(2)]
        flags, proof = bench.filter_flags(args, pairs)
        self.assertIn("--refPair=1", flags)
        self.assertIn("--loadRefOutputs=y:out0", flags)
        self.assertTrue(proof["internal_filter"])
        self.assertAlmostEqual(proof["threshold"], .022)

    def test_recovery_only_considers_existing_saved_engines(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            records = [{"iter": 0, "crash": True}, {"iter": 1, "crash": True},
                       {"iter": 2, "crash": False, "gpu_time": 1.0}]
            (path / "tuned.plan.iter0").write_bytes(b"saved")
            (path / "tuned.plan.iter2").write_bytes(b"saved")
            self.assertEqual([r["iter"] for r in bench.saved_routes(path, records)], [0, 2])


if __name__ == "__main__":
    unittest.main()
