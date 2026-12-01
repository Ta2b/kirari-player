import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from probe import check_output, lift_model, parse_mnn_dispatch, prior_diagnostic, run_mnn_cpp, run_ncnn_vulkan


class ProbeTest(unittest.TestCase):
    def test_diagnostic_recu_reel_et_incompatibilite(self):
        base = Path(__file__).resolve().parent
        prior = base / "logs/tfix.mnn-vulkan.audit.json"
        r = json.loads(prior.read_text())
        args = SimpleNamespace(diagnostic_receipt=prior, fixture="temporalfix-b2",
            oracle=base / "artifacts/tfix.f32.onnx", model=base / "artifacts/mnn-buffer-source/tfix.mnn",
            device_name="NVIDIA GeForce RTX 4070 Ti", device_index=0, vendor="0x10de",
            precision="fp32", atol=1e-4, rtol=1e-4, command="mnn-vulkan")
        values = (r["input"]["sha256_raw_le"], r["oracle"]["output_sha256_raw_le"],
                  r["original_f16_onnx_sha256"])
        self.assertEqual(prior_diagnostic(args, *values), r)
        with self.assertRaises(ValueError):
            prior_diagnostic(args, "wrong_input", *values[1:])
        args.device_index = 1
        with self.assertRaises(ValueError):
            prior_diagnostic(args, *values)

    def test_levee_exacte_et_non_mutante(self):
        a = np.array([0.1, -0.2, 0.6], dtype=np.float16)
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Add", ["X", "A"], ["Y"])], "test",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT16, [3])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [3])],
                [numpy_helper.from_array(a, name="A")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        before = model.SerializeToString()
        lifted = lift_model(model)
        self.assertEqual(model.SerializeToString(), before)
        self.assertEqual(lifted.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        np.testing.assert_array_equal(numpy_helper.to_array(lifted.graph.initializer[0]), a.astype("f4"))
        onnx.checker.check_model(lifted)

    def test_verdict_bloque_mauvaise_forme_nan_et_inexactitude(self):
        sample = np.ones((1, 2, 3, 4), dtype="f4")
        self.assertTrue(check_output(sample, sample, 1e-4, 1e-4)["pass"])
        self.assertFalse(check_output(sample[0], sample, 1e-4, 1e-4)["pass"])
        self.assertFalse(check_output(sample * np.nan, sample, 1e-4, 1e-4)["pass"])
        self.assertFalse(check_output(sample + 0.01, sample, 1e-4, 1e-4)["pass"])

    def test_recu_vulkan_refuse_repli_et_transfert_incorrect(self):
        half = np.zeros((1, 2, 3, 4), dtype="<f2")
        shape = (1, 3, 4, 5)
        path = Path(__file__).resolve()
        args = SimpleNamespace(require_gpu=True, runner=path, device_index=2, vendor="0x10de", precision="fp32",
                               device_name="GPU test", model=path, weights=path, timeout=3)
        receipt = {
            "cpu_fallback": False, "precision": "fp32", "device_index": 2, "device": "GPU test",
            "vendor": 0x10DE, "explicit_h2d_count": 1, "explicit_d2h_count": 1,
            "logical_h2d_bytes": half.size * 4, "logical_d2h_bytes": 3 * 4 * 5 * 4,
            "fp16_packed": False, "fp16_storage": False, "fp16_arithmetic": False,
            "device_input_bits": 32, "device_output_bits": 32,
            "host_input_fp16_bytes": half.size * 2, "host_output_fp32_bytes": 3 * 4 * 5 * 4,
            "service_ms_host_excluding_explicit_io": [],
        }
        output = np.zeros(shape, dtype="<f4").tobytes()
        def simulated_process(value):
            return SimpleNamespace(returncode=0, stdout=output,
                                   stderr=("KIRARI_NCNN_RESULT " + json.dumps(value)).encode())
        with patch("probe.subprocess.run", return_value=simulated_process(receipt)):
            value, _ = run_ncnn_vulkan(args, half, shape, 0)
            self.assertEqual(value.shape, shape)
        with patch("probe.subprocess.run", return_value=simulated_process(receipt | {"cpu_fallback": True})):
            with self.assertRaises(RuntimeError):
                run_ncnn_vulkan(args, half, shape, 0)
        with patch("probe.subprocess.run", return_value=simulated_process(receipt | {"explicit_d2h_count": 2})):
            with self.assertRaises(RuntimeError):
                run_ncnn_vulkan(args, half, shape, 0)

    def test_recu_mnn_cpu_refuse_faux_backend_ou_sortie(self):
        half = np.zeros((1, 2, 3, 4), dtype="<f2")
        shape = (1, 3, 4, 5)
        path = Path(__file__).resolve()
        args = SimpleNamespace(runner=path, model=path, weights=None, timeout=3, winograd_level=3)
        receipt = {"backend": "CPU", "main_forward_type": 0, "winograd_hint": 3, "output_bytes": 240}
        output = np.zeros(shape, dtype="<f4").tobytes()
        def simulated_process(value, data=output):
            return SimpleNamespace(returncode=0, stdout=data,
                                   stderr=("KIRARI_MNN_RESULT " + json.dumps(value)).encode())
        with patch("probe.subprocess.run", return_value=simulated_process(receipt)):
            value, _ = run_mnn_cpp(args, half, shape)
            self.assertEqual(value.shape, shape)
        with patch("probe.subprocess.run", return_value=simulated_process(receipt | {"main_forward_type": 7})):
            with self.assertRaises(RuntimeError):
                run_mnn_cpp(args, half, shape)
        with patch("probe.subprocess.run", return_value=simulated_process(receipt, b"")):
            with self.assertRaises(RuntimeError):
                run_mnn_cpp(args, half, shape)

    def test_audit_mnn_vulkan_refuse_cpu_copie_et_trace_incomplete(self):
        line = "KIRARI_MNN_COMMAND op=12 backend=7 copy=0 non_vk_inputs=0 host_constants=1 non_vk_outputs=0"
        trace = "\n".join([
            "KIRARI_MNN_EXPLICIT_RUN_BEGIN", "KIRARI_MNN_DISPATCH_BEGIN",
            line, line.replace("op=12", "op=17"), "KIRARI_MNN_DISPATCH_END count=2",
            "KIRARI_MNN_EXPLICIT_RUN_END",
        ])
        receipt = parse_mnn_dispatch(trace)
        self.assertFalse(receipt["cpu_fallback"])
        self.assertEqual(receipt["gpu_dispatch_commands"], 2)
        self.assertEqual(receipt["host_constant_inputs_at_dispatch"], 2)
        for invalid in (trace.replace("backend=7", "backend=0", 1),
                        trace.replace("copy=0", "copy=1", 1),
                        trace.replace("non_vk_inputs=0", "non_vk_inputs=1", 1),
                        trace.replace("count=2", "count=1"),
                        trace.replace("KIRARI_MNN_DISPATCH_BEGIN", ""),
                        trace + "\nKIRARI_MNN_REJECT implicit_input_copy"):
            with self.assertRaises(RuntimeError):
                parse_mnn_dispatch(invalid)


if __name__ == "__main__":
    unittest.main()
