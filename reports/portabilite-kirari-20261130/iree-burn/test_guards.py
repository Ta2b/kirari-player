"""Prévol CPU des garde-fous CLI et de l'édition ciblée du target IREE."""
import contextlib
import io
import unittest

from no_mma_iree import remove_mma_capabilities
from prepare_burn import canonical_pci
from qualify_vulkan import arguments, uuid_path


class Guards(unittest.TestCase):
    def test_uuid_compact_and_dashed(self):
        u = "734b8f77-0247-bd1e-82eb-5a94bb031e31"
        self.assertEqual(uuid_path(f"vulkan://{u}"), u)
        self.assertEqual(uuid_path("GPU-" + u.replace("-", "")), u)
        with self.assertRaises(ValueError):
            uuid_path("default")

    def test_default_is_offline(self):
        args = arguments([])
        self.assertFalse(args.execute_vulkan)
        self.assertFalse(args.cpu_abi_test)
        self.assertEqual(args.iterations, 0)

    def test_burn_pci_canonicalizes_nvml_domain(self):
        self.assertEqual(canonical_pci("00000000:07:00.0"), "0000:07:00.0")
        with self.assertRaises(ValueError):
            canonical_pci("default")

    def test_gpu_requires_explicit_uuid_and_name(self):
        for args in (["--execute-vulkan"], ["--device", "vulkan://default"],
                     ["--execute-vulkan", "--device", "vulkan://default", "--expect-device-name", "GPU"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(args)

    def test_timing_requires_complete_finite_activation_gate(self):
        for args in (["--cpu-abi-test", "--iterations", "1"],
                     ["--cpu-abi-test", "--iterations", "1", "--max-abs", "nan", "--p99-abs", "1", "--rms", "1"],
                     ["--cpu-abi-test", "--iterations", "101", "--max-abs", "1", "--p99-abs", "1", "--rms", "1"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(args)

    def test_only_wgp_mma_list_changed(self):
        source = (b'#iree_gpu.target<arch = "sm_89", features = "spirv:v1.6,cap:Shader", '
                  b'wgp = <compute = fp64|fp32|fp16|int32, storage = b32|b16, '
                  b'mma = [<NV_WMMA_F32_16x16x16_F16>], subgroup_size_choices = [32]>>\n'
                  b'func.func @p(%a: tensor<4xf16>) -> tensor<4xf16>')
        out, count, old = remove_mma_capabilities(source)
        self.assertEqual(count, 1)
        self.assertEqual(out, source.replace(old[0].encode(), b"mma = []"))
        with self.assertRaises(ValueError):
            remove_mma_capabilities(source + b"\nother mma = [<SOMETHING>]")


if __name__ == "__main__":
    unittest.main()
