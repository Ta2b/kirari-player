import unittest

import tvm
from tvm import relax
from tvm.script import ir as I, relax as R

from build_fp32_accum import fp32_accum_convs


@I.ir_module
class Fixture:
    @R.function
    def main(x: R.Tensor((1, 2, 4, 4), "float16"), w: R.Tensor((3, 2, 3, 3), "float16")) -> R.Tensor((1, 3, 2, 2), "float16"):
        with R.dataflow():
            y = R.nn.conv2d(x, w, data_layout="NCHW", kernel_layout="OIHW")
            z = R.nn.relu(y)
            R.output(z)
        return z


class TestPrecision(unittest.TestCase):
    def test_only_convolution_promoted(self):
        mod, count = fp32_accum_convs(Fixture)
        self.assertEqual(count, 1)
        self.assertEqual(str(mod['main'].ret_ty.dtype), 'float16')
        script = mod.script()
        self.assertIn('out_dtype="float32"', script)
        self.assertIn('R.astype(', script)
        self.assertIn('R.nn.relu(', script)
        relax.analysis.well_formed(mod)
        lowered = relax.transform.LegalizeOps()(mod).script()
        self.assertIn('T.Cast("float32"', lowered)


if __name__ == '__main__':
    unittest.main()
