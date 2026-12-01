import unittest

import numpy as np

import gmflow_mask_probe as g


class MetricMaskProbeTest(unittest.TestCase):
    def test_grid_sample_integer_shift_and_zero_border(self):
        source = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        flow = np.zeros_like(source)
        flow[0] = 1
        expected = np.zeros_like(source)
        expected[:, :, :-1] = source[:, :, 1:]
        for normalized in (True, False):
            got = g.grid_sample(flow, source, normalized=normalized)
            np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0)

    def test_grid_sample_half_pixel_zero_padding(self):
        source = np.ones((2, 3, 4), np.float32)
        flow = np.zeros_like(source)
        flow[0] = .5
        got = g.grid_sample(flow, source, normalized=False)
        np.testing.assert_array_equal(got[:, :, :-1], 1)
        np.testing.assert_array_equal(got[:, :, -1], .5)

    def test_forward_backward_zero_flow_is_consistent(self):
        flow = np.zeros((2, 3, 4), np.float32)
        margin, mask = g.margins(flow, flow)
        np.testing.assert_array_equal(margin, -.5)
        self.assertFalse(mask.any())
        self.assertEqual(g.ALPHA, .01000213623046875)

    def test_flip_attribution_includes_cancellation(self):
        oracle = np.array([False, False, False, True])
        cpu = np.array([True, False, True, True])
        gpu = np.array([True, True, False, True])
        row = g.attribution(oracle, cpu, gpu, np.array([.2, -.3, .4, .5]))
        self.assertEqual(row['total_flips'], 2)
        self.assertEqual(row['upstream_only'], 1)
        self.assertEqual(row['downstream_only'], 1)
        self.assertEqual(row['both_cancel'], 1)
        self.assertEqual(row['oracle_margin_on_flips']['max'], .3)

    def test_raw_binding_names_include_true_dtype_and_dimensions(self):
        self.assertEqual(g.raw_tap_filename('/metricnet/Greater_output_0', 'output', 'mask0'),
                         '_metricnet_Greater_output_0.output.1.576.960.bool.raw')
        self.assertEqual(g.raw_tap_filename('/Div_1_output_0', 'input', 'flow0'),
                         '_Div_1_output_0.input.1.2.576.960.fp32.raw')
        self.assertEqual(g.tap_shape('grid0'), (1, 576, 960, 2))


if __name__ == '__main__':
    unittest.main()
