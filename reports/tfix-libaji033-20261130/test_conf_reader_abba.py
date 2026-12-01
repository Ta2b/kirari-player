"""Contrôles CPU du pilote A/B ; aucun lecteur, profilage ni GPU lancé."""
from pathlib import Path
from unittest import TestCase, main, mock

import run_conf_reader_abba as bench


class ReaderABBA(TestCase):
    def test_archived_warm_run_and_setting_reuse(self):
        warm = bench.load(bench.SEED / 'warm.result.json')
        v = bench.assess(bench.SEED / 'warm', warm['cache_before'], warm, 45)
        self.assertEqual(v['window_ms']['n'], 1091)
        self.assertIsNone(v['window_ms']['p99'])
        self.assertEqual(v['screen']['feedback'], 7063)
        self.assertEqual(len(v['plans']), 11)
        argv = bench.load(bench.SEED / 'warm.command.json')['argv']
        both = [bench.reader_argv(argv, bench.STAGES[a], Path('/test/data'), Path('/test/result'), 45) for a in 'AB']
        self.assertEqual(both[0][1:], both[1][1:])
        self.assertIn('--trt-cache-only', both[1])
        self.assertIn('--start=220', both[1])
        self.assertIn('--stats=/test/result.tsv', both[1])

    def test_compare_equal_pts_and_reject_thermal_drift(self):
        def row(arm, pts, temp):
            screen = dict.fromkeys(('visible_fps', 'visible_p50_ms', 'visible_p95_ms', 'visible_p99_ms',
                                    'dropped', 'missing'), 1)
            return dict(arm=arm, screen=dict(screen, confirmed_pts=pts), window_ms={'p50': 1.0, 'p95': 2.0},
                        thermal={'temperature_c': temp, 'graphics_mhz': 2400, 'power_w': 150,
                                 'memory_mhz': 10000, 'vram_mib': 4000})
        equal = [row(a, list(range(100)), 60) for a in 'ABBA']
        self.assertTrue(bench.summarize(equal)[0]['confirmed_pts_identical'])
        self.assertTrue(bench.summarize(equal)[0]['comparable'])
        equal[1]['thermal']['temperature_c'] = 70
        self.assertFalse(bench.summarize(equal)[0]['comparable'])
        unequal = [row(a, list(range(100)) if a == 'A' else list(range(20, 120)), 60) for a in 'BAAB']
        self.assertFalse(bench.summarize(unequal)[0]['comparable'])

    def test_trace_candidate_anchor_keeps_actual_kernel_name(self):
        name = 'kirari::cuda::conf_kernel_separable(TfixShape)'
        actual_anchor = bench.nodes.anchor

        def analyze(path):
            self.assertEqual(path, Path('nsys-02-B.sqlite'))
            self.assertEqual(bench.nodes.anchor(name), 'conf_kernel')
            return {'windows_complete': 100, 'windows_incomplete': 0, 'streams_per_window': [1], 'node_counts': [53],
                    'stages': {'conf_prepare': {'kernels': [{'name': name}]}}}

        with mock.patch.object(bench.nodes, 'analyze', side_effect=analyze):
            self.assertEqual(bench.parse_trace(Path('nsys-02-B'))['windows_complete'], 100)
        self.assertIs(bench.nodes.anchor, actual_anchor)


if __name__ == '__main__':
    main(verbosity=2)
