"""Tests CPU légers : refus d'une série partielle et seuil du diagnostic."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import run_conf_reader_nsys as diag


def row(arm, conf):
    screen = dict.fromkeys(('visible_fps', 'visible_p50_ms', 'visible_p95_ms', 'visible_p99_ms',
                            'dropped', 'missing'), 1)
    durations = {'p50_us': conf, 'p95_us': conf + 5, 'p99_us': conf + 10}
    return dict(arm=arm, screen=dict(screen, confirmed_pts=list(range(100))), window_ms={'p50': 1.0, 'p95': 2.0},
                thermal={'temperature_c': 60, 'graphics_mhz': 2400, 'power_w': 150,
                         'memory_mhz': 10000, 'vram_mib': 4000},
                nodes={'node_counts': [53], 'window_span': durations, 'stages': {'conf_prepare': {'span': durations}}})


class NsysOnly(TestCase):
    def test_refuses_unfinished_or_noncomparable_abba(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'rapport ABBA final absent'):
                diag.verified_abba(path)
            diag.bench.save(path / 'identity.json', {'order': diag.bench.ORDER})
            diag.bench.save(path / 'report.json', {'unprofiled_runs': []})
            with self.assertRaisesRegex(ValueError, 'série non profilée incomplète'):
                diag.verified_abba(path)

    def test_gate_requires_both_b_runs_and_keeps_p99(self):
        direct = [{'window_delta_pct': {'p50': -6.0, 'p95': -4.0}}] * 2
        rows = [row(a, ms) for a, ms in zip('ABBA', [100, 94, 94, 100])]
        info = diag.diagnostic_summary(rows, direct)
        self.assertTrue(info['conf_gate_passed'])
        self.assertTrue(info['direct_no_observed_window_regression'])
        self.assertEqual(info['profiled_us']['B']['window_span']['p99_us'], 104)
        rows[2] = row('B', 96)
        self.assertFalse(diag.diagnostic_summary(rows, direct)['conf_gate_passed'])
        rows[2]['nodes']['node_counts'] = [54]
        with self.assertRaisesRegex(ValueError, 'topologie'):
            diag.diagnostic_summary(rows, direct)


if __name__ == '__main__':
    main(verbosity=2)
