import unittest
import json
from pathlib import Path
import tempfile

from run import (graphics_diagnostic_counters, idle_counters, ifnet_builder_args, inspect_files, second_fixture, REFERENCE113_SHA, sha,
                 SECOND_FIRST, SECOND_PTS, SECOND_SOURCE_SHA, SECOND_FRAME_SHAS)


class IdleCounters(unittest.TestCase):
    def test_idle_with_compositor(self):
        self.assertTrue(idle_counters('# header\n0 14 G 3 0 - - nom\n0 15 C+G - - - - nom', '8, 0, 0'))

    def test_video_and_other_compute_refused(self):
        self.assertFalse(idle_counters('0 15 C+G - - - 2 nom', '8, 0, 0'))
        self.assertFalse(idle_counters('0 15 C+G 11 - - - nom', '8, 0, 0'))
        self.assertFalse(idle_counters('0 15 C+G 8 - - - nom', '8, 4, 0'))
        self.assertFalse(idle_counters('0 15 C+G 8 - - - nom', '39, 0, 0'))

    def test_unknown_or_missing_telemetry_refused(self):
        self.assertFalse(idle_counters('# header', '0, 0, 0'))
        self.assertFalse(idle_counters('0 15 C+G ? - - - nom', '8, 0, 0'))
        self.assertFalse(idle_counters('0 15 C+G 3 - - - nom', '8, N/A, 0'))

    def test_graphics_diagnostic_is_distinct_and_conservative(self):
        desktop = '0 15 C+G 28 8 - - - - kwin_wayland\n0 18 G 4 1 - - - - Codex --change-'
        self.assertFalse(idle_counters(desktop, '30, 0, 0'))
        self.assertEqual(graphics_diagnostic_counters(desktop, '30, 0, 0')['graphics_peak_sm_pct'], 28)
        self.assertIsNone(graphics_diagnostic_counters(desktop, '46, 0, 0'))
        self.assertIsNone(graphics_diagnostic_counters(desktop, '30, 1, 0'))
        self.assertIsNone(graphics_diagnostic_counters(desktop + '\n0 19 C 1 0 - - - - unknown', '30, 0, 0'))
        self.assertIsNone(graphics_diagnostic_counters(desktop.replace('kwin_wayland', 'unknown'), '30, 0, 0'))
        self.assertIsNone(graphics_diagnostic_counters('# header', '30, 0, 0'))

    def test_trt115_layout_not_weak_typing_grammar(self):
        args = ifnet_builder_args(Path('ifnet.onnx'), Path('ifnet.engine'), Path('layers.json'))
        self.assertIn('--inputIOFormats=chw,chw,chw', args)
        self.assertIn('--outputIOFormats=chw', args)
        self.assertIn('--noCompilationCache', args)
        self.assertFalse(any('fp16:chw' in str(arg) for arg in args))

    def test_inspector_resolves_only_explicit_builder_unknown(self):
        unknown = 'Format not available due to dynamic shapes'
        with tempfile.TemporaryDirectory() as directory:
            a, b = (Path(directory) / name for name in ('a.json', 'b.json'))
            def report(fmt, tactic='1', shape=1):
                return {'Layers': [{'Name': 'ifnet/a', 'LayerType': 'Convolution', 'TacticValue': tactic,
                                    'Inputs': [{'Name': 'x', 'Dimensions': [shape], 'Datatype': 'Half', 'Format': fmt}]}],
                        'I/O Tensors': [], 'Engine Metadata': {}}
            a.write_text(json.dumps(report(unknown)))
            b.write_text(json.dumps(report('Linear')))
            self.assertEqual(inspect_files(a, b)['builder_unknown_formats_resolved_by_context'], 1)
            for value in (report(unknown), report('Linear', '2'), report('Linear', shape=2)):
                b.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    inspect_files(a, b)
            a.write_text(json.dumps(report('Linear')))
            b.write_text(json.dumps(report('NHWC8')))
            with self.assertRaisesRegex(ValueError, 'format réel divergent'):
                inspect_files(a, b)

    def test_reference_manifest_uses_file_sha_not_cache_key(self):
        with tempfile.TemporaryDirectory(prefix='kirari-reference-meta-') as directory:
            d = Path(directory)
            (d / 'images').mkdir()
            (d / 'oracle').mkdir()
            src = d / 'images/inputs.json'
            src.write_text(json.dumps({'first': SECOND_FIRST, 'source_sha256': SECOND_SOURCE_SHA,
                                       'frames': [{'pts': p, 'sha256': s} for p, s in zip(SECOND_PTS, SECOND_FRAME_SHAS)]}))
            ref = d / 'oracle/oracle.json'
            ref.write_text('{}')
            record = {'reference113': REFERENCE113_SHA, 'source_receipt_sha256': sha(src),
                      'oracle_receipt_sha256': sha(ref), 'output_sha256': 'unused'}
            target = d / 'reference113.json'
            target.write_text(json.dumps(record))
            self.assertEqual(second_fixture(d)[3], 'unused')
            record['reference113'] = 'ecc934ab9fe847ecc2d89740bcbc1cb238a4e856d2772485258406d199a06c0a'
            target.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'seconde paire non attestée'):
                second_fixture(d)


if __name__ == '__main__':
    unittest.main()
