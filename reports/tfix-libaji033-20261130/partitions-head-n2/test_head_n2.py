import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import head_n2 as head


def result(case):
    return {'case': case, 'eligible': True,
            'series_parallel_bit_exact': {'baseline': True, 'partition': True},
            'modes': {lane: {'eligible': True, 'candidate_vs_baseline_words': {
                'bit_identical': True, 'changed_words': 0, 'count': 777600}}
                for lane in ('serial', 'parallel')}}


class HeadN2Test(unittest.TestCase):
    def test_campaign_refuses_wrong_input_or_output_before_gpu(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(head.d, 'verify_runtime') as runtime:
            with self.assertRaises(RuntimeError):
                head.run(Path(temp), Path(temp) / 'outside')
            runtime.assert_not_called()

    def test_campaign_only_builds_head_n6_n2_and_never_times(self):
        models = {'original': {'sha256': '6'}, '2': {'sha256': '2'}}
        rows = [{'case': name} for name in head.CASES]
        with tempfile.TemporaryDirectory() as temp, patch.multiple(
                head.d, CAMPAIGN=Path(temp), assert_lock=lambda: None, guard=lambda _: None,
                verify_runtime=lambda: {}, telemetry=lambda: 'gpu'), patch.object(
                head, 'preflight', return_value=(models, rows, {})), patch.object(
                head.d, 'build_plan', return_value={}) as build, patch.object(
                head.d, 'parity_case', side_effect=lambda _, _r, _n, _p, row: result(row['case'])), patch.object(
                head.d, 'timing_stage') as timing:
            out = Path(temp) / 'head-run'
            head.run(head.CPU, out)
            self.assertEqual([c.args[1:3] for c in build.call_args_list], [('conf', 6), ('conf', 2)])
            self.assertTrue(head.d.read_json(out / 'decision.json')['quality_green'])
            self.assertEqual(head.d.read_json(out / 'decision.json')['timing'], [])
            timing.assert_not_called()

    def test_gate_rejects_missing_duplicate_red_or_inexact_rows(self):
        good = [result(case) for case in head.CASES]
        self.assertTrue(head.exact_matrix(good))
        self.assertFalse(head.exact_matrix(good[:2]))
        self.assertFalse(head.exact_matrix([good[0], good[0], good[2]]))
        for key in ('changed_words', 'count', 'bit_identical'):
            bad = copy.deepcopy(good)
            bad[2]['modes']['parallel']['candidate_vs_baseline_words'][key] = None
            self.assertFalse(head.exact_matrix(bad))
        bad = copy.deepcopy(good)
        bad[0]['eligible'] = False
        self.assertFalse(head.exact_matrix(bad))
        bad = copy.deepcopy(good)
        bad[1]['series_parallel_bit_exact']['partition'] = False
        self.assertFalse(head.exact_matrix(bad))

    def test_real_preflight_is_read_only_and_uses_pinned_campaign(self):
        with patch.object(head.d, 'invoke', side_effect=AssertionError('GPU interdit')):
            _, rows, proof = head.preflight(head.CPU)
        self.assertEqual(tuple(row['case'] for row in rows), head.CASES)
        self.assertTrue(all(x['all_direct_256_aligned'] for x in proof['alignment'].values()))

    def test_manifest_tampering_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'manifest.json'
            path.write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'Empreinte'):
                head.pinned_json(path, head.CPU_SHA)


if __name__ == '__main__':
    unittest.main()
