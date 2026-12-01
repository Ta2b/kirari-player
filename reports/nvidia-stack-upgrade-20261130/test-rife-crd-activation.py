"""Contrôles CPU ; trace synthétique et ancien format en lecture seule, aucun lecteur lancé."""

import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location('pilot', Path(__file__).with_name('run-rife-crd-activation.py'))
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)
WIDE = 'glue_conv_kernelILi4ELi1ELi16ELNS2_3AccE0ELb1ELb1ELb0ELb0ELb{}EEv'
NARROW = 'glue_stagedILi4ELb1ELb1ELi1ELNS2_3AccE0EEv'
D2 = 'glue_stagedILi3ELb1ELb1ELi2ELNS2_3AccE0EEv'


class PilotTest(unittest.TestCase):
    def test_route_types(self):
        self.assertEqual(P.classify(WIDE.format(0), P.GRID), 'wide_stock')
        self.assertEqual(P.classify(WIDE.format(1), P.GRID), 'wide_crd')
        self.assertEqual(P.classify(NARROW, (60, 136, 1)), 'narrow_stock')
        self.assertEqual(P.classify(D2, (30, 68, 1)), 'other_reduction')
        self.assertEqual(P.classify(WIDE.format(1), (60, 136, 1)), 'unknown_d1')
        self.assertEqual(P.classify(None, P.GRID), 'unknown_d1')

    def test_trace_rejects_tuning_and_non_graph_launches_and_requires_anchor(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'trace.sqlite'
            with sqlite3.connect(path) as con:
                con.executescript('''CREATE TABLE StringIds(id INTEGER, value TEXT);
                    CREATE TABLE NVTX_EVENTS(start INTEGER, text TEXT, textId INTEGER);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, graphNodeId INTEGER, correlationId INTEGER,
                        mangledName INTEGER, demangledName INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER);''')
                con.executemany('INSERT INTO StringIds VALUES (?,?)', [(1, 'upscale.produce'), (2, WIDE.format(0)),
                                                                       (3, WIDE.format(1)), (4, D2)])
            with self.assertRaisesRegex(RuntimeError, 'ancre'):
                P.trace_evidence(path)
            with sqlite3.connect(path) as con:
                con.execute('INSERT INTO NVTX_EVENTS VALUES (100, NULL, 1)')
                con.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?)',
                                [(30, 1, 1, 2, 2, *P.GRID), (120, 0, 2, 2, 2, *P.GRID),
                                 (121, 1, None, 2, 2, *P.GRID), (130, 1, 1, 4, 4, 30, 68, 1)] +
                                [(120+n, 5, n, 3, 3, *P.GRID) for n in range(31)])
            result = P.trace_evidence(path)
            self.assertTrue(P.only_route(result, 'wide_crd'))
            self.assertEqual(result['counts']['wide_stock'], 0)
            self.assertEqual(result['counts']['other_reduction'], 1)
            with sqlite3.connect(path) as con:
                con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (130, 5, 5, 2, 2, 30,136,1)')
            self.assertFalse(P.only_route(P.trace_evidence(path), 'wide_crd'))

    def test_log_alone_is_never_activation(self):
        def status(counts, lines):
            return P.candidate_status({'trace': {'counts': counts}, 'crd_log': lines})
        self.assertEqual(status({'wide_crd': 40, 'wide_stock': 0}, [P.PARITY]), 'activation-prouvee')
        self.assertEqual(status({'wide_crd': 0, 'wide_stock': 40}, [P.PARITY]), 'activation-non-prouvee')
        self.assertEqual(status({'wide_crd': 0, 'wide_stock': 40}, ['parité refusée, colle stock conservée']),
                         'stock-conserve')
        self.assertEqual(status({'wide_crd': 40, 'wide_stock': 1}, [P.PARITY]), 'activation-non-prouvee')
        self.assertEqual(status({'wide_crd': 40, 'wide_stock': 0}, [P.PARITY, 'parité refusée']),
                         'activation-non-prouvee')

    def test_fresh_staged_stock_leaves_B_unexecuted(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            locks = [tmp / 'l1', tmp / 'l2']
            for lock in locks:
                lock.touch()
            fresh = {'name': 'fresh.verdict', 'sha256': 'unused', 'staged': 1, 'fused_end': 1}
            no_trace = {'verdict': fresh, 'crd_log': [], 'fresh_native_verdict': True}
            with patch.multiple(P, UP=tmp, LOCKS=locks):
                with patch.object(P, 'audit_space'), patch.object(P, 'guard'), patch.object(P, 'frozen'), \
                        patch.object(P, 'require_local_gpu', return_value='test'), patch.object(P, 'immutable_inputs'), \
                        patch.object(P, 'load'), patch.object(P, 'clone_plans'), patch.object(P, 'verify_plans'), \
                        patch.object(P.subprocess, 'run'), patch.object(P, 'phase', return_value=no_trace) as phase:
                    P.run(tmp / 'out', {'gpu_uuid': 'test', 'plans': {}, 'fixture': {
                        'sha256': 'v', 'span_sha256': 's', 'rife_sha256': 'r'}})
            self.assertEqual(phase.call_count, 1)
            self.assertEqual(phase.call_args.args[-3:], ('A0', '0', False))
            result = json.loads((tmp / 'out/result.json').read_text())
            self.assertEqual(result['status'], 'non-eligible-stock')
            self.assertFalse(result['B_executed'])

    def test_only_plans_and_receipts_are_cloned(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            seed = tmp / 'seed'
            engines = seed / P.CACHE
            engines.mkdir(parents=True)
            key = 'aji-v3-' + 'a' * 64 + '.engine'
            plan = engines / key
            plan.write_bytes(b'fixture')
            receipt = engines / (key + '.sha256')
            receipt.write_text('reçu fixé')
            historical = engines / 'rife-natif-0123456789abcdef.verdict'
            historical.write_text('verdict historique à préserver')
            metas = {key: {'size': plan.stat().st_size, 'mtime_ns': plan.stat().st_mtime_ns,
                           'sha256': P.REF.sha(plan), 'receipt_sha256': P.REF.sha(receipt)}}

            def copy_fixture(argv, **kwargs):
                self.assertIn('--reflink=always', argv)
                self.assertIn('--preserve=mode,timestamps', argv)
                shutil.copy2(argv[-2], argv[-1])

            with patch.object(P, 'SEED', seed), patch.object(P.subprocess, 'run', side_effect=copy_fixture):
                cloned = P.clone_plans(tmp / 'new', metas)
            self.assertEqual({p.name for p in cloned.iterdir()}, {key, receipt.name})
            self.assertEqual(historical.read_text(), 'verdict historique à préserver')

    def test_old_sqlite_demonstrates_parser_not_current_gpu(self):
        src = P.ROOT / 'build/chantier-nvidia'
        a = src / 'rife-crd425-chain-trace-same-recipe-v2/00-A.sqlite'
        b = src / 'rife-crd425-chain-trace-same-recipe-B/00-B.sqlite'
        if not (a.is_file() and b.is_file()):
            self.skipTest('fixtures Nsight historiques non disponibles')
        self.assertTrue(P.only_route(P.trace_evidence(a), 'wide_stock'))
        self.assertTrue(P.only_route(P.trace_evidence(b), 'wide_crd'))


if __name__ == '__main__':
    unittest.main()
