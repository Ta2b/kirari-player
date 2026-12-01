"""Fixtures minuscules synthétiques : ne lance ni nvidia-smi, ni lecteur, ni modèle."""

import argparse
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nvidia_portable_evidence as audit


GPU = 'NVIDIA GeForce RTX 3060'
UUID = 'GPU-12345678-1234-5678-9abc-123456789abc'
TRT = '&&&& RUNNING TensorRT.trtexec [TensorRT v110300] [b99] # trtexec --help\n'
LOADED = f'TensorRT 110300 sur {GPU} (sm 8.6), 4 voies de calcul\n'
NOW = 1_000_000


def stats(path, level='timing', start=220_000_000, feedback=True):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(('fresh', 'pts_us', 'present_id', 'feedback_id', 'visible_us', 'level'))
        # Retour d'une soumission antérieure ; dernier retour sur une ligne non neuve.
        for i in range(3):
            writer.writerow((1, start + 6000*i, i+1, i if feedback else 0,
                             NOW + 6000*(i-1) if i and feedback else 0, level))
        writer.writerow((0, start+12000, 4, 3 if feedback else 0, NOW+12000 if feedback else 0, level))


def mocked_run(argv):
    if argv[0] == 'nvidia-smi':
        output = f'0, {GPU}, {UUID}, 00000000:01:00.0, 8.6, 620.70, 12288\n' if '-q' not in argv else 'Driver version 620.70\n'
    elif argv[0] == 'nvcc':
        output = 'Cuda compilation tools, release 13.0\n'
    elif argv[0] == 'git':
        output = 'a'*40+'\n' if argv[1] == 'rev-parse' else ''
    elif argv[-1] == '--version':
        output = 'kirari 0.13.0\n'
    else:
        output = TRT
    return {'argv': argv, 'returncode': 0, 'stdout': output, 'stderr': ''}


class PortableEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def put(self, name, text):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8')
        return p

    def make_inventory(self, sm=86, os='linux'):
        files = []
        for role in (*audit.ARTIFACTS, 'model.span-balanced'):
            p = self.put(f'files/{role}', f'{role}\n')
            files.append(f'{role}={p}')
        self.put('files/cmake-cache', '\n'.join(('CMAKE_BUILD_TYPE:STRING=Release', 'KIRARI_WITH_CUDA:BOOL=ON',
                                                 'KIRARI_DEV_BACKEND_PATHS:BOOL=OFF',
                                                 'KIRARI_CUDA_ARCHITECTURES:STRING=86-real',
                                                 f'CUDA_cudart_static_LIBRARY:FILEPATH={self.root / "files/cuda-runtime"}'))+'\n')
        args = argparse.Namespace(os=os, sm=sm, gpu_index=0, scope=['span-balanced'], file=files,
                                  out=self.root/'inventory.json')
        with patch.object(audit, 'run', side_effect=mocked_run), patch.object(audit.platform, 'system', return_value='Linux'), patch.object(audit.platform, 'release', return_value='6.12.0'), redirect_stdout(io.StringIO()):
            result = audit.inventory(args)
        return result, json.loads(args.out.read_text())

    def make_bundle(self, level='timing', native_os='linux'):
        result, inv = self.make_inventory()
        self.assertEqual(result, 0)
        if native_os != 'linux':
            inv['target']['os'] = native_os
            inv['facts']['system'] = native_os
            self.put('inventory.json', json.dumps(inv))
        roles = {}
        def proof(role, name, text):
            self.put(name, text)
            roles.setdefault(role, []).append(name)

        proof('hardware.junit', 'junit.xml', '<testsuite><testcase name="gpu-case"/></testsuite>')
        proof('runtime.loaded', 'runtime.log', LOADED)
        receipt = dict(cuda_runtime=13000, cuda_driver=13000, trt_version=110300, trt_build=99, headers_build=99,
                       library_sha256=inv['artifacts']['nvinfer']['sha256'],
                       cudart_sha256=inv['artifacts']['cuda-runtime']['sha256'], provenance='fixture synthétique')
        proof('runtime.versions', 'versions.json', json.dumps(receipt))
        for role in ('display.mode', 'chain.abba', 'chain.lossless-export', 'chain.telemetry', 'interop.sanitizer',
                     'quality.span-balanced.oracle', 'quality.span-balanced.inspector',
                     'quality.span-balanced.abba'):
            proof(role, f'{role}.txt', 'fixture synthétique\n')
        proof('cache.manifest', 'signed/plans.toml', 'version = 1\ntag = "v0.13.0"\n[[plan]]\n'
              f'name = "kirari-prebuilt-v1-{"a"*64}.engine"\nsize = 4\nsha256 = "{"c"*64}"\n')
        proof('cache.manifest', 'signed/plans.toml.sig', 'd'*128+'\n')
        marks = {'local-build': 'plan portable : key = local\nconstruction de aji-v3-xyz',
                 'signed-cold': 'plan préconstruit kirari-prebuilt-v1-'+'a'*64+'.engine validé',
                 'warm': 'moteur en cache aji-v3-', 'absent': 'plan TensorRT absent ou invalide',
                 'altered-plan': 'SHA-256 du plan préconstruit faux',
                 'bad-signature': 'signature du manifeste des plans absente ou fausse',
                 'revoked': 'signature du manifeste des plans absente ou fausse',
                 'wrong-class': 'plan TensorRT absent ou invalide', 'wrong-os': 'plan TensorRT absent ou invalide',
                 'vulkan-recovery': 'backend vulkan', 'seek-profile': 'seek et profil'}
        for case in audit.CACHE_CASES:
            role = f'cache.{case}'
            extra = '\nSPAN : refusé, lecture sans lui' if case in ('absent', 'altered-plan', 'bad-signature', 'revoked', 'wrong-class', 'wrong-os') else ''
            proof(role, f'cache/{case}.log', LOADED + marks[case] + '\nconstructeur désactivé' + extra)
            path = self.root / f'cache/{case}.tsv'
            stats(path, level='open')
            roles[role].append(path.relative_to(self.root).as_posix())
            plans = {'aji-v3-'+'b'*64+'.engine': 'c'*64}
            after = plans if case in ('local-build', 'signed-cold', 'warm', 'seek-profile') else {}
            before = plans if case in ('warm', 'seek-profile') else {}
            receipt = dict(case=case, completed=True, builder_invocations=1 if case == 'local-build' else 0,
                           before=before, after=after)
            if case == 'wrong-class':
                receipt['plan_class'] = dict(name='Autre GPU', sm=89, os=native_os)
            if case == 'wrong-os':
                receipt['plan_class'] = dict(name=GPU, sm=86, os='windows' if native_os == 'linux' else 'linux')
            proof(role, f'cache/{case}.receipt.json', json.dumps(receipt))

        for i in range(12):
            text = LOADED+f'présentation : niveau {level}, 3 présentées, 3 revenues\n'
            proof('presentation.log', f'passes/pass{i:02d}.log', text)
            path = self.root / f'passes/pass{i:02d}.tsv'
            stats(path, level)
            roles.setdefault('presentation.stats', []).append(path.relative_to(self.root).as_posix())
            if level == 'wayland':
                proof('presentation.screen', f'passes/pass{i:02d}.screen.tsv',
                      f'seq\tpresented_us\n1\t{NOW}\n2\t{NOW+6000}\n3\t{NOW+12000}\n')
        return roles

    def seal(self, roles):
        args = argparse.Namespace(bundle=self.root,
                                  proof=[f'{role}={p}' for role, paths in roles.items() for p in paths])
        self.assertEqual(audit.seal(args), 0)

    def check(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = audit.check(argparse.Namespace(bundle=self.root, out=None))
        return code, json.loads(out.getvalue())

    def test_inventory_requires_actual_sm_and_os_from_probe(self):
        code, result = self.make_inventory(sm=120, os='windows')
        self.assertEqual(code, 1)
        self.assertTrue(any('SM' in p for p in result['problems']))
        self.assertTrue(any('OS natif' in p for p in result['problems']))

    def test_inventory_accepts_annotated_release_fixture(self):
        code, result = self.make_inventory()
        self.assertEqual(code, 0)
        self.assertEqual(result['gpu']['uuid'], UUID)
        self.assertEqual(result['gpu']['compute_cap'], '8.6')

    def test_timing_feedback_joins_old_submission(self):
        path = self.root/'test.tsv'
        stats(path)
        result = audit.presentation(path)
        self.assertEqual(result['confirmed_pts_us'], [220_000_000, 220_006_000, 220_012_000])
        self.assertEqual(result['dated_interval_p95_ms'], 6.)
        self.assertEqual(result['coverage'], 1.)

    def test_wait_open_no_dated_metric(self):
        for level, count in [('wait', 3), ('open', 0)]:
            with self.subTest(level=level):
                path = self.root / f'{level}.tsv'
                stats(path, level)
                result = audit.presentation(path)
                self.assertFalse(result['dated'])
                self.assertEqual(result['confirmed_ids'], count)
                self.assertIsNone(result['dated_image_rate'])
                self.assertIsNone(result['dated_interval_p99_ms'])

    def test_wayland_needs_sidecar_and_deduplicates_equal_time(self):
        path = self.root/'test.tsv'
        stats(path, 'wayland')
        with self.assertRaises(ValueError):
            audit.presentation(path)
        screen = self.put('test.screen.tsv', f'seq\tpresented_us\n1\t{NOW}\n2\t{NOW}\n3\t{NOW+6000}\n')
        result = audit.presentation(path, screen)
        self.assertEqual(result['confirmed_ids'], 3)
        self.assertEqual(result['confirmed_distinct'], 2)
        self.assertEqual(result['confirmed_pts_us'], [220_006_000, 220_012_000])

    def test_complete_bundle_never_claims_quality_qualified(self):
        self.seal(self.make_bundle())
        code, report = self.check()
        self.assertEqual(code, 0, report['problems'])
        self.assertFalse(report['qualified'])
        self.assertEqual(report['status'], 'preuves-indexees-a-relire')
        self.assertIn('gmfss', report['unqualified_models'])

    def test_sha_mismatch_and_missing_role_fail(self):
        roles = self.make_bundle()
        del roles['quality.span-balanced.oracle']
        self.seal(roles)
        self.put('chain.abba.txt', 'changed')
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('empreinte/taille' in p for p in report['problems']))
        self.assertIn('preuve absente : quality.span-balanced.oracle', report['problems'])

    def test_junit_all_skipped(self):
        roles = self.make_bundle()
        self.put('junit.xml', '<testsuite><testcase name="skip"><skipped/></testcase></testsuite>')
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('tous les tests sautés' in p for p in report['problems']))

    def test_junit_failed(self):
        roles = self.make_bundle()
        self.put('junit.xml', '<testsuite><testcase name="bad"><failure/></testcase></testsuite>')
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('échec JUnit' in p for p in report['problems']))

    def test_cache_refusal_without_recovery_and_unsigned_false_marker_fail(self):
        roles = self.make_bundle()
        self.put('cache/absent.log', LOADED+'plan TensorRT absent ou invalide\nconstructeur désactivé\n')
        self.put('cache/signed-cold.log', LOADED+'plan préconstruit refusé; autre validé\nconstructeur désactivé\n')
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('cache.absent' in p for p in report['problems']))
        self.assertTrue(any('cache.signed-cold' in p for p in report['problems']))

    def test_negative_cache_needs_playback_datum_and_no_builder(self):
        roles = self.make_bundle()
        roles['cache/revoked'] = roles.pop('cache.revoked')  # wrong role must not count
        roles['cache.absent'] = ['cache/absent.log']
        self.put('cache/bad-signature.log', LOADED+'signature du manifeste des plans absente ou fausse\nconstructeur désactivé\nconstruction de aji-v3-foo\nSPAN : refusé, lecture sans lui')
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('cache.absent' in p for p in report['problems']))
        self.assertTrue(any('cache.bad-signature' in p for p in report['problems']))
        self.assertIn('preuve absente : cache.revoked', report['problems'])

    def test_windows_cannot_claim_wayland_and_per_pass_log_required(self):
        roles = self.make_bundle(level='wayland', native_os='windows')
        roles['presentation.log'].pop()
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('Wayland' in p for p in report['problems']))
        self.assertTrue(any('journal' in p for p in report['problems']))

    def test_runtime_version_type_and_target_sm_rechecked(self):
        roles = self.make_bundle()
        inv = json.loads((self.root/'inventory.json').read_text())
        inv['target']['sm'] = 120
        self.put('inventory.json', json.dumps(inv))
        receipt = json.loads((self.root/'versions.json').read_text())
        receipt['cuda_driver'] = True
        self.put('versions.json', json.dumps(receipt))
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('SM' in p for p in report['problems']))
        self.assertTrue(any('cuda_driver inconnu' in p for p in report['problems']))

    def test_cache_missing_receipt_or_negative_plan_adopted_fail(self):
        roles = self.make_bundle()
        roles['cache/wrong-os'] = roles.pop('cache.wrong-os')
        roles['cache.wrong-class'].remove('cache/wrong-class.receipt.json')
        receipt = json.loads((self.root/'cache/altered-plan.receipt.json').read_text())
        receipt['after'] = {'aji-v3-'+'b'*64+'.engine': 'c'*64}
        self.put('cache/altered-plan.receipt.json', json.dumps(receipt))
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('cache.altered-plan' in p for p in report['problems']))
        self.assertTrue(any('cache.wrong-class' in p for p in report['problems']))

    def test_formal_abba_requires_group_passes(self):
        roles = self.make_bundle()
        roles['presentation.stats'] = roles['presentation.stats'][:1]
        roles['presentation.log'] = roles['presentation.log'][:1]
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('ABBA' in p for p in report['problems']))

    def test_pts_overlap_is_actual_feedback_not_submission_start_assumption(self):
        roles = self.make_bundle()
        stats(self.root/'passes/pass11.tsv', start=220_600_000)
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('PTS confirmés non comparables' in p for p in report['problems']))

    def test_invalid_gpu_identity_and_outside_proof(self):
        for gpu in ({}, {'name': GPU, 'uuid': 'GPU-faux', 'driver': '620.70', 'vram_mib': '12288', 'compute_cap': '8.6'}):
            self.assertFalse(audit.gpu_identity_valid(gpu, 86))
        with self.assertRaises(ValueError):
            audit.relative_file(self.root, '../hors-dossier')

    def test_missing_signature_material_fails(self):
        roles = self.make_bundle()
        roles['cache.manifest'].remove('signed/plans.toml.sig')
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('cache.manifest' in p for p in report['problems']))

    def test_wrong_manifest_tag_rejected(self):
        roles = self.make_bundle()
        p = self.root/'signed/plans.toml'
        self.put('signed/plans.toml', p.read_text().replace('v0.13.0', 'v0.12.0'))
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('cache.manifest' in p for p in report['problems']))

    def test_wrong_manifest_plan_hash_rejected(self):
        roles = self.make_bundle()
        p = self.root/'signed/plans.toml'
        self.put('signed/plans.toml', p.read_text().replace('c'*64, 'e'*64))
        self.seal(roles)
        code, report = self.check()
        self.assertEqual(code, 1)
        self.assertTrue(any('plans différents des octets' in p for p in report['problems']))


if __name__ == '__main__':
    unittest.main()
