"""Contrats CPU du pilote de qualification, sans lancer le lecteur ni le GPU."""

from argparse import Namespace
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import tempfile
import unittest
import tomllib

from nvidia_prebuilt_e2e import (attested_associations, cache_inventory, cache_values, command_with_output, first_frame, player_command,
                                 portable_associations, replace_define, resume_producer)
from nvidia_prebuilt_reuse import cache_identity, check_route, command, configure, recipe_plan


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_rewrite_output_and_trust_macro(self):
        original = ['c++', '-DKIRARI_UPDATE_PUBKEY="old"', '-o', 'normal.o', '-MF', 'normal.d', '-c', 'updater.cpp']
        output = self.root / 'updater.cpp.o'
        changed = command_with_output(original, output)
        self.assertEqual(replace_define(changed, 'KIRARI_UPDATE_PUBKEY', 'test'), 'old')
        self.assertEqual(changed, ['c++', '-DKIRARI_UPDATE_PUBKEY="test"', '-o', str(output), '-MF',
                                   str(output) + '.d', '-c', 'updater.cpp'])
        self.assertEqual(original[1:6], ['-DKIRARI_UPDATE_PUBKEY="old"', '-o', 'normal.o', '-MF', 'normal.d'])
        with self.assertRaises(ValueError):
            replace_define(changed, 'KIRARI_UPDATE_PUBKEY_BACKUP', '')

    def test_cache_ignores_comments_and_empty_lines(self):
        (self.root / 'CMakeCache.txt').write_text('// comment:STRING=invalid\n\nCMAKE_BUILD_TYPE:STRING=Release\n'
                                                 '#comment\nKIRARI_DEV_BACKEND_PATHS:BOOL=OFF\n', encoding='utf-8')
        self.assertEqual(cache_values(self.root), {'CMAKE_BUILD_TYPE': 'Release', 'KIRARI_DEV_BACKEND_PATHS': 'OFF'})

    def test_portable_log_requires_cache_and_inspector(self):
        cache = self.root / 'engines'
        cache.mkdir()
        local = cache / ('aji-v3-' + 'b' * 64 + '.engine')
        local.write_bytes(b'engine')
        portable = 'kirari-prebuilt-v1-' + 'a' * 64 + '.engine'
        log = self.root / 'producer.log'
        log.write_text(f'journal plan portable : {portable} = {local}\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            portable_associations(log, cache)
        Path(str(local) + '.layers.json').write_text('{}', encoding='utf-8')
        digest = hashlib.sha256(b'engine').hexdigest()
        Path(str(local) + '.sha256').write_text(f'{digest} 6 -123\n', encoding='ascii')
        self.assertEqual(portable_associations(log, cache), {portable: local})
        with self.assertRaises(ValueError):
            portable_associations(log, self.root)
        log.write_text('journal moteur en cache aji-v3-xyz\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            portable_associations(log, cache)

    def test_logger_ellipsis_resolves_only_exact_cache_leaf_and_verified_sha(self):
        cache = self.root / 'engines'
        cache.mkdir()
        local = cache / ('aji-v3-' + 'b' * 64 + '.engine')
        local.write_bytes(b'engine')
        Path(str(local) + '.layers.json').write_text('{}', encoding='utf-8')
        sidecar = Path(str(local) + '.sha256')
        sidecar.write_text(f'{hashlib.sha256(b"engine").hexdigest()} 6 -123\n', encoding='ascii')
        portable = 'kirari-prebuilt-v1-' + 'a' * 64 + '.engine'
        log = self.root / 'producer.log'
        log.write_text(f'journal plan portable : {portable} = …/{local.name}\n', encoding='utf-8')
        self.assertEqual(portable_associations(log, cache), {portable: local})
        for bad in (f'../{local.name}', f'.../{local.name}', f'…/../{local.name}', f'…/nested/{local.name}',
                    str(self.root / local.name), str(cache / 'nested/..' / local.name), local.name):
            log.write_text(f'journal plan portable : {portable} = {bad}\n', encoding='utf-8')
            with self.assertRaises(ValueError, msg=bad):
                portable_associations(log, cache)
        log.write_text(f'journal plan portable : {portable} = …/{local.name}\n', encoding='utf-8')
        local.write_bytes(b'moteur')  # même taille, octets différents du reçu local
        with self.assertRaises(ValueError):
            portable_associations(log, cache)

    def test_absolute_association_requires_digest_and_size(self):
        cache = self.root / 'engines'
        cache.mkdir()
        local = cache / ('aji-v3-' + 'b' * 64 + '.engine')
        local.write_bytes(b'engine')
        Path(str(local) + '.layers.json').write_text('{}', encoding='utf-8')
        portable = 'kirari-prebuilt-v1-' + 'a' * 64 + '.engine'
        log = self.root / 'producer.log'
        log.write_text(f'journal plan portable : {portable} = {local}\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            portable_associations(log, cache)
        Path(str(local) + '.sha256').write_text(f'{hashlib.sha256(b"engine").hexdigest()} 7 -123\n', encoding='ascii')
        with self.assertRaises(ValueError):
            portable_associations(log, cache)

    def attested_fixture(self, cache, when, content=b"engine"):
        cache.mkdir()
        local = cache / ('aji-v3-' + 'b' * 64 + '.engine')
        local.write_bytes(content)
        Path(str(local) + '.layers.json').write_text('{}', encoding='utf-8')
        digest = hashlib.sha256(content).hexdigest()
        Path(str(local) + '.sha256').write_text(f'{digest} {len(content)} -123\n', encoding='ascii')
        os.utime(local, (when.timestamp(), when.timestamp()))
        command = f'/test/trtexec --onnx=/models/fixture.onnx --saveEngine={cache}/.aji-build-1/model.engine --device=0'
        stamp = when.strftime('%m/%d/%Y-%H:%M:%S')
        Path(str(local) + '.build.log').write_text(
            f'&&&& RUNNING TensorRT.trtexec [TensorRT v110300] [b99] # {command}\n'
            f'[{stamp}] [I] Selected Device: NVIDIA GeForce RTX 4070 Ti\n'
            f'[{stamp}] [I] Selected Device UUID: GPU-abc\n'
            f'[{stamp}] [I] Compute Capability: 8.9\n'
            f'&&&& PASSED TensorRT.trtexec [TensorRT v110300] [b99] # {command}\n'
            '[kirari] trtexec : code 0 après 1.2 s\n', encoding='utf-8')
        return local, digest

    def test_attestation_ties_portable_to_exact_build_not_duplicate_key(self):
        when = datetime(2026, 11, 28, 22, 16, 37)
        cache = self.root / 'cache'
        local, digest = self.attested_fixture(cache, when)
        portable = 'kirari-prebuilt-v1-' + 'a' * 64 + '.engine'
        log = self.root / 'producer.log'
        log.write_text(
            f'[{when.isoformat(sep=" ")}.000] [prepare] X : construction de {local.name}\n'
            f'[{when.isoformat(sep=" ")}.100] [prepare] X : rapport …/{local.name}.layers.json\n'
            f'[{when.isoformat(sep=" ")}.200] [prepare] plan portable : {portable} = …/{local.name}\n',
            encoding='utf-8')
        result = attested_associations(log, cache)['plans'][portable]
        self.assertEqual((result['sha256'], result['trt_version'], result['trt_build'], result['sm']),
                         (digest, '110300', '99', '8.9'))
        inventory = cache_inventory(cache)['plans'][0]
        self.assertEqual(inventory['receipt_sha256_unverified'], digest)
        self.assertFalse(inventory['portable_attested'])
        other = self.root / 'other'
        duplicate, _ = self.attested_fixture(other, datetime(2026, 11, 28, 18, 7), b'other')
        self.assertEqual(portable_associations(log, other), {portable: duplicate})  # preuve seulement du nom
        with self.assertRaisesRegex(ValueError, 'publication ne correspond pas'):
            attested_associations(log, other)
        # Une copie d'un journal d'un autre cache ne rétablit pas la provenance du fichier.
        Path(str(duplicate) + '.build.log').write_bytes(Path(str(local) + '.build.log').read_bytes())
        with self.assertRaisesRegex(ValueError, 'autre cache'):
            attested_associations(log, other)

    def test_attestation_accepts_only_the_matching_prewarm_and_serialization(self):
        when = datetime(2026, 11, 28, 22, 16, 37)
        cache = self.root / 'cache'
        local, digest = self.attested_fixture(cache, when)
        portable = 'kirari-prebuilt-v1-' + 'a' * 64 + '.engine'
        log = self.root / 'producer.log'
        log.write_text(
            f'[{when.isoformat(sep=" ")}.000] [prepare] X : construction de {local.name}\n'
            f'[{when.isoformat(sep=" ")}.100] [prepare] X : rapport …/{local.name}.layers.json\n'
            f'[{when.isoformat(sep=" ")}.200] [prepare] plan portable : {portable} = …/{local.name}\n',
            encoding='utf-8')
        build = Path(str(local) + '.build.log')
        stage = cache / '.aji-build-1'
        final = build.read_text(encoding='utf-8').replace(' --device=0',
            f' --device=0 --exportLayerInfo={stage}/layers.json --timingCacheFile={stage}/timing.cache')
        first = final.replace(f' --saveEngine={stage}/model.engine', '').replace(
            f'{stage}/layers.json', f'{stage}/prewarm.layers.json')
        build.write_text(first + final, encoding='utf-8')
        result = attested_associations(log, cache)['plans'][portable]
        self.assertEqual(result['sha256'], digest)
        self.assertEqual(result['construction_passes'], 2)
        # Une première passe qui a construit un autre graphe, ou un autre cache, ne suffit pas.
        build.write_text(first.replace('/models/fixture.onnx', '/models/other.onnx') + final, encoding='utf-8')
        with self.assertRaises(ValueError):
            attested_associations(log, cache)
        build.write_text(first.replace('/timing.cache', '/other.cache') + final, encoding='utf-8')
        with self.assertRaises(ValueError):
            attested_associations(log, cache)

    def test_reuse_recipe_checks_all_five_pieces_and_class(self):
        rows = {}
        for i, role in enumerate(('encode', 'bloc0', 'bloc1', 'bloc2', 'conf')):
            kind = 'encoder' if role == 'encode' else 'window'
            rows[f'kirari-prebuilt-v1-{i:064x}.engine'] = dict(
                local=f'/cache/aji-v3-{i + 8:064x}.engine', size=10+i, sha256='a'*64,
                model=f'temporalfix_s3_v1_op18_fp16-fusion1-{kind}-half-540x960-671aa090c89fa048-{role}.onnx',
                device='GPU', sm='8.9', trt_version='110300', trt_build='99', producer_uuid='uuid')
        local, target, device = recipe_plan('tfix-strong-half', rows)
        self.assertEqual(len(local), 5)
        self.assertEqual(target, f'kirari-prebuilt-v1-{4:064x}.engine')
        self.assertEqual(device, ('GPU', '8.9', '110300', '99', 'uuid'))
        with self.assertRaises(ValueError):
            recipe_plan('tfix-strong-half', {k: v for k, v in rows.items() if k != target})
        rows[target]['sm'] = '8.6'
        with self.assertRaises(ValueError):
            recipe_plan('tfix-strong-half', rows)

    def test_reuse_route_requires_actual_stages_and_direct_cold_cache(self):
        args = Namespace(video=self.root/'clip.mkv', models=self.root/'models', recipe='drba-t2-whole',
                         window='1280x720', present='wayland', start=0, seconds=3)
        cmd = command(args, self.root, self.root/'bin', 'signed', True, 1080)
        self.assertIn('--trt-cache-only', cmd)
        self.assertNotIn('--no-upscale', cmd)
        self.assertIn('--span-native', cmd)
        self.assertIn(f'--model={args.models}/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx', cmd)
        settings = self.root/'settings'
        configure(settings, args.recipe)
        play = tomllib.loads((settings/'play.toml').read_text())
        self.assertTrue(play['image']['upscale'])
        self.assertEqual(play['interpolation']['span_order'], 'after')
        self.assertFalse(play['interpolation']['drba_fused'])
        self.assertIn('--motion=drba', cmd)
        self.assertIn('--rife=2', cmd)
        leaf = 'aji-v3-' + 'b'*64 + '.engine'
        bench = self.root/'signed.toml'
        bench.write_text('engine="cuda"\ngpu="GPU"\nwork_height=1080\n'
                         '[[gpu_stage]]\nname="rôle interpolation"\ncount=3\n', encoding='utf-8')
        base = ('TensorRT 110300 sur GPU (sm 8.9)\nSPAN FP16 natif chargé : 1920×1080, sommes f16\n'
                '[prepare] distil_drba_v2_lite-mouvement-t2-40bda3486348dd1a-1920x1088-t2-80c4ce339003ee3e')
        device = ('GPU', '8.9', '110300', '99', 'uuid')
        check_route(args.recipe, base + f'\nmoteur DistilDRBA {leaf}', bench, True, 1080, {leaf: ''}, device)
        with self.assertRaises(ValueError):
            check_route(args.recipe, base, bench, True, 1080, {leaf: ''}, device)
        check_route(args.recipe, base + '\nplan absent ; RIFE à la place', bench, False, 1080, {leaf: ''}, device)
        with self.assertRaises(ValueError):
            check_route(args.recipe, base.replace('-mouvement', '') + '\nRIFE à la place', bench,
                        False, 1080, {leaf: ''}, device)
        with self.assertRaises(ValueError):
            check_route(args.recipe, base + '\nRIFE à la place', bench, False, 720, {leaf: ''}, device)

        cache = self.root/'cache'
        cache.mkdir()
        plan = cache/leaf
        plan.write_bytes(b'payload')
        with self.assertRaises(ValueError):
            cache_identity(cache)
        digest = hashlib.sha256(b'payload').hexdigest()
        Path(str(plan) + '.sha256').write_text(f'{digest} 7 -123\n', encoding='ascii')
        self.assertEqual(cache_identity(cache), {leaf: (7, digest)})
        plan.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            cache_identity(cache)

    def test_resume_requires_matching_command_completed_bench_and_feedback(self):
        work = self.root
        producer = work / 'runs/producer'
        cache = producer / 'profil/.cache/kirari/engines'
        cache.mkdir(parents=True)
        args = Namespace(video=work / 'clip.mkv', model=work / 'model.onnx', window='1280x720',
                         present='wayland', height=720, start=0.0, seconds=3.0, require_feedback=True)
        local = cache / ('aji-v3-' + 'b' * 64 + '.engine')
        local.write_bytes(b'engine')
        Path(str(local) + '.sha256').write_text(f'{hashlib.sha256(b"engine").hexdigest()} 6 -123\n', encoding='ascii')
        Path(str(local) + '.layers.json').write_text('{"Layers":[{"Name":"fixture"}]}', encoding='utf-8')
        Path(str(local) + '.build.log').write_text(f'&&&& PASSED TensorRT.trtexec --onnx={args.model}\n'
                                                    '[kirari] trtexec : code 0 après 1 s\n', encoding='utf-8')
        portable = 'kirari-prebuilt-v1-' + 'a' * 64 + '.engine'
        log = producer / 'producer.log'
        text = (f'construction de {local.name}\nplan portable : {portable} = …/{local.name}\n'
                f'moteur SPAN {local.name}\nfin : 2 images neuves, 3 présentations\n'
                'présentation : niveau wayland, 3 présentées, 2 revenues\n[app] [info] fermeture : 1 ms\n')
        log.write_text(text, encoding='utf-8')
        (producer / 'producer.toml').write_text('engine = "tensorrt"\nspan_variant = "FP16"\nwork_height = 720\n'
                                                 'gpu = "RTX fixture"\npresents = 3\nnew_frames = 2\n'
                                                 '[[gpu_stage]]\nname = "rôle agrandissement"\ncount = 1\n',
                                                 encoding='utf-8')
        (producer / 'producer.tsv').write_text('fresh\thost_us\tpresent_id\tfeedback_id\tvisible_us\n'
                                                '0\t1100000\t1\t0\t0\n'
                                                '1\t1200000\t2\t1\t1000000\n'
                                                '1\t1230000\t3\t2\t1205000\n', encoding='utf-8')
        (producer / 'producer.screen.tsv').write_text('presented_us\n1000000\n1205000\n', encoding='utf-8')
        command = player_command(args, producer, work / 'producer-bin', 'producer', True, True)
        (producer / 'producer.command.json').write_text(json.dumps(command), encoding='utf-8')
        result, _, _ = resume_producer(args, work, producer)
        self.assertTrue(result['resumed'])
        self.assertEqual(result['confirmed_fresh_ids'], 1)
        self.assertEqual(result['screen_feedback_count'], 2)
        self.assertIsNone(result['first_submission_ms'])  # l'ancien pilote n'avait pas persisté le lancement
        self.assertEqual(result['first_screen_to_visible_ms'], 205.0)
        args.height = 1080
        with self.assertRaises(ValueError):
            resume_producer(args, work, producer)
        args.height = 720
        log.write_text(text.replace('2 revenues', '1 revenues'), encoding='utf-8')
        with self.assertRaises(ValueError):
            resume_producer(args, work, producer)

    def test_first_frame_distinguishes_submission_and_feedback(self):
        stats = self.root / 'stats.tsv'
        stats.write_text('fresh\thost_us\tpresent_id\tfeedback_id\tvisible_us\n'
                         '0\t1100000\t1\t0\t0\n'
                         '1\t1200000\t2\t1\t1140000\n'
                         '1\t1230000\t3\t2\t1205000\n'
                         '0\t1250000\t4\t3\t1235000\n', encoding='utf-8')
        result = first_frame(stats, 1000000, 1300000)
        self.assertEqual(result, {'fresh': 2, 'first_submission_ms': 200.0, 'first_visible_ms': 205.0,
                                  'confirmed_fresh_ids': 2, 'process_ms': 300.0})
        with self.assertRaises(ValueError):
            first_frame(stats, 2000000, 2300000)


if __name__ == '__main__':
    unittest.main()
