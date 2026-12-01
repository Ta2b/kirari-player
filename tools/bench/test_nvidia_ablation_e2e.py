"""Contrats CPU du banc d'ablation : aucune lecture ni GPU."""

import csv
from pathlib import Path
import tempfile
import unittest

import nvidia_ablation_e2e as bench


def arguments(*extra):
    return bench.parse_args(['--kirari', 'kirari', '--models', 'models', '--video', 'clip.mkv',
                             '--out', 'out', '--profile-from', 'cache', *extra])


def mode(span=1, encode=0, slot=0, ahead=0):
    return (f'diagnostic ablation : réemploi SPAN {span}, encodages RIFE tous {encode}, '
            f'RIFE au slot {slot}, SPAN B en avance {ahead}\n')


def enc(kept, follow, gap, cold):
    return (f'RIFE : encodage repris sur {kept} passes, B seule sur {follow}, A et B sur {gap} après une '
            f'paire sans passe et {cold} à froid\n')


class AblationTests(unittest.TestCase):
    def test_arguments_reject_inapplicable_or_mixed_modes(self):
        with self.assertRaises(SystemExit):
            arguments('--ablation', 'span-b-ahead')  # TFix actif : la voie ne tourne jamais
        with self.assertRaises(SystemExit):
            arguments('--ablation', 'rife-at-slot', '--motion', 'drba')
        with self.assertRaises(SystemExit):
            arguments('--ablation', 'rife-encode-all', '--ablation', 'no-span-reuse')
        self.assertEqual(arguments('--ablation', 'span-b-ahead', '--temporal-fix', 'off').temporal_fix, 'off')
        self.assertEqual(arguments('--ablation', 'no-fused-graphs', '--motion', 'drba').motion, 'drba')

    def test_two_warmups_and_exact_abba(self):
        self.assertEqual(bench.pass_order(1), [(False, True), (True, True), (False, False), (True, False),
                                               (True, False), (False, False)])
        self.assertEqual(len(bench.pass_order(3)), 14)

    def test_command_changes_exactly_one_factor(self):
        for ablation in bench.ABLATIONS:
            a = arguments('--ablation', ablation, '--temporal-fix', 'off' if ablation == 'span-b-ahead' else 'light')
            baseline = bench.command(a, Path('base'), Path('reglages'), False)
            candidate = bench.command(a, Path('base'), Path('reglages'), True)
            self.assertEqual(candidate, baseline + ['--' + ablation])
            self.assertIn('--trt-cache-only', baseline)

    def test_encode_all_must_be_announced_and_exercised(self):
        a = arguments('--ablation', 'rife-encode-all')
        _, errors = bench.mode_evidence(mode() + enc(1, 5, 0, 1), a, False)
        self.assertEqual(errors, [])
        _, errors = bench.mode_evidence(mode() + enc(0, 0, 0, 7), a, True)
        self.assertTrue(errors)  # compteurs plausibles mais option absente du moteur
        _, errors = bench.mode_evidence(mode(encode=1) + enc(1, 0, 0, 7), a, True)
        self.assertTrue(errors)  # option annoncée mais non appliquée
        _, errors = bench.mode_evidence(mode(encode=1) + enc(0, 0, 0, 7), a, True)
        self.assertEqual(errors, [])
        _, errors = bench.mode_evidence(mode(encode=1) + enc(0, 0, 0, 0), a, True)
        self.assertTrue(errors)  # aucun calcul réel

    def test_span_reuse_and_slot_need_a_nontrivial_baseline(self):
        a = arguments('--ablation', 'no-span-reuse')
        self.assertEqual(bench.mode_evidence(mode(span=0) + 'SPAN repris : 0 sur 100 images', a, True)[1], [])
        self.assertTrue(bench.mode_evidence(mode() + 'SPAN repris : 0 sur 100 images', a, False)[1])
        self.assertTrue(bench.mode_evidence(mode(span=0), a, True)[1])
        a = arguments('--ablation', 'rife-at-slot')
        self.assertTrue(bench.mode_evidence(mode(slot=1), a, True)[1])
        self.assertEqual(bench.mode_evidence(mode(slot=1) +
                         "RIFE : 0 passes enfilées à l'arrivée de 0 paires, sans attendre leur slot", a, True)[1], [])
        self.assertTrue(bench.mode_evidence(mode() +
                        "RIFE : 0 passes enfilées à l'arrivée de 0 paires, sans attendre leur slot", a, False)[1])

    def test_span_b_ahead_must_execute(self):
        a = arguments('--ablation', 'span-b-ahead', '--temporal-fix', 'off')
        self.assertEqual(bench.mode_evidence(mode(), a, False)[1], [])
        zero = 'SPAN B : 0 lancés avant le premier slot, 0 parvenus à une soumission d\'écriture, 0.0 ms'
        yes = 'SPAN B : 5 lancés avant le premier slot, 4 parvenus à une soumission d\'écriture, 9.2 ms'
        self.assertTrue(bench.mode_evidence(mode(ahead=1) + zero, a, True)[1])
        self.assertEqual(bench.mode_evidence(mode(ahead=1) + yes, a, True)[1], [])

    def test_no_fused_graphs_requires_each_engine_and_zero_post_load_counters(self):
        a = arguments('--ablation', 'no-fused-graphs')
        prefix = 'TensorRT : --no-fused-graphs, RIFE/TemporalFix/DistilDRBA fusionnés en direct après qualification\n'
        activated = '{engine} : --no-fused-graphs, exécution directe après qualification (3 captures, 4 rejeux pendant le chargement)\n'
        direct = ('{engine} : graphes CUDA désactivés, 42 lancements directs, 0 rejeux, 0 captures, 0 refusées, '
                  '0 rejeux refusés, 0 lancements directs faute de place\n')
        normal = ('{engine} : graphes CUDA, 40 rejeux, 2 captures, 0 refusées, 0 rejeux refusés, '
                  '0 lancements directs faute de place\n')
        engines = ['RIFE fusionné', 'TemporalFix fusionné']
        baseline = mode() + ''.join(normal.format(engine=e) for e in engines)
        self.assertEqual(bench.mode_evidence(baseline, a, False)[1], [])
        candidate = mode() + prefix + ''.join(activated.format(engine=e) + direct.format(engine=e) for e in engines)
        self.assertEqual(bench.mode_evidence(candidate, a, True)[1], [])
        self.assertTrue(bench.mode_evidence(candidate.replace('0 captures, 0 refusées', '1 captures, 0 refusées'), a, True)[1])
        self.assertTrue(bench.mode_evidence(mode() + prefix + direct.format(engine=engines[0]), a, True)[1])
        self.assertTrue(bench.mode_evidence(baseline, a, True)[1])

    def test_comparability_rejects_changed_recipe_and_pts(self):
        a = {'recipe_signature': ['same'], 'presentation': {'confirmed_pts': list(range(100)), 'first_pts_us': 0,
                                                             'last_pts_us': 99}}
        b = {'recipe_signature': ['same'], 'presentation': {'confirmed_pts': list(range(3, 100)), 'first_pts_us': 3,
                                                             'last_pts_us': 99}}
        self.assertEqual(bench.compare_runs(a, b)['validation'], [])
        b['recipe_signature'] = ['other']
        self.assertTrue(bench.compare_runs(a, b)['validation'])
        b['recipe_signature'] = ['same']
        b['presentation']['confirmed_pts'] = list(range(100, 200))
        self.assertTrue(bench.compare_runs(a, b)['validation'])

    def test_presentation_uses_screen_sidecar_not_fake_feedback_column(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / 'run'
            with Path(f'{base}.tsv').open('w') as f:
                writer = csv.DictWriter(f, fieldnames=bench.STATS_COLUMNS, delimiter='\t')
                writer.writeheader()
                for i in range(1, 11):
                    writer.writerow({k: {'seq': i, 'host_us': i * 100_000, 'pts_us': i * 100_000, 'fresh': 1,
                                        'present_id': i, 'feedback_id': i, 'visible_us': i * 100_000,
                                        'level': 'wayland'}.get(k, 0) for k in bench.STATS_COLUMNS})
            with Path(f'{base}.screen.tsv').open('w') as f:
                writer = csv.DictWriter(f, fieldnames=bench.SCREEN_COLUMNS, delimiter='\t')
                writer.writeheader()
                for i in range(1, 11):
                    writer.writerow({'seq': i, 'presented_us': 0 if i > 5 else i * 100_000,
                                     'refresh_ns': 6060606, 'msc': 0, 'flags': '0x7'})
            result = bench.presentation_evidence(base)
            self.assertEqual(result['feedback'], 5)
            self.assertEqual(result['coverage'], .5)
            self.assertEqual(result['confirmed_pts'], [i * 100_000 for i in range(1, 6)])
            self.assertTrue(result['validation'])

    def test_complete_assess_rejects_ignored_option_and_wrong_screen(self):
        a = arguments('--ablation', 'rife-encode-all', '--seconds', '5')
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / 'run'
            recipe = ('SPAN FP16 natif chargé : 1920×1080, sommes f16\n'
                      'SPAN FP16 : Winograd vertical retenu\n'
                      'TemporalFix fusionné chargé : réseau 960×540, demi-taille\n'
                      'stabilisation temporelle light fusionnée : réseau à demi-taille\n'
                      'RIFE natif repris du verdict gardé (1920×1088, encodeur f32, bloc 0 TensorRT, fin fondue ; oracle)\n'
                      'RIFE fusionné chargé : 1920×1088, 5 blocs, sortie flot et masque\n'
                      'RIFE ×7 : 120 paires, 115 interpolées\nRIFE mouvement : 50 passes\n'
                      'SDR output\ncalques et plaque de décor : sans --scene-map, pas de carte de la scène\n'
                      'présentation : niveau wayland, 164.998 Hz mesurés\n')
            Path(f'{base}.toml').write_text("engine='cuda'\ngpu='RTX 4070 Ti'\ndriver='test'\nwork_height=1080\n"
                                            "span_variant='FP16 native'\nrife_model='rife_v4.25.onnx'\n"
                                            "new_frames=51\n[[gpu_stage]]\nname='TemporalFix fusionné fenêtre'\ncount=10\n")
            with Path(f'{base}.tsv').open('w') as f:
                writer = csv.DictWriter(f, fieldnames=bench.STATS_COLUMNS, delimiter='\t')
                writer.writeheader()
                for i in range(51):
                    writer.writerow({k: {'seq': i + 1, 'host_us': i * 100_000 + 1, 'pts_us': i * 100_000,
                                        'fresh': 1, 'present_id': i + 1, 'level': 'wayland'}.get(k, 0)
                                     for k in bench.STATS_COLUMNS})
            def screen(refresh):
                with Path(f'{base}.screen.tsv').open('w') as f:
                    writer = csv.DictWriter(f, fieldnames=bench.SCREEN_COLUMNS, delimiter='\t')
                    writer.writeheader()
                    for i in range(51):
                        writer.writerow({'seq': i + 1, 'presented_us': i * 100_000 + 1, 'refresh_ns': refresh,
                                         'msc': i, 'flags': '0x7'})
            screen(6060606)
            log = Path(f'{base}.log')
            log.write_text(recipe + mode(encode=1) + enc(0, 0, 0, 25))
            self.assertEqual(bench.assess(base, a, True)['validation'], [])
            log.write_text(recipe + mode() + enc(0, 0, 0, 25))
            self.assertTrue(bench.assess(base, a, True)['validation'])
            log.write_text(recipe + mode(encode=1) + enc(0, 0, 0, 25))
            screen(16666666)
            self.assertTrue(bench.assess(base, a, True)['validation'])


if __name__ == '__main__':
    unittest.main()
