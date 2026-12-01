"""Tests CPU du branchement Release et de la lecture du p99 de fermeture."""
from pathlib import Path
from unittest import TestCase, main

import run_conf_window_p99 as p99


class WindowP99(TestCase):
    def test_exact_command_plan_is_one_cxx_object(self):
        out = Path('/tmp/p99-plan-no-write')
        cc, ld, _ = p99.commands(out)
        self.assertEqual(cc[0], '/usr/bin/c++')
        self.assertIn(str(out / 'gpu_timing.cpp.o'), cc)
        self.assertIn(str(out / 'gpu_timing.cpp.o'), ld)
        self.assertNotIn(p99.OBJECT, ld)
        self.assertEqual(ld.count(p99.ARCHIVE), 1)
        self.assertFalse(out.exists())

    def test_window_p99_is_ms_and_cannot_use_visible_p99(self):
        log = '[backend] profil GPU · TemporalFix fusionné fenêtre 1920×1080 : (1090 mesures) ; '
        log += '[tfix-p99] p99_ms=3.459000000 seen=1090 kept=1090\n'
        self.assertEqual(p99.parse_p99(log, 1088), {'p99_ms': 3.459, 'seen': 1090, 'kept': 1090})
        with self.assertRaisesRegex(ValueError, 'manquant'):
            p99.parse_p99('visible_p99_ms=7.0', 1088)
        with self.assertRaisesRegex(ValueError, 'échantillonnées'):
            p99.parse_p99(log.replace('kept=1090', 'kept=1000'), 1088)
        with self.assertRaisesRegex(ValueError, 'incohérentes'):
            p99.parse_p99(log, 1000)


if __name__ == '__main__':
    main(verbosity=2)
