"""Tests CPU de la garde et des livrables de la revue A/B."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name('revue_ab.py')


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg absent')
class RevueAB(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.reference = self.video('temoin-secret.mkv')
        self.out = self.root / 'revue'

    def video(self, name, *, couleur='bt709', shift=None, size='64x36', rate=4, count=5,
              motif='testsrc2', sar='1/1'):
        path = self.root / name
        vf = f'setsar={sar}' + (f',setpts=PTS+{shift}' if shift else '')
        separator = ':' if '=' in motif else '='
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
                        f'{motif}{separator}size={size}:rate={rate}', '-vf', vf,
                        '-frames:v', str(count), '-c:v', 'ffv1', '-pix_fmt', 'yuv420p',
                        '-threads', '1', '-fps_mode', 'passthrough',
                        '-color_range', 'tv', '-colorspace', couleur, '-color_trc', 'bt709',
                        '-color_primaries', 'bt709', str(path)], check=True, timeout=10)
        return path

    def cli(self, candidate, *extras):
        return subprocess.run([sys.executable, '-B', str(SCRIPT), str(self.reference), str(candidate),
                               '--sortie', str(self.out), *map(str, extras)],
                              capture_output=True, text=True, timeout=15)

    def refuse(self, candidate, keyword, *extras):
        result = self.cli(candidate, *extras)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(keyword, result.stderr)
        self.assertFalse(self.out.exists())

    def test_manifest_anonyme_cle_separee_et_ecart_non_veto(self):
        candidate = self.video('candidat-secret.mkv', motif='color=c=red')
        result = self.cli(candidate, '--repere', '1/2=occlusion à examiner')
        self.assertEqual(result.returncode, 0, result.stderr)
        review = self.out / 'revue'
        raw = (review / 'manifest.json').read_text()
        for secret in ['temoin-secret', 'candidat-secret', str(self.root), 'candidat', 'témoin']:
            self.assertNotIn(secret, raw)
        manifest = json.loads(raw)
        self.assertEqual(manifest['pts'], ['0/1', '1/4', '1/2', '3/4', '1/1'])
        self.assertEqual(manifest['source']['etat'], 'non fournie')
        self.assertEqual(manifest['reperes']['manuels'], [{'pts': '1/2', 'note': 'occlusion à examiner'}])
        self.assertTrue(manifest['reperes']['ecart_ab'])
        self.assertEqual(set(manifest['videos']), {'A', 'B'})
        key = self.out / 'cle-privee.json'
        self.assertEqual(key.stat().st_mode & 0o777, 0o600)
        mapping = json.loads(key.read_text())['roles']
        self.assertEqual({mapping[a]['role'] for a in ['A', 'B']}, {'témoin', 'candidat'})
        for arm, alias in manifest['videos'].items():
            self.assertEqual((review / alias).resolve(), Path(mapping[arm]['fichier']))

    def test_pts_decale_refuse_meme_nombre_et_cadence(self):
        other = self.video('decale.mkv', shift=1)
        self.refuse(other, 'PTS')

    def test_pts_interieur_decale_a_bornes_identiques(self):
        # 0, 250, 625, 750, 1000 ms au lieu de 0, 250, 500, 750, 1000 ms.
        def vfr(path):
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(self.reference),
                            '-vf', r'settb=1/1000,setpts=PTS+125*eq(N\,2)', '-enc_time_base', '1/1000',
                            '-fps_mode', 'passthrough', '-c:v', 'ffv1', str(path)], check=True, timeout=10)
            return path

        other = vfr(self.root / 'vfr.mkv')
        self.refuse(other, '1/2 / 5/8')

    def test_compte_different_refuse(self):
        other = self.video('court.mkv', count=4)
        self.refuse(other, 'nombre')

    def test_matrice_couleur_differente_refusee(self):
        other = self.video('couleur.mkv', couleur='smpte170m')
        self.refuse(other, 'color_space')

    def test_cadrage_sar_different_refuse(self):
        other = self.video('cadrage.mkv', sar='4/3')
        self.refuse(other, 'sample_aspect_ratio')

    def test_source_sous_grille_exacte_et_meme_affichage(self):
        candidate = self.video('candidat.mkv', motif='color=c=red')
        source = self.video('source.mkv', size='32x18', rate=2, count=3)
        result = self.cli(candidate, '--source', source)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((self.out / 'revue' / 'manifest.json').read_text())
        self.assertEqual(manifest['source']['positions'], [0, 2, 4])
        self.assertEqual(manifest['source']['facteur_pts'], 2)
        self.assertNotIn('source.mkv', str(manifest))

    def test_source_manque_un_pts_refuse(self):
        other = self.video('decale.mkv', shift=1)
        self.refuse(self.reference, 'source', '--source', other)

    def test_source_rapport_affichage_incompatible_refuse(self):
        other = self.video('autre-cadrage.mkv', size='48x36')
        self.refuse(self.reference, 'rapport d’affichage', '--source', other)

    def test_repere_approximatif_refuse(self):
        self.refuse(self.reference, 'repère', '--repere', '0.49=hors image')


if __name__ == '__main__':
    unittest.main()
