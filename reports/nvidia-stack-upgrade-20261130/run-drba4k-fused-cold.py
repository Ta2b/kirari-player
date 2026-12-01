"""Vrai lecteur DRBA fusionné 4K 11.5, sans bundle ni certificat whole.

Le test historique 4K fusionné a passé son oracle contre le whole certifié ; ici on
vérifie que le lecteur normal peut effectivement construire les pièces seul.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
STAGE = UP / 'cert-exact-stage/stage'
SOURCE = Path('/tmp/kirari-drba4k-prewarm-20261129/source-4k.mkv')
WHOLE = 'aji-v3-7148e939e312b729e8ac7f6459d72cbeca44cd2b329c87fef57d15d2b8f4ebd2.engine'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inventory(out):
    return {p.name: sha(p) for p in sorted((out / 'profil/.cache/kirari/engines').glob('*.engine'))}


def validate(out, combine, tag, before):
    base = out / tag
    log = Path(f'{base}.log').read_text(errors='replace')
    assert 'TensorRT 110500 sur NVIDIA GeForce RTX 4070 Ti' in log
    assert 'DistilDRBA fusionné chargé : 3840×2176' in log and 'fermeture :' in log
    assert not re.search(r'DeviceLost|RIFE à la place|lecture sans elle', log, re.IGNORECASE)
    assert not re.search(r'plan préconstruit .* validé', log)
    if tag == 'warm':
        assert 'plans en cache uniquement, constructeur désactivé' in log
        assert 'construction de aji-v3-' not in log
    after = inventory(out)
    assert len(after) == 4 and WHOLE not in after and (tag == 'cold' or after == before)
    reading = tomllib.loads(Path(f'{base}.toml').read_text())
    assert reading['engine'] == 'tensorrt' and reading['work_height'] == 2160
    assert reading['new_frames'] > 0
    assert any('DistilDRBA fusionné 3840×2176' in x['name'] for x in reading['gpu_stage'])
    presentation = combine.presentation_evidence(base)
    assert not presentation['validation'] and presentation['fresh'] > 0, presentation['validation']
    result = {'reading': reading, 'presentation': presentation, 'cache_before': before, 'cache_after': after,
              'cold_whole_certificate_not_used': True, 'bundle': False}
    with Path(f'{base}.result.json').open('x') as f:
        json.dump(result, f, indent=2)
    print(tag, reading['new_frames'], 'nouvelles images,', len(after), 'plans de pièces', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', action='store_true', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume-warm', action='store_true',
                   help='reprendre uniquement la session froide 78935, arrêtée par son ancien vérificateur')
    a = p.parse_args()
    out = a.out.resolve()
    assert out.parent == UP
    if a.resume_warm:
        assert out == UP / 'drba4k-fused-local-reader' and not (out / 'settings-warm').exists()
        assert json.loads((out / 'cold.command.json').read_text())['cache_before'] == {}
    else:
        assert not out.exists()
    assert sha(SOURCE) == '532a3d7cf0317910e26d95b32cf03f4f9ecbc7e9c48f5ad27d4502dfd367ae4c'
    assert not (STAGE / 'prebuilt').exists()
    helper = Path(__file__).with_name('run-combined-11.5.py')
    spec = importlib.util.spec_from_file_location('combined', helper)
    combined = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(combined)
    spec = importlib.util.spec_from_file_location('combine', ROOT / 'build/chantier-nvidia/lecture-combinee.py')
    combine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(combine)
    with open('/run/user/1000/kirari-banc-zml-1000.lock', 'rb') as one, (ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as two:
        fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(two, fcntl.LOCK_EX | fcntl.LOCK_NB)
        combined.guard()
        combined.verify_stage()
        if a.resume_warm:
            if not (out / 'cold.result.json').exists():
                validate(out, combine, 'cold', {})
            else:
                assert json.loads((out / 'cold.result.json').read_text())['cache_after'] == inventory(out)
        else:
            out.mkdir()
        for tag in (('warm',) if a.resume_warm else ('cold', 'warm')):
            settings = out / ('settings-' + tag)
            combine.configuration(settings, 'tensorrt')
            path = settings / 'play.toml'
            text = path.read_text().replace('upscale = true', 'upscale = false')
            text = text.replace('span_precision = "balanced"', 'span_precision = "balanced"\ntemporal_fix = "off"')
            text = text.replace('smooth_motion = false', 'smooth_motion = false\ndrba_fused = true\n'
                                'motion_720p = false\npair_scale = false\nmotion_precision = "balanced"')
            text += '\n[updates]\nmode = "never"\n'
            path.write_text(text)
            settings_data = tomllib.loads(text)
            assert not settings_data['grade']['enabled'] and settings_data['interpolation']['drba_fused']
            env = combine.player_environment(out)
            env.pop('LD_PRELOAD', None)
            env.update(LD_LIBRARY_PATH=str(STAGE), SDL_VIDEODRIVER='wayland')
            before = inventory(out)
            assert bool(before) == (tag == 'warm') and WHOLE not in before
            base = out / tag
            argv = [str(STAGE / 'kirari'), 'play', str(SOURCE), '--debug', '--mute', '--no-resume', '--no-upscale',
                    '--no-span-native', '--no-span-reuse', '--no-span-tiles', '--no-scene-map', '--sdr',
                    '--window=1280x720', '--present=wayland', '--work-height=2160', '--start=0.0', '--seconds=2.5',
                    '--motion=drba', '--rife=2', f'--rife-model={STAGE / "models/rife/rife_v4.22_lite.onnx"}',
                    f'--data-dir={settings}', f'--stats={base}.tsv', f'--bench-out={base}.toml']
            if tag == 'warm':
                argv.append('--trt-cache-only')
            Path(f'{base}.command.json').write_text(json.dumps({'argv': argv, 'cache_before': before}, indent=2))
            print(tag, 'DistilDRBA fusionné 4K, sans bundle', flush=True)
            with Path(f'{base}.log').open('w') as f:
                process = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=900)
            Path(f'{base}.exit').write_text(f'{process.returncode}\n')
            combined.guard()
            assert process.returncode == 0, f'{tag}: exit {process.returncode}'
            validate(out, combine, tag, before)
        combined.verify_stage()


if __name__ == '__main__':
    main()
