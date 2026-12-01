"""Une qualification représentative 1080p→4K/165 Hz de la chaîne 11.5 exacte.

Froid court puis chaud long sans construction, grade OFF. HDR est une phase indépendante.
Ne modifie ni écran, ni cache utilisateur, ni stage ni modèle. Aucun essai de noyau redondant.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
import tomllib

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
STAGE = UP / 'cert-exact-stage/stage'
VIDEO = Path('/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv')
SPAN = '2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
RIFE = 'rife_v4.25.onnx'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def plans(profile):
    return {p.name: sha(p) for p in sorted((profile / '.cache/kirari/engines').glob('*.engine'))}


def telemetry():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used',
                                    '--format=csv,noheader'], text=True, timeout=10).strip()


def guard():
    for name in ('kirari', 'trtexec', 'nvcc', 'nsys', 'ncu'):
        assert subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode == 1, name


def verify_stage():
    subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('stage-cert-exact.py')),
                    '--verify', str(STAGE.parent)], check=True)


def phase(out, combine, tag, seconds, grade, cache_only):
    guard()
    verify_stage()
    base = out / tag
    settings = out / ('settings-' + tag)
    assert not settings.exists() and not Path(f'{base}.log').exists()
    assert shutil.disk_usage(out).free >= 3 * 1024**3, 'réserve disque insuffisante'
    combine.configure(settings, 'cuda-natif', grade=grade)
    with (settings / 'play.toml').open('a') as f:
        f.write('\n[updates]\nmode = "never"\n')
    env = combine.player_environment(out)
    env.pop('LD_PRELOAD', None)
    env.update(LD_LIBRARY_PATH=str(STAGE), SDL_VIDEODRIVER='wayland', KIRARI_AB_RIFE_D1_CRD='0')
    argv = [str(STAGE / 'kirari'), 'play', str(VIDEO), '--debug', '--mute', '--no-resume', '--present=wayland',
            '--window=1280x720', f'--seconds={seconds}', '--start=220', '--work-height=1080',
            f'--model={STAGE / "models/onnx" / SPAN}', '--rife=7', '--motion=rife',
            f'--rife-model={STAGE / "models/rife" / RIFE}', f'--data-dir={settings}',
            f'--stats={base}.tsv', f'--bench-out={base}.toml', '--span-native', '--no-scene-map']
    if not grade:
        argv.append('--sdr')
    if cache_only:
        argv.append('--trt-cache-only')
    before = plans(out / 'profil')
    assert bool(before) == cache_only, 'profil neuf/chaud différent de la phase'
    gpu_before = telemetry()
    Path(f'{base}.command.json').write_text(json.dumps({'argv': argv, 'cache_before': before, 'gpu_before': gpu_before}, indent=2) + '\n')
    print(tag, 'cache seul' if cache_only else 'construction initiale', flush=True)
    with Path(f'{base}.log').open('w') as f:
        run = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=1800)
    guard()
    assert run.returncode == 0, f'{tag}: exit {run.returncode}'
    log = Path(f'{base}.log').read_text(errors='replace')
    assert 'TensorRT 110500 sur NVIDIA GeForce RTX 4070 Ti' in log
    assert 'stabilisation temporelle light fusionnée' in log and 'réseau à demi-taille' in log
    assert 'RIFE mouvement :' in log and re.search(r'RIFE natif (?:repris|retenu)', log)
    assert not re.search(r'DeviceLost|lecture sans elle|RIFE à la place|Vulkan à la place', log, re.IGNORECASE)
    if cache_only:
        assert 'plans en cache uniquement, constructeur désactivé' in log and 'construction de aji-v3-' not in log
        assert 'RIFE natif repris du verdict gardé' in log
    after = plans(out / 'profil')
    assert after and (not cache_only or after == before), 'inventaire des plans modifié'
    reading = tomllib.loads(Path(f'{base}.toml').read_text())
    assert reading['engine'] == 'tensorrt' and reading['work_height'] == 1080
    assert reading['span_variant'] == 'FP16 native' and reading['rife_model'] == RIFE
    assert reading['gpu_stage']
    shown, errors = combine.exact_evidence(base, SimpleNamespace(start=220, seconds=seconds, grade=grade,
                                                                require_hdr=grade), 165, reading)
    assert not errors, errors
    report = {'tag': tag, 'grade': grade, 'cache_only': cache_only, 'cache_before': before, 'cache_after': after,
              'reading': reading, 'presentation_exact': shown, 'gpu_before': gpu_before, 'gpu_after': telemetry()}
    Path(f'{base}.result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(tag, reading['new_frames'], 'fraîches,', reading['missing'], 'manquantes,', reading['dropped'], 'pertes', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-authorized', action='store_true', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--hdr', action='store_true', help='phase grade HDR explicite sur le cache chaud du premier essai')
    args = p.parse_args()
    out = args.out.resolve()
    assert out.parent == UP and VIDEO.is_file()
    spec = importlib.util.spec_from_file_location('combine', ROOT / 'build/chantier-nvidia/lecture-combinee.py')
    combine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(combine)
    with open('/run/user/1000/kirari-banc-zml-1000.lock', 'rb') as lock1, (ROOT / 'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        fcntl.flock(lock1, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock2, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        if args.hdr:
            assert (out / 'warm.result.json').is_file()
            phase(out, combine, 'hdr-warm', 20, True, True)
        else:
            out.mkdir()
            (out / 'fixture.json').write_text(json.dumps({'video': str(VIDEO), 'sha256': sha(VIDEO),
                'module_sha256': sha(STAGE / 'kirari_backend_tensorrt.so'), 'span_sha256': sha(STAGE / 'models/onnx' / SPAN),
                'rife_sha256': sha(STAGE / 'models/rife' / RIFE)}, indent=2) + '\n')
            phase(out, combine, 'cold', 6, False, False)
            phase(out, combine, 'warm', 45, False, True)
        verify_stage()


if __name__ == '__main__':
    main()
