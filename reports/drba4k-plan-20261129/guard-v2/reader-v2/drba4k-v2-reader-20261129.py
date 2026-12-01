"""Private reader test for the exact 4K whole-DRBA recipe; no release writes."""
import fcntl, json, os, shutil, subprocess, sys, time, tomllib
from pathlib import Path

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import (configuration, consumer_bin, essai_exclusif, first_frame,
    player_environment, player_run, prepared, sha, write_json)
from nvidia_prebuilt_reuse import cache_identity, IMPORTED

work, metadata, _ = prepared(Path('/tmp/kirari-drba4k-v2-signed-final-20261129'))
source = Path('/tmp/kirari-drba4k-prewarm-20261129/source-4k.mkv')
models = (root / 'build/lecteur-zml/src/app/models').resolve(strict=True)
local = 'aji-v3-0c7dc1cac7af116b5987221dc28f7dc11f4512492fcfdd32b81438e99a5da7e0.engine'
portable = 'kirari-prebuilt-v1-bcca8fb1f055d6d22f925e79b977c08f45836c84e48b1e8e82719a02d5b2e2f1.engine'
model_sha = '33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648'
bundle = work / 'compact-bundle'

def setup(case, tag):
    settings = case / f'settings-{tag}'
    configuration(settings, 'tensorrt')
    path = settings / 'play.toml'
    text = path.read_text().replace('upscale = true', 'upscale = false')
    text = text.replace('span_precision = "balanced"', 'span_precision = "balanced"\ntemporal_fix = "off"')
    text = text.replace('smooth_motion = false', 'smooth_motion = false\ndrba_fused = false\n'
                        'motion_720p = false\npair_scale = false\nmotion_precision = "balanced"')
    path.write_text(text + '\n[updates]\nmode = "never"\n')
    return settings

def play(case, tag, bindir, producer=False, positive=True, revoke=False, seed=None):
    case.mkdir(parents=True, exist_ok=True)
    env = player_environment(case)
    env.pop('LD_LIBRARY_PATH', None); env.pop('LD_PRELOAD', None)
    if revoke:
        state = Path(env['XDG_DATA_HOME']) / 'kirari/update.toml'
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(f'revoked_keys = ["{metadata["public_key"]}"]\n')
    cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
    cache.mkdir(parents=True, exist_ok=True)
    if seed is not None:
        dest = cache/'aji-timing-5997aa492a5b1c13.cache'
        assert not dest.exists()
        shutil.copy2(seed, dest)
        write_json(case/'timing-seed.json', {'path':str(seed),'sha256':sha(seed)})
    before = cache_identity(cache)
    stats, log, bench = (case / f'{tag}.{ext}' for ext in ('tsv', 'log', 'toml'))
    argv = [str(bindir/'kirari'), 'play', str(source), '--debug', '--mute', '--no-resume', '--no-upscale',
            '--no-span-native', '--no-span-reuse', '--no-span-tiles', '--no-scene-map', '--sdr',
            '--window=1280x720', '--present=wayland', '--work-height=2160', '--start=0.0', '--seconds=2.5',
            '--motion=drba', '--rife=2', f'--rife-model={models / "rife/rife_v4.22_lite.onnx"}',
            f'--data-dir={setup(case, tag)}', f'--stats={stats}']
    if positive: argv.append(f'--bench-out={bench}')
    if not producer: argv.append('--trt-cache-only')
    write_json(case / f'{tag}.command.json', argv)
    with essai_exclusif(), (root/'build/chantier-nvidia/rtx.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if subprocess.run(['pgrep', '-x', 'kirari'], stdout=subprocess.DEVNULL).returncode == 0:
            raise RuntimeError('lecteur actif : aucun banc lancé')
        start = time.monotonic_ns()//1000
        player_run(argv, log, 300, env)
        end = time.monotonic_ns()//1000
    result = first_frame(stats, start, end)
    text = log.read_text(errors='replace')
    after = cache_identity(cache)
    result.update(imported=sorted(set(IMPORTED.findall(text))), cache_before=before, cache_after=after)
    if bench.exists():
        with bench.open('rb') as file: result['bench'] = tomllib.load(file)
    write_json(case / f'{tag}.result.json', result)
    if not producer:
        assert 'constructeur désactivé' in text and 'construction de aji-v3-' not in text
    if positive:
        assert set(after) == {local}, f'cache inattendu {list(after)}'
        derived = list((cache.parent/'modeles').glob('distil_drba_v2_lite_s05-3840x2176*.onnx'))
        assert len(derived) == 1 and sha(derived[0]) == model_sha, f'graphe dérivé inattendu {derived}'
        reading = result['bench']
        assert reading['work_height'] == 2160 and reading['engine'].lower() == 'tensorrt'
        assert any(x['name'] == 'rôle interpolation' and x['count'] > 0 for x in reading['gpu_stage'])
        assert 'DistilDRBA ×2' in text and 'DistilDRBA ×2 fused' not in text and 'RIFE à la place' not in text
    else:
        assert not after and not result['imported']
        assert 'RIFE à la place' in text or 'sans interpolation' in text, 'repli non confirmé'
    print(json.dumps({k:v for k,v in result.items() if k!='bench'},ensure_ascii=False),flush=True)
    return result, text, cache

mode = sys.argv[1]
if mode in ('producer','producer-seeded'):
    bindir = work/'producer-bin'
    if not (bindir/'models').exists(): (bindir/'models').symlink_to(models, target_is_directory=True)
    case = work/mode
    seed = (Path('/tmp/kirari-drba4k-prewarm-20261129/product-cache/aji-timing-7ee0843189afc095.cache')
            if mode == 'producer-seeded' else None)
    result, text, cache = play(case, mode, bindir, producer=True, seed=seed)
    assert not result['imported'] and f'construction de {local}' in text
    assert 'DistilDRBA 4K : tactiques et deux mires certifiées' in text
elif mode in ('signed','bad-plan','bad-signature','revoked','absent','warm','wrong-tactics'):
    case = work/'runs'/('signed' if mode == 'warm' else mode)
    if mode == 'warm':
        bindir = case/'bin'
    else:
        case.mkdir(parents=True)
        alter = {'bad-plan':'plan','bad-signature':'signature'}.get(mode)
        selected = work/'wrong-tactics-bundle' if mode == 'wrong-tactics' else bundle
        bindir = consumer_bin(work, mode, metadata, None if mode == 'absent' else selected, alter)
        (bindir/'models').symlink_to(models, target_is_directory=True)
    result, text, cache = play(case, mode, bindir, positive=mode in ('signed','warm'), revoke=mode=='revoked')
    if mode == 'signed':
        assert result['imported'] == [portable] and not result['cache_before']
        assert 'DistilDRBA 4K : tactiques et deux mires certifiées' in text
        assert sha(cache/local) == sha(work/'producer-seeded/profil/.cache/kirari/engines'/local)
    elif mode == 'warm':
        assert not result['imported'] and result['cache_before'] == result['cache_after']
        assert f'moteur en cache {local}' in text
        assert 'DistilDRBA 4K : tactiques et deux mires certifiées' not in text
    else:
        markers = {'bad-plan':'SHA-256 du plan préconstruit faux', 'bad-signature':'signature du manifeste des plans absente ou fausse',
                   'revoked':'signature du manifeste des plans absente ou fausse', 'absent':'plan TensorRT absent ou invalide', 'wrong-tactics':'tactiques différentes du plan qualifié'}
        assert markers[mode] in text, f'refus inattendu {mode}'
else:
    raise ValueError(mode)
