"""Lecture GMFSS 1080p, import réellement signé par une clé de TEST privée."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib


root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import configuration, essai_exclusif, first_frame, player_environment, player_run, prepared
from nvidia_prebuilt_reuse import IMPORTED, cache_identity

up = root / 'build/chantier-nvidia/upgrade-11.5-20261130'
work, metadata, _ = prepared(Path('/tmp/kirari-115-cert-fixture-20261130'))
stage = up / 'cert-exact-stage/stage'
runtime = up / 'runtime-exact'
out = up / 'gmfss-signed-reader'
source = Path('/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv')
portable = 'kirari-prebuilt-v1-6d0b7026e1c8bd3e115a54daecf433efb9a07370f702ed4a4f5026fc2bc5d014.engine'
local = 'aji-v3-a3f258d9b22face054bb4eb412404414d967c6d1a160e101b08c97517cab5c72.engine'
expected = '139c63b23b9d87bd1d93e5994fd0a8240fab180bb8024df62cf7d70721b5f36a'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def setup_bin(name, builder):
    b = work / name
    b.mkdir()
    for filename in ('kirari', 'kirari_backend_tensorrt.so', 'kirari_backend_vulkan.so'):
        os.link(work / 'producer-bin' / filename, b / filename)
    for path in runtime.iterdir():
        if path.name == 'trtexec' and not builder:
            continue
        (b / path.name).symlink_to(path.resolve(strict=True))
    (b / 'models').symlink_to(stage / 'models', target_is_directory=True)
    (b / 'luts').symlink_to(stage / 'luts', target_is_directory=True)
    if builder:
        subprocess.run([sys.executable, str(up / 'src/tools/release/make_prebuilt_bundle.py'), 'stage', '--tag', metadata['tag'],
                        '--source', str(work / 'gmfss-bundle'), '--out', str(b / 'prebuilt')], check=True)
        assert sha(b / 'prebuilt' / portable) == expected
    else:
        assert not (b / 'trtexec').exists() and not (b / 'prebuilt').exists()
    assert sha(b / 'kirari_backend_tensorrt.so') == metadata['test_module_sha256']
    return b


def play(phase, bin_dir, cache_only):
    assert subprocess.run(['df', '-P', str(out)], capture_output=True).returncode == 0
    settings = out / f'settings-{phase}'
    configuration(settings, 'tensorrt')
    config = settings / 'play.toml'
    text = config.read_text().replace('upscale = true', 'upscale = false')
    text = text.replace('span_precision = "balanced"', 'span_precision = "balanced"\ntemporal_fix = "off"')
    text = text.replace('smooth_motion = false', 'smooth_motion = false\nspan_order = "after"\nmotion_720p = false\nmotion_precision = "balanced"')
    config.write_text(text + '\n[updates]\nmode = "never"\n')
    assert tomllib.loads(config.read_text())['grade']['enabled'] is False
    env = player_environment(out)
    env['LD_LIBRARY_PATH'] = str(runtime)
    env.pop('LD_PRELOAD', None)
    cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
    cache.mkdir(parents=True, exist_ok=True)
    before = cache_identity(cache)
    log, stats, bench = (out / f'{phase}.{ext}' for ext in ('log', 'tsv', 'toml'))
    argv = [str(bin_dir / 'kirari'), 'play', str(source), '--debug', '--mute', '--no-resume', '--present=wayland',
            '--window=1280x720', '--seconds=3', '--start=220.0', '--work-height=1080', '--no-upscale',
            '--no-span-native', '--no-span-reuse', '--no-span-tiles', '--no-scene-map', '--sdr', '--rife=2', '--motion=gmfss',
            f'--rife-model={bin_dir / "models/rife/rife_v4.22_lite.onnx"}', f'--gmfss-dir={bin_dir / "models/rife"}',
            f'--data-dir={settings}', f'--stats={stats}', f'--bench-out={bench}']
    if cache_only:
        argv.append('--trt-cache-only')
    (out / f'{phase}.command.json').write_text(json.dumps(argv, ensure_ascii=False, indent=2) + '\n')
    player_run(argv, log, 1200, env)
    log_text = log.read_text(errors='replace')
    after = cache_identity(cache)
    result = tomllib.loads(bench.read_text())
    assert result['engine'].lower() == 'tensorrt' and result['work_height'] == 1080
    assert 'GMFSS union : à chaque instant en 1920x1080' in log_text
    assert 'RIFE à la place' not in log_text and 'lecture sans elle' not in log_text and 'profil GPU · grade HDR' not in log_text
    assert sha(cache / local) == expected
    assert sha(runtime / 'libnvinfer.so.11') == 'cb9bfff609c289d349c4782dedd16d38f4bb5417c444c62acba45ba80fb99268'
    imported = sorted(set(IMPORTED.findall(log_text)))
    if cache_only:
        assert not imported and before == after and 'constructeur désactivé' in log_text and 'construction de aji-v3-' not in log_text
        assert f'moteur en cache {local}' in log_text
    else:
        assert imported == [portable] and not before and f'plan préconstruit {portable} validé' in log_text
        assert f'construction de {local}' not in log_text
    result['imported'] = imported
    result['cache_before'] = before
    result['cache_after'] = after
    (out / f'{phase}.result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(phase, 'fresh', result['new_frames'], 'plans', len(after), 'imported', imported, flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] == '--local-authorized'
    assert source.is_file() and not out.exists()
    assert sha(work / 'gmfss-bundle' / portable) == expected
    out.mkdir()
    with essai_exclusif(), (up.parent / 'rtx.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ('kirari', 'trtexec', 'nvcc'):
            assert subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode == 1
        play('cold', setup_bin('gmfss-cert-with-builder', True), False)
        play('warm', setup_bin('gmfss-cert-without-builder', False), True)
