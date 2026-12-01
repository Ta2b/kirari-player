"""Test d'intégration local : l'encodeur RIFE signé doit être accepté avant les blocs absents."""
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import (consumer_bin, configuration, essai_exclusif, first_frame,
                                player_environment, player_run, prepared, sha, write_json)

work, metadata, key = prepared(Path(sys.argv[1]))
tag = sys.argv[2]
plan_name = 'kirari-prebuilt-v1-798afaba482bf30c527031e85e27bc19bfd85d7f0c106fc1db5034d9b29ab66f.engine'
local = 'aji-v3-b0d55a3d54c6571387cd11b659e25f53ad75890437ad9ccf1897ec7d46467d1f.engine'
source = Path('/tmp/kirari-trt-prewarm.H145yr/v4-rife422/engines') / local
bundle = work / f'{tag}-bundle'
subprocess.run([sys.executable, str(root / 'tools/release/make_prebuilt_bundle.py'), 'create',
                '--tag', metadata['tag'], '--out', str(bundle), f'{plan_name}={source}'], check=True)
subprocess.run([str(root / 'tools/release/sign-file.sh'), str(bundle / 'plans.toml')],
               env={**os.environ, 'AJP_UPDATE_KEY': str(key)}, check=True)
case = work / 'runs' / tag
case.mkdir(parents=True)
bindir = consumer_bin(work, tag, metadata, bundle)
models = (root / 'build/lecteur-zml/src/app/models').resolve(strict=True)
(bindir / 'models').symlink_to(models, target_is_directory=True)
settings = case / 'settings'
configuration(settings, 'tensorrt')
play = settings / 'play.toml'
play.write_text(play.read_text().replace('upscale = true', 'upscale = false').replace(
    'smooth_motion = false', 'smooth_motion = false\nmotion_720p = false\nrife_fused = true\n'
    'motion_precision = "balanced"') + '\n[updates]\nmode = "never"\n')
env = player_environment(case)
env.pop('LD_LIBRARY_PATH', None)
env.pop('LD_PRELOAD', None)
cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
stats, log = case / 'lecture.tsv', case / 'lecture.log'
cmd = [str(bindir / 'kirari'), 'play', str(root / 'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv'),
       '--debug', '--mute', '--no-resume', '--sdr', '--no-upscale', '--no-span-native', '--no-scene-map',
       '--motion=rife', '--rife=2', '--no-rife-native', '--rife-hwc8', '--work-height=360',
       f'--rife-model={models / "rife/rife_v4.22_lite.onnx"}', '--window=1280x720', '--present=wayland',
       '--start=0', '--seconds=1', '--trt-cache-only', f'--data-dir={settings}', f'--stats={stats}']
write_json(case / 'command.json', cmd)
with essai_exclusif():
    t0 = time.monotonic_ns() // 1000
    player_run(cmd, log, 120, env)
    t1 = time.monotonic_ns() // 1000
result = first_frame(stats, t0, t1)
text = log.read_text(errors='replace')
assert 'rife_v4.22_lite-fusion3-384x640-8b30b93ef8ab0b3c-encode' in text, 'wrong actual route'
assert 'constructeur désactivé' in text and 'construction de aji-v3-' not in text
assert result['first_visible_ms'] is not None
result['published'] = (cache / local).is_file()
result['imported'] = f'plan préconstruit {plan_name} validé' in text
write_json(case / 'result.json', result)
assert result['published'] and result['imported'], 'RIFE encoder signed but not imported'
assert sha(cache / local) == sha(source)
print('RIFE encodeur signé accepté ; octets exacts.')
