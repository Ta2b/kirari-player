"""Contrôle négatif : vrai plan TensorRT, signé mais affecté à une mauvaise pièce."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import consumer_bin, essai_exclusif, prepared, write_json
from nvidia_prebuilt_reuse import bundle_plan, IMPORTED, play

work, metadata, key = prepared(Path(__file__).parent)
_, rows, expected, _, device = bundle_plan(work, work / 'prebuilt-tfix', 'tfix-strong-half', metadata)
encoder = next(name for name, value in rows.items() if value['model'].endswith('-encode.onnx'))
block = next(value for value in rows.values() if value['model'].endswith('-bloc0.onnx'))
wrong = Path('/home/ta2b/.cache/kirari/engines') / Path(block['local']).name
bundle = work / 'wrong-binding'
subprocess.run([sys.executable, str(root / 'tools/release/make_prebuilt_bundle.py'), 'create',
                '--tag', metadata['tag'], '--out', str(bundle), f'{encoder}={wrong}'], check=True)
subprocess.run([str(root / 'tools/release/sign-file.sh'), str(bundle / 'plans.toml')],
               env={**os.environ, 'AJP_UPDATE_KEY': str(key)}, check=True)
tag = 'wrong-binding-signed'
case = work / 'runs' / tag
case.mkdir()
bindir = consumer_bin(work, tag, metadata, bundle)
models = (root / 'build/chantier-nvidia/release-nvidia/src/app/models').resolve(strict=True)
(bindir / 'models').symlink_to(models, target_is_directory=True)
args = SimpleNamespace(recipe='tfix-strong-half', models=models,
                       video=root / 'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv',
                       present='wayland', window='1280x720', start=0., seconds=1.,
                       timeout=120, require_feedback=True, span_support=None)
with essai_exclusif():
    result, log = play(args, case, bindir, tag, False, 1080, expected, device)
assert 'TemporalFix : contrat du plan préconstruit différent' in log
assert not result['plans'] and not IMPORTED.search(log)
write_json(work / 'wrong-binding-result.json', result)
print('Plan valide mais mauvais contrat refusé, lecture de repli confirmée.')
