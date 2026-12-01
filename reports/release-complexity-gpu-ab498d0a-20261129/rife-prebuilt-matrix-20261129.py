"""Qualification RIFE réelle : construction froide attestée, import signé et refus en cache seul."""
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import (consumer_bin, configuration, essai_exclusif, first_frame, manufacture,
                                player_environment, player_run, prepared, sha, write_json)
from nvidia_prebuilt_reuse import cache_identity, IMPORTED

work, metadata, key = prepared(Path(sys.argv[1]))
models = (root / 'build/lecteur-zml/src/app/models').resolve(strict=True)
video = root / 'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv'
recipe = 'rife_v4.22_lite-fusion3-384x640-8b30b93ef8ab0b3c-'
mode = sys.argv[2]
bundle = work / 'prebuilt-rife'
results_path = work / 'rife-results.json'

def sign(path):
    subprocess.run([str(root / 'tools/release/sign-file.sh'), str(path / 'plans.toml')],
                   env={**os.environ, 'AJP_UPDATE_KEY': str(key)}, check=True)

def play(case, bindir, tag, allow_build, positive, hwc8=True):
    settings = case / f'settings-{tag}'
    configuration(settings, 'tensorrt')
    path = settings / 'play.toml'
    path.write_text(path.read_text().replace('upscale = true', 'upscale = false').replace(
        'smooth_motion = false', 'smooth_motion = false\nmotion_720p = false\nrife_fused = true\n'
        'motion_precision = "balanced"') + '\n[updates]\nmode = "never"\n')
    env = player_environment(case)
    env.pop('LD_LIBRARY_PATH', None)
    env.pop('LD_PRELOAD', None)
    cache = Path(env['XDG_CACHE_HOME']) / 'kirari/engines'
    stats, log, bench = (case / f'{tag}.{suffix}' for suffix in ('tsv', 'log', 'toml'))
    cmd = [str(bindir / 'kirari'), 'play', str(video), '--debug', '--mute', '--no-resume', '--sdr',
           '--no-upscale', '--no-span-native', '--no-scene-map', '--motion=rife', '--rife=2', '--no-rife-native',
           '--rife-hwc8' if hwc8 else '--no-rife-hwc8', '--work-height=360',
           f'--rife-model={models / "rife/rife_v4.22_lite.onnx"}', '--window=1280x720', '--present=wayland',
           '--start=0', '--seconds=1', f'--data-dir={settings}', f'--stats={stats}']
    if positive:
        cmd += [f'--bench-out={bench}']
    if not allow_build:
        cmd += ['--trt-cache-only']
    write_json(case / f'{tag}.command.json', cmd)
    t0 = time.monotonic_ns() // 1000
    player_run(cmd, log, 1200 if allow_build else 120, env)
    t1 = time.monotonic_ns() // 1000
    result = first_frame(stats, t0, t1)
    text = log.read_text(errors='replace')
    assert recipe + 'encode' in text, 'wrong actual RIFE recipe'
    assert result['first_visible_ms'] is not None, 'no presentation feedback'
    if not allow_build:
        assert 'constructeur désactivé' in text and 'construction de aji-v3-' not in text
    result.update(tag=tag, plans=cache_identity(cache), imported=sorted(set(IMPORTED.findall(text))))
    if positive:
        with bench.open('rb') as stream:
            data = tomllib.load(stream)
        assert re.search('RIFE fusionné chargé : 640×384, 4 blocs', text)
        assert 'RIFE fusionné indisponible' not in text
        assert any(stage['name'].startswith('moteur RIFE fusionné') and stage['count'] > 0
                   for stage in data['gpu_stage']), 'no fused GPU execution'
    else:
        assert 'RIFE fusionné indisponible' in text and 'RIFE fusionné chargé :' not in text
    return result, text, cache

def consumer(tag, packet, alteration=None, target=None):
    case = work / 'runs' / tag
    case.mkdir()
    bindir = consumer_bin(work, tag, metadata, packet, alteration, target)
    (bindir / 'models').symlink_to(models, target_is_directory=True)
    return case, bindir

if mode == 'producer':
    case = work / 'runs' / 'rife-producer'
    case.mkdir(parents=True, exist_ok=True)
    assert not any(case.iterdir()), 'producer case must have no prior result'
    bin_dir = work / 'producer-bin'
    model_link = bin_dir / 'models'
    if model_link.is_symlink():
        assert model_link.resolve(strict=True) == models
    else:
        model_link.symlink_to(models, target_is_directory=True)
    with essai_exclusif():
        producer, _, cache = play(case, bin_dir, 'producer', True, True)
    assert len(producer['plans']) == 5, 'producer must have exactly five pieces'
    manufacture(work, case / 'producer.log', cache, bundle, True)
    sign(bundle)
    write_json(results_path, {'producer': producer, 'model_sha256': sha(models / 'rife/rife_v4.22_lite.onnx'),
                              'video_sha256': sha(video), 'cases': []})
    print('Cinq plans construits, attestés et signés exclusivement pour cette qualification.')
elif mode == 'warm-producer':
    import shutil
    case = work / 'runs' / 'rife-warm-producer'
    case.mkdir()
    encoder = 'aji-v3-b0d55a3d54c6571387cd11b659e25f53ad75890437ad9ccf1897ec7d46467d1f.engine'
    source = work / 'runs/rife-producer/profil/.cache/kirari'
    shutil.copytree(source, case / 'profil/.cache/kirari', ignore=shutil.ignore_patterns(encoder + '*'))
    with essai_exclusif():
        result, text, cache = play(case, work / 'producer-bin', 'warm-producer', True, True)
    assert len(result['plans']) == 5 and len(re.findall('construction de aji-v3-', text)) == 1
    assert encoder in result['plans']
    write_json(work / 'rife-encoder-warm.json', result)
    manufacture(work, case / 'warm-producer.log', cache, work / 'prebuilt-rife-encoder-warm', True)
    print('Encodeur neuf construit avec le cache de tactiques conservé.')
elif mode == 'consumer':
    import json
    if not results_path.exists():
        # La fabrication peut s'être achevée avant un échec de l'audit. Ne pas relancer le GPU ni inventer
        # l'horloge monotone du premier passage : récupérer seulement les plans et la preuve du stage.
        case = work / 'runs' / 'rife-producer'
        text = (case / 'producer.log').read_text()
        assert re.search('RIFE fusionné chargé : 640×384, 4 blocs', text)
        assert 'RIFE fusionné indisponible' not in text
        with (case / 'producer.toml').open('rb') as stream:
            data = tomllib.load(stream)
        assert any(stage['name'].startswith('moteur RIFE fusionné') and stage['count'] > 0
                   for stage in data['gpu_stage'])
        plans = cache_identity(case / 'profil/.cache/kirari/engines')
        assert len(plans) == 5
        write_json(results_path, {'producer': {'plans': plans, 'timing_unavailable': True},
                                  'model_sha256': sha(models / 'rife/rife_v4.22_lite.onnx'),
                                  'video_sha256': sha(video), 'cases': []})
    result = json.loads(results_path.read_text())
    expected = {k: tuple(v) for k, v in result['producer']['plans'].items()}
    with (bundle / 'plans.toml').open('rb') as stream:
        manifest = tomllib.load(stream)
    names = {p['name'] for p in manifest['plan']}
    associations = json.loads((work / 'prebuilt-rife.associations.json').read_text())
    assert len(names) == 5 and len(associations) == 5
    with essai_exclusif():
        case, bindir = consumer('rife-signed', bundle)
        cold, _, _ = play(case, bindir, 'signed', False, True)
        assert set(cold['imported']) == names and cold['plans'] == expected
        result['cases'].append(cold)
        write_json(results_path, result)
        warm, _, _ = play(case, bindir, 'warm', False, True)
        assert not warm['imported'] and warm['plans'] == expected
        result['cases'].append(warm)
        write_json(results_path, result)
        case, bindir = consumer('rife-wrong-format', bundle)
        wrong, text, _ = play(case, bindir, 'wrong-format', False, False, hwc8=False)
        assert len(wrong['plans']) == 1 and len(wrong['imported']) == 1 and 'plan TensorRT absent ou invalide' in text
        assert all(expected[k] == v for k, v in wrong['plans'].items())
        result['cases'].append(wrong)
        write_json(results_path, result)
        case, bindir = consumer('rife-absent', None)
        absent, _, _ = play(case, bindir, 'absent', False, False)
        assert not absent['plans'] and not absent['imported']
        result['cases'].append(absent)
        write_json(results_path, result)
    print('Import froid, cache chaud, recette de format incompatible et absence validés.')
elif mode == 'wrong-binding':
    import json
    result = json.loads(results_path.read_text())
    enc_key = 'kirari-prebuilt-v1-798afaba482bf30c527031e85e27bc19bfd85d7f0c106fc1db5034d9b29ab66f.engine'
    block_key = 'kirari-prebuilt-v1-d8fb4a1a071f5c3e310f59e2ddf9b5d9e8c1fc8f65b7a2d5346efba3191845a6.engine'
    enc_local = 'aji-v3-b0d55a3d54c6571387cd11b659e25f53ad75890437ad9ccf1897ec7d46467d1f.engine'
    block_local = 'aji-v3-a28ce76bd2b1d9b6793c94716b14e1bfdcd743b8731efb86efc95f3ad8a563c2.engine'
    encoder = work / 'runs/rife-producer/profil/.cache/kirari/engines' / enc_local
    planar = Path('/tmp/kirari-rife-verdict-v3.9Xrwaa/build/tests/unit/backend_tensorrt/engines') / block_local
    wrong_bundle = work / 'prebuilt-rife-wrong-binding'
    subprocess.run([sys.executable, str(root / 'tools/release/make_prebuilt_bundle.py'), 'create',
                    '--tag', metadata['tag'], '--out', str(wrong_bundle), f'{enc_key}={encoder}',
                    f'{block_key}={planar}'], check=True)
    sign(wrong_bundle)
    with essai_exclusif():
        case, bindir = consumer('rife-wrong-binding', wrong_bundle)
        wrong, text, _ = play(case, bindir, 'wrong-binding', False, False)
    assert wrong['imported'] == [enc_key] and set(wrong['plans']) == {enc_local}
    assert 'RIFE : contrat du plan préconstruit différent' in text
    result['cases'].append(wrong)
    write_json(results_path, result)
    print('Bloc planaire de mêmes formes et noms, signé sous identité HWC8, effectivement refusé.')
else:
    raise ValueError(mode)
