"""Même export GMFSS lossless, retuning complet puis formes revalidées."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import essai_exclusif, player_environment, player_run, write_json
from nvidia_prebuilt_reuse import cache_identity

base = Path('/tmp/kirari-gmfss-conv-cache-20261129')
work = Path('/tmp/kirari-gmfss-conv-cache-export-20261129')
outputs = root / 'build/chantier-nvidia/gmfss-conv-cache-export-20261129'
mode, binary = sys.argv[1], Path(sys.argv[2])
assert mode in ('cold', 'warm', 'warm2', 'baseline-a', 'baseline-b')
if mode == 'cold':
    work.mkdir()
    outputs.mkdir()
    def copy_immutable(source, dest):
        if Path(source).suffix in ('.onnx', '.span8', '.engine'):
            os.link(source, dest)
            return dest
        return shutil.copy2(source, dest)
    shutil.copytree(base / 'profil/.cache/kirari', work / 'profil/.cache/kirari',
                    copy_function=copy_immutable, ignore=shutil.ignore_patterns('*.formes'))
    shutil.copytree(base / 'reglages', work / 'reglages')
case = work / mode
case.mkdir()
cache = work / 'profil/.cache/kirari/engines'
before = cache_identity(cache)
cmd = json.loads((base / 'warm/command.json').read_text())
cmd[0] = str(binary)
cmd[2] = str(root / 'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv')
out = outputs / f'{mode}.mkv'
for prefix, value in (('--start=', 0), ('--seconds=', 1), ('--present=', 'open'),
                      ('--data-dir=', work / 'reglages'), ('--stats=', case / 'lecture.tsv'),
                      ('--bench-out=', case / 'lecture.toml')):
    cmd = [prefix + str(value) if arg.startswith(prefix) else arg for arg in cmd]
cmd.append(f'--keys=0.5:export-lossless={out}')
assert '--trt-cache-only' in cmd
env = player_environment(work)
env.pop('LD_LIBRARY_PATH', None)
env.pop('LD_PRELOAD', None)
write_json(case / 'command.json', cmd)
with essai_exclusif():
    player_run(cmd, case / 'lecture.log', 240, env)
assert out.exists() and out.stat().st_size > 0
assert cache_identity(cache) == before
text = (case / 'lecture.log').read_text(errors='replace')
assert 'GMFSS union natif indisponible' not in text
assert 'GMFSS union ×2' in text and 'export :' in text
probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
    '-show_streams', '-show_frames', '-show_entries', 'stream=codec_name,width,height,pix_fmt:frame=best_effort_timestamp_time',
    '-of', 'json', str(out)]))
assert len(probe['frames']) == 47
write_json(case / 'probe.json', probe)
with (case / 'decoded.framemd5').open('wb') as f:
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(out), '-map', '0:v:0', '-f', 'framemd5', '-'],
                   stdout=f, check=True, timeout=180)
print(mode, out.stat().st_size, len(probe['frames']), probe['streams'][0], flush=True)
