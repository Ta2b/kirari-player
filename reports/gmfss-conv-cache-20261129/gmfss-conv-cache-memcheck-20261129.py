"""Memcheck ciblé des convolutions exercées par la reprise des formes GMFSS."""
import json
import os
from pathlib import Path
import re
import shutil
import sys

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench'))
from nvidia_prebuilt_e2e import essai_exclusif, player_environment, player_run, write_json

base = Path('/tmp/kirari-gmfss-conv-cache-final-20261129')
work = Path('/tmp/kirari-gmfss-conv-cache-memcheck-20261129')
work.mkdir()
def copy_immutable(source, dest):
    if Path(source).suffix in ('.onnx', '.span8', '.engine'):
        os.link(source, dest)
        return dest
    return shutil.copy2(source, dest)
shutil.copytree(base / 'profil/.cache/kirari', work / 'profil/.cache/kirari', copy_function=copy_immutable)
shutil.copytree(base / 'reglages', work / 'reglages')
cmd = json.loads((base / 'warm/command.json').read_text())
for prefix, value in (('--seconds=', 1), ('--data-dir=', work / 'reglages'),
                      ('--stats=', work / 'lecture.tsv'), ('--bench-out=', work / 'lecture.toml')):
    cmd = [prefix + str(value) if arg.startswith(prefix) else arg for arg in cmd]
diagnostic = ['compute-sanitizer', '--tool', 'memcheck', '--error-exitcode', '42',
              '--kernel-name', 'kns=conv_kernel', '--kernel-name', 'kns=conv_stream',
              '--launch-count', '2000', '--log-file', str(work / 'memcheck.log'), *cmd]
env = player_environment(work)
env.pop('LD_LIBRARY_PATH', None)
env.pop('LD_PRELOAD', None)
write_json(work / 'command.json', diagnostic)
with essai_exclusif():
    player_run(diagnostic, work / 'lecture.log', 900, env)
text = (work / 'memcheck.log').read_text(errors='replace')
assert 'ERROR SUMMARY: 0 errors' in text
player = (work / 'lecture.log').read_text(errors='replace')
assert any(int(n) > 0 for n in re.findall(r'(\d+) formes reprises du cache', player))
print(text.splitlines()[-1])
