"""Relink the same diagnostic player with a GPU drain after playback, before profiling."""

import json
import os
from pathlib import Path
import shlex
import subprocess

import prepare as p
import extend_nvidia as nv


RECEIPT = p.HERE / 'reader-drain-prepare.json'
REVIEWED = p.TF / 'backend-private-reviewed'
TARGET = p.DEST / 'reader-drain-v1'


def run(argv, log):
    with log.open('x') as out:
        out.write(shlex.join(argv) + '\n')
        out.flush()
        subprocess.run(argv, cwd=p.BUILD, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                       stdout=out, stderr=subprocess.STDOUT, check=True, timeout=160)


def main():
    assert not RECEIPT.exists() and not TARGET.exists()
    original = json.loads(p.REC.read_text())['app_link']
    nvidia = json.loads(nv.REC.read_text())
    previous_app = Path(nvidia['app'])
    assert p.sha(previous_app) == nvidia['app_sha256']
    old_member = 'player_run.cpp.o'
    record, = (r for r in json.loads((REVIEWED / 'objects/receipt.json').read_text())
               if r['file'] == 'app/play/player_run.cpp')
    archive, = (Path(a) for a in original['argv'] if a.endswith('/libkirari_app_diagnostic.a'))
    assert p.sha(archive) == original['archive_sha256'] and p.member_hash(archive, old_member) == record['object_sha256']
    original_source = REVIEWED / 'overlay/src/app/play/player_run.cpp'
    assert p.sha(original_source) == record['source_sha256']
    TARGET.mkdir()
    source = TARGET / 'player_run.cpp'
    point = '  keep_gpu_profile(c.backend->kernels()->gpu_profile(), options.stats, p.options.bench_out);'
    addition = '  if (p.options.bench_out) c.backend->drain();\n'
    source.write_text(p.r(original_source.read_text(), point, addition + point))
    assert source.read_text().replace(addition, '', 1) == original_source.read_text()
    argv = p.cmd(REVIEWED / 'objects/player_run.log')
    argv[argv.index(str(original_source))] = str(source)
    obj = TARGET / old_member
    run(p.output(argv, obj), TARGET / 'compile.log')
    app = previous_app.with_name('kirari-reader-drain')
    assert not app.exists()
    link = p.output(original['argv'], app)
    index = next(i for i, word in enumerate(link) if word.startswith('-Wl,-Map,'))
    mapfile = TARGET / 'link.map'
    link[index] = '-Wl,-Map,' + str(mapfile)
    link.insert(link.index(str(archive)), str(obj))
    run(link, TARGET / 'link.log')
    assert str(archive) + '(' + old_member + ')' not in mapfile.read_text()
    RECEIPT.write_text(json.dumps({'app': str(app), 'app_sha256': p.sha(app),
                                   'parent_app_sha256': nvidia['app_sha256'],
                                   'source_sha256': p.sha(source), 'object_sha256': p.sha(obj),
                                   'scope': 'Vidage de la file après arrêt de la lecture, avant lecture des horodatages.'},
                                  indent=2) + '\n')
    print('Lecteur de mesure compilé, vidage GPU limité à la collecte de fin de banc.')


if __name__ == '__main__':
    main()
