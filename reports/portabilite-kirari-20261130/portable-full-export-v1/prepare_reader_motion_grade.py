"""Relink the verified motion reader with a private grade-placement switch."""

import json
import os
from pathlib import Path
import shlex
import subprocess

import run_reader_motion as motion


p = motion.p
TARGET = p.DEST / 'motion-grade-placement-build'
RECEIPT = p.HERE / 'motion-grade-placement-prepare.json'
PARENT = motion.PREVIOUS.parent / 'reader-private'
FLAG = 'KIRARI_AB_GRADE_FINAL_ONLY'


def run(argv, log):
    with log.open('x') as out:
        out.write(shlex.join(argv) + '\n')
        out.flush()
        subprocess.run(argv, cwd=p.BUILD, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                       stdout=out, stderr=subprocess.STDOUT, check=True, timeout=160)


def main():
    assert not TARGET.exists() and not RECEIPT.exists()
    before = motion.load(PARENT / 'prepare-v1.json')
    old_app = Path(before['app'])
    assert p.sha(old_app) == before['app_sha256']
    overlay = PARENT / 'chain_rife.cpp'
    assert p.sha(overlay) == before['private_tu_sha256']
    TARGET.mkdir()
    chain_object = TARGET / 'chain_rife.cpp.o'
    run(p.output(before['compile'], chain_object), TARGET / 'compile-chain.log')
    assert p.sha(chain_object) == before['object_sha256']
    db = json.loads((p.BUILD / 'compile_commands.json').read_text())
    row, = (r for r in db if r['file'].endswith('/app/play/player_run.cpp'))
    stock = p.BASE / 'src/app/play/player_run.cpp'
    assert stock.read_bytes() == Path(row['file']).read_bytes()
    new = p.r(stock.read_text(), '#include <cstdint>\n', '#include <cstdint>\n#include <cstdlib>\n')
    point = 'UpscaleSetup graded(UpscaleSetup setup, const ChainEngines& c, Player& p) {\n'
    switch = '''  const char* grade_at_screen = std::getenv("KIRARI_AB_GRADE_FINAL_ONLY");  // env: banc
  if (grade_at_screen != nullptr && std::string_view(grade_at_screen) == "1") {
    setup.grader.reset();
    log_channel("app")->info("banc grade : écran final");
    return setup;
  }
'''
    source = TARGET / 'player_run.cpp'
    source.write_text(p.r(new, point, point + switch))
    object_file = TARGET / 'player_run.cpp.o'
    command = shlex.split(row['command'])
    command[command.index(row['file'])] = str(source)
    run(p.output(command, object_file) + ['-Werror'], TARGET / 'compile-reader.log')
    app = old_app.with_name('kirari-motion-grade-placement')
    assert not app.exists()
    link = p.output(before['link'], app)
    old_archive, = (x for x in link if x.endswith('/libkirari_app.a'))
    i = link.index(old_archive)
    link[i:i + 1] = [str(chain_object), str(object_file), 'src/app/libkirari_app.a']
    mapfile = TARGET / 'link.map'
    link.insert(1, '-Wl,-Map,' + str(mapfile))
    run(link, TARGET / 'link.log')
    for obj in (chain_object, object_file):
        assert str(obj) in mapfile.read_text() and f'libkirari_app.a({obj.name})' not in mapfile.read_text()
    RECEIPT.write_text(json.dumps({'app': str(app), 'app_sha256': p.sha(app),
                                   'parent_app_sha256': before['app_sha256'],
                                   'source_sha256': p.sha(source), 'chain_object_sha256': p.sha(chain_object),
                                   'flag': FLAG, 'gpu_accessed': False}, indent=2) + '\n')
    print('Binaire A/B disponible, une seule bascule de placement du grade.')


if __name__ == '__main__':
    main()
