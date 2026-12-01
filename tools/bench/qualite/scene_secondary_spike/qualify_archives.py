"""Rejouer les dix archives historiques, sans GPU ni modification des archives d'origine."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

NAMES = ['panoramique', 'panoramique2', 'panoramique3', 'panoramique4', 'panoramique5',
         'panoramique6', 'dialogue', 'dialogue2', 'lueur', 'aura']

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--reuse-extracted', action='store_true')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.work = args.work.resolve()
    manifest = {'binary': str(args.binary.resolve()), 'binary_sha256': digest(args.binary), 'clips': {}}
    for name in NAMES:
        archive = args.archives/f'flux-carte-{name}.tar.zst'
        parts = [archive] if archive.exists() else sorted(args.archives.glob(archive.name+'.part*'))
        if not parts:
            raise RuntimeError(f'Archive absente : {name}')
        clip = args.work/name
        if not (args.reuse_extracted and (clip/'taches.tsv').exists()):
            reader = subprocess.Popen(['cat', *map(str, parts)], stdout=subprocess.PIPE)
            result = subprocess.run(['tar', '--zstd', '-xf', '-', '--no-same-owner',
                                     '--no-same-permissions', '-C', str(args.work)],
                                    stdin=reader.stdout, capture_output=True)
            reader.stdout.close()
            reader.wait()
            if result.returncode:
                raise RuntimeError(result.stderr.decode())
        lines = (clip/'taches.tsv').read_text().replace('\\t', '\t').splitlines()
        with (clip/'tasks-local.tsv').open('w') as tasks:
            for line in lines:
                w, h, a, b, flow, *_ = line.split('\t')
                tasks.write(f'{w}\t{h}\t{clip/a}\t{clip/b}\t{clip/flow}\n')
        with (clip/'tasks-local.tsv').open() as tasks, (clip/'ref.tsv').open('w') as output:
            subprocess.run([str(args.binary.resolve()), str(clip/'masks')],
                           stdin=tasks, stdout=output, check=True)
        manifest['clips'][name] = {'archives': {str(p): digest(p) for p in parts},
                                   'description': (clip/'extrait.txt').read_text(),
                                   'pairs': len(lines), 'result_sha256': digest(clip/'ref.tsv')}
        (args.work/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
        print(name, 'terminé', flush=True)

if __name__ == '__main__':
    main()
