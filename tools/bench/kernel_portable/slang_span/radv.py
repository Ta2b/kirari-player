"""Vérifie les exécutables Slang wave32 sur drm-shim et relie leur ISA au plan."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'zml'))
from serie import essai_exclusif


def report(package, directory):
    sections = (directory / 'compilation.log').read_text().split('shader\t')
    if 'RADV STRIX1' not in sections[0]:
        raise ValueError('Le journal doit être celui de RADV STRIX1')
    lines = [line.split('\t') for line in (package / 'plan.tsv').read_text().splitlines()]
    shaders = {name: filename for tag, name, filename, *_ in lines if tag == 'kernel'}
    counts = Counter(name for tag, name, *_ in lines if tag == 'launch')
    blocks = counts['relu'] // 2
    common = {'unshuffle': 1, 'stem': 1, 'relu': 2 * blocks, 'pixel': 1}
    if blocks not in (5, 8) or counts not in (common | {'project': 1, 'plain': blocks, 'gate': blocks},
                                             common | {'project': 1, 'fused_gate': blocks},
                                             common | {'fused_project': 1, 'fused_gate': blocks - 1}):
        raise ValueError('Étapes SPAN inattendues')
    entries = {}
    for section in sections[1:]:
        filename, *rest = section.splitlines()
        name = Path(filename).stem
        cols = [line.split('\t') for line in rest]
        if shaders.get(name) != filename or name in entries:
            raise ValueError(f'Exécutable inattendu : {filename}')
        waves = [line[-1] for line in cols if line[0] == 'executable']
        if waves != ['subgroup=32']:
            raise ValueError(f'{name} utilise {waves}')
        asm, = [line[-1] for line in cols if line[:2] == ['representation', 'Assembly']]
        text = (directory / name / asm).read_text()
        matrix = Counter(re.findall(r'^\s*(v_(?:wmma|mfma)_[^\s]+)', text, flags=re.MULTILINE))
        if set(matrix) != ({'v_wmma_f16_16x16x16_f16'} if name != 'unshuffle' else set()):
            raise ValueError(f'ISA inattendue pour {name} : {matrix}')
        stats = {line[1]: int(line[2]) for line in cols if line[0] == 'stat' and line[1] in
                 {'VGPRs', 'Spilled SGPRs', 'Spilled VGPRs', 'Code size', 'LDS size', 'Scratch size'}}
        with (package / filename).open('rb') as binary:
            digest = file_digest(binary, 'sha256').hexdigest()
        entries[name] = dict(lancements=counts[name], vague=32, instructions_matricielles=dict(matrix),
                             isa=asm, statistiques=stats, shader_sha256=digest)
    if entries.keys() != shaders.keys() or entries.keys() != counts.keys():
        raise ValueError('Des pipelines sont absents du rapport')
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--inspect', type=Path, help='lancer aussi la compilation des pipelines')
    args = parser.parse_args()
    if args.inspect:
        args.directory.mkdir(exist_ok=True, parents=True)
        with essai_exclusif(), (args.directory / 'compilation.log').open('w') as log:
            subprocess.run([args.inspect, args.package, args.directory], stdout=log, stderr=subprocess.STDOUT, check=True)
    (args.directory / 'rapport.json').write_text(json.dumps(report(args.package, args.directory), indent=2) + '\n')


if __name__ == '__main__':
    main()
