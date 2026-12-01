#!/usr/bin/env python3
"""Vérification CPU des cinq pièces TFix stock par force, Vulkan avec/sans matrices."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
INFO = UP / 'build/src/gpu/vulkan/backend/kirari_onnx_info'
MODELS = UP / 'cert-exact-stage/stage/models/temporalfix'
S1 = UP / 'combined-11.5/profil/.cache/kirari/modeles'
S23 = ROOT / 'build/chantier-nvidia/nvof-nia7-1265-20261128/profil/.cache/kirari/modeles'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def manifests(level):
    root = S1 if level == 1 else S23
    full = list(MODELS.glob(f'temporalfix_s{level}_*.onnx'))
    require(len(full) == 1, 'poids stock ambigu')
    digest = sha(full[0])
    for role, number in (('encoder', 1), ('window', 4)):
        path = root / f'{full[0].stem}-fusion1-{role}-half-540x960-{digest[:16]}.tfixfused'
        lines = path.read_text().splitlines()
        require(lines[:4] == ['kirari-tfix-fused 1', f'role {role}', 'size 540 960', 'half 1'], 'manifest invalide')
        pieces = [line.split(maxsplit=1)[1] for line in lines[4:] if line.startswith('piece ')]
        sizes = next(line.split()[1:] for line in lines if line.startswith('sizes '))
        digests = next(line.split()[1:] for line in lines if line.startswith('digests '))
        require(len(pieces) == len(sizes) == len(digests) == number, 'inventaire pièce différent')
        for name, size, piece_sha in zip(pieces, sizes, digests):
            require(Path(name).name == name, 'chemin pièce non local')
            model = root / name
            require(model.stat().st_size == int(size) and sha(model) == piece_sha, 'pièce non authentifiée')
            yield digest, model, piece_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.parent == Path(__file__).resolve().parent, 'sortie hors dossier de rapport')
    out.mkdir()
    cells = []
    for level in (1, 2, 3):
        for source_sha, piece, digest in manifests(level):
            for target, options in (('cooperative', ['--matrices']), ('direct', [])):
                label = f's{level}-{piece.stem.rsplit("-", 1)[1]}-{target}'
                argv = [str(INFO), str(piece), '--vulkan', *options]
                result = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
                (out / f'{label}.log').write_text(result.stdout)
                ok = result.returncode == 0 and 'Après la préparation Vulkan' in result.stdout
                cells.append({'label': label, 'source_sha256': source_sha, 'piece_sha256': digest,
                              'command': argv, 'returncode': result.returncode, 'import_pass': ok})
                print(label, 'PASS' if ok else 'FAIL', flush=True)
    report = {'tool_sha256': sha(INFO), 'scope': 'CPU : import/inférence/passes Vulkan, sans exécution GPU',
              'cells': cells, 'passed': sum(c['import_pass'] for c in cells), 'total': len(cells)}
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return int(report['passed'] != report['total'])


if __name__ == '__main__':
    raise SystemExit(main())
