"""Prévol des entrées réelles et unique extension 13×35 de l'oracle établi."""
import argparse
import hashlib
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2] / 'gmfss-gridnet-k16-pipeline-20261129/oracle.py'
SOURCE_SHA = 'fd4897a4a59e611bcc5b15e14ec502cee60d981b65801cc3f409bbc160130dba'
# Empreintes de référence du banc K16 et du manifeste de l'oracle GridNet, pas du dossier soumis.
INPUTS = {
    'gridnet.onnx': 'f4fdcfd3a91af71ebd7a25d2f0370d1328da3e2cbe365bf5fb51a5d0ed026fb6',
    'inputs/warped0_1.f16': 'e62dd4a34bfcd790ea8719b79100eb1baa1a213741d91421cb6fffe1093af400',
    'inputs/warped1_1.f16': 'd5d3e25ccb4386f8e5e555771caaec66fc82550c6e32e1163a32a79f639fc473',
}
CROP = b'x[:, :, 3:16, 5:24]'


def overlay(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA or raw.count(CROP) != 1:
        raise ValueError('source de l’oracle historique inattendue')
    return raw.replace(CROP, b'x[:, :, 3:16, 5:40]', 1)


def verify(oracle):
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError(f'oracle historique différent : {SOURCE}')
    for name, expected in INPUTS.items():
        path = oracle / name
        digest = hashlib.sha256()
        with path.open('rb') as data:
            for chunk in iter(lambda: data.read(1 << 20), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f'entrée ou poids différents : {path}')
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('oracle', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--odd19', action='store_true')
    mode.add_argument('--odd35', action='store_true')
    mode.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if not __debug__ or sys.byteorder != 'little':
        parser.error('oracle vérifié requis (sans -O, little-endian)')
    try:
        raw = verify(args.oracle)
        if args.odd35:
            raw = overlay(raw)
    except (OSError, ValueError) as error:
        parser.exit(1, f'prévol refusé : {error}\n')
    if args.preflight:
        print(f'oracle.py sha256={SOURCE_SHA}', file=sys.stderr)
        for name, sha in INPUTS.items():
            print(f'{name} sha256={sha}', file=sys.stderr)
    scope = {'__name__': 'gmfss_oracle', '__file__': str(SOURCE)}
    exec(compile(raw, str(SOURCE), 'exec'), scope)
    # Seule la fin de la tranche x change ; CPUExecutionProvider, Conv, PreLU et ABI identiques.
    sys.argv = [str(SOURCE), str(args.oracle)]
    if args.preflight:
        sys.argv.append('--preflight')
    elif not args.full:
        sys.argv.append('--odd')
    scope['main']()


if __name__ == '__main__':
    main()
