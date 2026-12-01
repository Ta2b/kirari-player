"""Stage privé du build local 11.5 et des octets vendor exacts, sans exécution GPU."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
UPGRADE = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
TREE = UPGRADE / 'src'
BUILD = UPGRADE / 'build/src'
RUNTIME = UPGRADE / 'runtime-exact'
MODELS = ROOT / 'build/lecteur-zml/src/app/models'
PIN = TREE / 'tools/release/nvidia-vendor/tensorrt-linux-x64.lock'
PIN_SHA = 'ba55be0fefb0ed27eb4268f5b75a80e0bd4c7401edd481f6db115d276c2dd95e'
BINARIES = {
    'kirari': (BUILD / 'app/kirari', 'd4945a8f8da6c82cfa146fd9d7fac7a56208e58910d48d2c41f86dc308659443'),
    'kirari_backend_tensorrt.so': (BUILD / 'gpu/cuda/backend/kirari_backend_tensorrt.so',
                                  'c6901bf11f5ee6789289937cef7cd7207970fa6c88bffb0fc23b05ea0a343921'),
    'kirari_backend_vulkan.so': (BUILD / 'gpu/vulkan/backend/kirari_backend_vulkan.so',
                                '47829cb4b2f991ae95f63b2d4daa238ca777bf4cbe7c855d2e9896c5da71336a'),
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(value, detail):
    if not value:
        raise RuntimeError(detail)


def verify(path, digest, size=None):
    require(path.is_file() and (size is None or path.stat().st_size == size) and sha(path) == digest,
            f'empreinte/taille inattendue : {path}')


def inventory():
    verify(PIN, PIN_SHA)
    files = tomllib.loads(PIN.read_text())['vendor_file']
    selected = {e['name']: e for e in files if e.get('arch', '') in ('', 'sm89')}
    require(len(selected) == 8 and {p.name for p in RUNTIME.iterdir()} == selected.keys(), 'runtime Ada inattendu')
    manifest = TREE / 'tools/release/models-production.txt'
    fetch = TREE / 'tools/release/fetch-models.sh'
    verify(manifest, 'ba220df816e40ee7904402f66645beff671c446526fd0212a620403bccd4dad3')
    verify(fetch, '0827878d8fa8b731e17b1ba445c7599931151921d017859383ee31792e7faa2c')
    hashes = {name: digest for digest, name in re.findall(r'"([0-9a-f]{64}) ([^"\n]+\.onnx)"', fetch.read_text())}
    models = {name: hashes[Path(name).name] for name in manifest.read_text().splitlines() if name.endswith('.onnx')}
    require(len(models) == 16, 'inventaire ONNX inattendu')
    return selected, models


def verify_stage(out):
    stage = out / 'stage'
    selected, models = inventory()
    proof = json.loads((out / 'stage-proof.json').read_text())
    require(proof['stage'] == str(stage) and proof['lock_sha256'] == PIN_SHA, 'autre staging')
    for name, (_, digest) in BINARIES.items():
        verify(stage / name, digest)
    for name, pin in selected.items():
        path = stage / name
        require(path.is_symlink() and path.resolve() == (RUNTIME / name).resolve(), f'lien vendor modifié : {name}')
        verify(path, pin['sha256'], pin['size'])
    require((stage / 'trtexec').stat().st_mode & 0o100, 'constructeur brut non exécutable')
    for entry, digest in models.items():
        path = stage / 'models' / entry
        require(path.is_symlink() and path.resolve() == (MODELS / entry).resolve(), f'lien modèle modifié : {entry}')
        verify(path, digest)
    print('staging : app/module/Vulkan, 8 membres NVIDIA et 16 ONNX réauthentifiés')


def main(reflink='auto'):
    if len(sys.argv) == 3 and sys.argv[1] == '--verify':
        verify_stage(Path(sys.argv[2]).resolve())
        return
    require(len(sys.argv) == 2, 'stage-local-exact.py <nouveau dossier de qualification>')
    out = Path(sys.argv[1]).resolve()
    require(out.parent == UPGRADE and not out.exists(), 'dossier privé neuf obligatoire')
    selected, models = inventory()
    for _, (source, digest) in BINARIES.items():
        verify(source, digest)
    for name, pin in selected.items():
        verify(RUNTIME / name, pin['sha256'], pin['size'])
    for entry, digest in models.items():
        verify(MODELS / entry, digest)
    out.mkdir()
    stage = out / 'stage'
    stage.mkdir()
    for name, (source, digest) in BINARIES.items():
        subprocess.run(['cp', f'--reflink={reflink}', '--preserve=mode', '-L', str(source), str(stage / name)], check=True)
        verify(stage / name, digest)
    for name in selected:
        (stage / name).symlink_to((RUNTIME / name).resolve())
    for entry in models:
        path = stage / 'models' / entry
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to((MODELS / entry).resolve())
    (stage / 'luts').symlink_to(TREE / 'data/luts', target_is_directory=True)
    proof = {'stage': str(stage), 'lock_sha256': PIN_SHA,
             'binaries': {name: {'source': str(source), 'sha256': digest} for name, (source, digest) in BINARIES.items()},
             'vendor': {name: {'source': str((RUNTIME / name).resolve()), 'sha256': pin['sha256'], 'size': pin['size']}
                        for name, pin in selected.items()}, 'models': models}
    (out / 'stage-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    verify_stage(out)


if __name__ == '__main__':
    main()
