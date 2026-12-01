"""Prepare only the exact module from CI run 46323370063 in a private scratch. No GPU."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib

ROOT = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
TREE = Path('/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer')
STABLE = ROOT / 'build/chantier-nvidia/builder-production-final-20261130/qualified-binaries'
FIXTURE = ROOT / 'build/chantier-nvidia/pinned-runtime-fixture-20261130/manifest.json'
MODEL_DIR = ROOT / 'build/lecteur-zml/src/app/models'
PIN = TREE / 'tools/release/nvidia-vendor/tensorrt-linux-x64.lock'
LOCAL_BINARIES = {'kirari': '181aa7928cd8ccfe0622ba7e7f37c3ba31bf02e5d34853b039f013fde102a3ce',
                  'kirari_backend_vulkan.so': '47829cb4b2f991ae95f63b2d4daa238ca777bf4cbe7c855d2e9896c5da71336a'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(value, detail):
    if not value:
        raise RuntimeError(detail)


def verify(path, digest, size=None):
    require(path.is_file() and (size is None or path.stat().st_size == size) and sha(path) == digest,
            f'empreinte/taille inattendue : {path}')


def copy(src, dst):
    subprocess.run(['cp', '--reflink=auto', '--preserve=mode', '-L', str(src), str(dst)], check=True)


def verify_stage(out):
    proof = json.loads((out / 'stage-proof.json').read_text())
    stage = out / 'stage'
    require(str(stage) == proof['stage'], 'autre staging')
    verify(stage / 'kirari_backend_tensorrt.so', proof['module_sha256'])
    for name, digest in LOCAL_BINARIES.items():
        verify(stage / name, digest)
    for name, member in proof['vendor'].items():
        local = stage / name
        source = Path(member['source'])
        require(local.is_symlink() and local.resolve() == source.resolve(), f'lien vendor modifié : {name}')
        verify(local, member['sha256'], member['size'])
    print('staging : module, app/Vulkan et 8 membres NVIDIA réauthentifiés')


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--verify':
        verify_stage(Path(sys.argv[2]).resolve())
        return
    archive, lock, out = (Path(p).resolve() for p in sys.argv[1:])
    base = ROOT / 'build/chantier-nvidia'
    require(out.parent == base and not out.exists(), 'dossier privé neuf requis dans chantier-nvidia')
    document = tomllib.loads(lock.read_text())
    engines = [e for e in document.get('engine', []) if e.get('id') == 'tensorrt' and e.get('platform') == 'linux']
    require(len(engines) == 1 and engines[0]['version'] == '11.3.0.99', 'index 11.3 Linux invalide')
    engine = engines[0]
    require(engine['url'].endswith('/kirari-engine-tensorrt-linux-x64.tar.gz'), 'URL archive inattendue')
    verify(archive, engine['sha256'], engine['size'])
    expected = tomllib.loads(PIN.read_text())['vendor_file']
    received = [e for e in document.get('vendor_file', []) if e['platform'] == 'linux' and e['id'] == 'tensorrt']
    require(len(received) == len(expected) and all(e in received for e in expected), 'lock artifact différent des pins')
    selected = {e['name']: e for e in expected if e.get('arch', '') in ('', 'sm89')}
    fixture = json.loads(FIXTURE.read_text())
    sources = {e['name']: e for e in fixture['files']}
    require(fixture['arch'] == 'sm89' and fixture['lock_sha256'] == sha(PIN) and
            selected.keys() == sources.keys() and len(selected) == 8, 'fixture Ada incohérente')
    # Tout valider avant d'allouer le staging et les liens vers les bibliothèques existantes.
    for name, pin in selected.items():
        candidate = sources[name]
        require(candidate['sha256'] == pin['sha256'] and candidate['vendor_url'] == pin['url'] and
                candidate['size'] == pin['size'], f'provenance différente : {name}')
        verify(Path(candidate['source']), pin['sha256'], pin['size'])
    for name, digest in LOCAL_BINARIES.items():
        verify(STABLE / name, digest)
    pins = {name: digest for digest, name in re.findall(r'"([0-9a-f]{64}) ([^"\n]+\.onnx)"',
                (TREE / 'tools/release/fetch-models.sh').read_text())}
    models = [entry for entry in (TREE / 'tools/release/models-production.txt').read_text().splitlines()
              if entry.endswith('.onnx')]
    require(len(models) == 16, 'liste modèles inattendue')
    for entry in models:
        path = MODEL_DIR / entry
        verify(path, pins[path.name])
    out.mkdir()
    stage = out / 'stage'
    stage.mkdir()
    with tarfile.open(archive, 'r:gz') as package:
        member = []
        for item in package:
            name = item.name.removeprefix('./').rstrip('/')
            if name in ('', '.') and item.isdir():
                continue
            require(name == 'kirari_backend_tensorrt.so' and item.isfile(), f'archive cloud non minimale : {name}')
            member.append(item)
        require(len(member) == 1, 'module cloud absent/dupliqué')
        with package.extractfile(member[0]) as src, (stage / member[0].name.removeprefix('./')).open('wb') as dst:
            shutil.copyfileobj(src, dst)
        (stage / 'kirari_backend_tensorrt.so').chmod(0o755)
    for name, digest in LOCAL_BINARIES.items():
        copy(STABLE / name, stage / name)
        verify(stage / name, digest)
    for name, pin in selected.items():
        # Sources vendor uniquement lues, jamais chmod/patchelf/écrites par ce banc. Aucun doublon 1,3 Gio.
        (stage / name).symlink_to(Path(sources[name]['source']).resolve())
        verify(stage / name, pin['sha256'], pin['size'])
    require((stage / 'trtexec').stat().st_mode & 0o100, 'constructeur cloud brut non exécutable')
    for entry in models:
        destination = stage / 'models' / entry
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(MODEL_DIR / entry)
    (stage / 'luts').symlink_to(ROOT / 'data/luts', target_is_directory=True)
    proof = {'run': '46323370063', 'archive': str(archive), 'archive_sha256': engine['sha256'],
             'lock_sha256': sha(lock), 'module_sha256': sha(stage / 'kirari_backend_tensorrt.so'),
             'local_binaries': LOCAL_BINARIES,
             'vendor': {key: {'sha256': value['sha256'], 'size': value['size'],
                              'source': str(Path(sources[key]['source']).resolve())}
                        for key, value in selected.items()},
             'models': {entry: pins[Path(entry).name] for entry in models}, 'stage': str(stage)}
    (out / 'stage-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    verify_stage(out)


if __name__ == '__main__':
    main()
