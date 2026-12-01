"""Relie expérimentalement le module 11.5 en remplaçant un seul membre CUDA.

Pas un build distribuable : le digest de configuration produit n'est pas régénéré.
Le témoin, les caches actifs et l'arbre CMake source ne sont jamais modifiés.
"""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
BUILD = UP / 'build'
OUT = Path(__file__).resolve().parent / 'conf-product-candidate'
BACKEND = 'src/gpu/cuda/backend'
MEMBER = 'tfix_blend_kernels.cu.o'
ARCHIVE = f'{BACKEND}/libkirari_backend_tensorrt_kernels.a'
MODULE = f'{BACKEND}/kirari_backend_tensorrt.so'
DEP = f'-Wl,--dependency-file={BACKEND}/CMakeFiles/kirari_backend_tensorrt.dir/link.d'
STOCK_SHA = 'bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def archive_members(path):
    names = subprocess.check_output(['ar', 't', str(path)], text=True).splitlines()
    assert len(names) == len(set(names)) and names.count(MEMBER) == 1
    return names


def main():
    assert sha(BUILD / MODULE) == STOCK_SHA
    private = OUT / 'link'
    assert not private.exists()
    private.mkdir()
    archive = private / Path(ARCHIVE).name
    obj = private / MEMBER
    module = private / Path(MODULE).name
    original_archive = BUILD / ARCHIVE
    original_digest = sha(original_archive)
    before = archive_members(original_archive)
    subprocess.run(['cp', '--reflink=always', str(original_archive), str(archive)], check=True)
    subprocess.run(['cp', '--reflink=always', str(OUT / 'separable.o'), str(obj)], check=True)
    subprocess.run(['ar', 'r', str(archive), str(obj)], check=True)
    assert archive_members(archive) == before
    payload = subprocess.check_output(['ar', 'p', str(archive), MEMBER])
    assert hashlib.sha256(payload).hexdigest() == sha(obj)
    # Vérification octet par octet de tous les autres membres; jamais de nouvelle route cachée.
    for name in before:
        if name == MEMBER:
            continue
        a = subprocess.check_output(['ar', 'p', str(original_archive), name])
        b = subprocess.check_output(['ar', 'p', str(archive), name])
        assert a == b, name
    lines = subprocess.check_output(['/home/ta2b/.local/bin/ninja', '-C', str(BUILD),
                                     '-t', 'commands', MODULE], text=True).splitlines()
    cmd = shlex.split(lines[-1])
    assert cmd[:3] == [':', '&&', '/usr/bin/c++'] and cmd[-2:] == ['&&', ':']
    cmd = cmd[2:-2]
    assert cmd.count(MODULE) == cmd.count(ARCHIVE) == cmd.count(DEP) == 1
    assert cmd[cmd.index(MODULE) - 1] == '-o'
    cmd[cmd.index(MODULE)] = str(module)
    cmd[cmd.index(ARCHIVE)] = str(archive)
    cmd[cmd.index(DEP)] = f'-Wl,--dependency-file={private / "link.d"}'
    assert str(BUILD / MODULE) not in cmd and MODULE not in cmd and ARCHIVE not in cmd
    (private / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')
    with (private / 'link.log').open('w') as log:
        subprocess.run(cmd, cwd=BUILD, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert sha(BUILD / MODULE) == STOCK_SHA and sha(original_archive) == original_digest
    proof = {'stock_module_sha256': STOCK_SHA, 'candidate_module_sha256': sha(module),
             'stock_archive_sha256': original_digest, 'candidate_archive_sha256': sha(archive),
             'candidate_object_sha256': sha(obj), 'other_archive_members_identical': len(before) - 1,
             'private_module': str(module), 'distributable': False}
    (private / 'proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
