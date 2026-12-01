"""Deux bundles privés signés par la seule clé de test du lecteur relié."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib


root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
up = root / 'build/chantier-nvidia/upgrade-11.5-20261130'
work = Path('/tmp/kirari-115-cert-fixture-20261130')
key = work / 'test-ed25519.pem'
metadata = json.loads((work / 'qualification.json').read_text())
assert metadata['tag'] == 'v0.13.0'
assert metadata['test_module_sha256'] == 'bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4'
assert key.is_file() and not key.is_symlink() and key.stat().st_mode & 0o077 == 0


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


for kind, identity, cache, expected in (
    ('gmfss', up / 'gmfss-strict-import-cpu/identity-verified.txt',
     up / 'gmfss-strict-import-cpu/import-cache', '139c63b23b9d87bd1d93e5994fd0a8240fab180bb8024df62cf7d70721b5f36a'),
    ('drba', up / 'drba-cert-abi-run/identity.log',
     up / 'drba-cert-abi-run/import-cache', '17d405f5e76b44230be004cf35e8d0a61c11d4f3ed356d849ec391fe6ef4104d'),
):
    ids = dict(line.split('=', 1) for line in identity.read_text().splitlines() if '=' in line)
    local = cache / Path(ids['LOCAL']).name
    name = ids['PORTABLE']
    assert sha(local) == expected
    assert (local.with_name(local.name + '.sha256')).read_text().split()[0] == expected
    out = work / f'{kind}-bundle'
    assert not out.exists()
    subprocess.run([sys.executable, str(up / 'src/tools/release/make_prebuilt_bundle.py'), 'create', '--tag', metadata['tag'],
                    '--out', str(out), f'{name}={local}'], check=True)
    manifest = out / 'plans.toml'
    plans = tomllib.loads(manifest.read_text())['plan']
    assert len(plans) == 1 and plans[0]['name'] == name and plans[0]['sha256'] == expected
    assert sha(out / name) == expected
    signature = subprocess.check_output(['openssl', 'pkeyutl', '-sign', '-rawin', '-inkey', str(key), '-in', str(manifest)])
    assert len(signature) == 64
    (out / 'plans.toml.sig').write_text(signature.hex() + '\n', encoding='ascii')
    print(f'{kind} fixture test-only : {name} ({local.stat().st_size} octets), plan {expected}, manifeste {sha(manifest)}')
