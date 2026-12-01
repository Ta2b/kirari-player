"""Contrôle hors réseau des petits fichiers téléchargés de la RC11 (aucune clé privée)."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib


TAG = 'v0.13.0-rc.11'
COMMIT = 'fb6b1b58d4d3054904bbaff3ec60e23b322b2168'
VERSION = '11.5.0.63'
ENGINE_TAGS = {'linux': 'trt-ade577c98c9a', 'windows': 'trt-win-60effdd40c25'}
APP_FILES = {'kirari-linux-x64.tar.gz', 'kirari-linux-x86_64.AppImage',
             'kirari-windows-x64.zip', 'kirari-windows-x64-setup.exe'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature_matches(index, signature, cmake_source):
    text = signature.read_text().strip()
    require(re.fullmatch(r'[0-9a-fA-F]{128}', text), 'signature Ed25519 invalide')
    keys = re.findall(r'^set\(KIRARI_UPDATE_PUBKEY(?:_BACKUP)? "([0-9a-f]{64})"', cmake_source.read_text(), re.M)
    require(keys, 'aucune clé publique du lecteur')
    with tempfile.TemporaryDirectory(prefix='kirari-index-verify-') as directory:
        key, sig = Path(directory) / 'public.der', Path(directory) / 'signature.bin'
        sig.write_bytes(bytes.fromhex(text))
        for value in keys:
            key.write_bytes(bytes.fromhex('302a300506032b6570032100' + value))
            result = subprocess.run(['openssl', 'pkeyutl', '-verify', '-pubin', '-inkey', str(key), '-keyform', 'DER',
                                     '-rawin', '-in', str(index), '-sigfile', str(sig)], stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, timeout=6)
            if result.returncode == 0:
                return True
    return False


def canonical(entries):
    return sorted(json.dumps(x, sort_keys=True) for x in entries)


def asset_map(entries):
    result = {item['name']: item for item in entries}
    require(len(result) == len(entries), 'noms d’artefacts dupliqués')
    return result


def sums(dir_, names, assets):
    found = {}
    for list_name in names:
        for line in (dir_ / list_name).read_text().splitlines():
            match = re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)', line)
            require(match, f'ligne d’empreinte illisible : {list_name}')
            digest, name = match.groups()
            require(name not in found or found[name] == digest.lower(), 'deux empreintes contradictoires')
            found[name] = digest.lower()
    for name in APP_FILES:
        asset = assets[name]
        require(asset['size'] > 0 and asset['digest'] == 'sha256:' + found.get(name, ''), f'archive lecteur différente : {name}')


def audit(dir_, source, engine_receipts):
    require(subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip() == COMMIT,
            'source du candidat différente')
    tag = json.loads((dir_ / 'tag.json').read_text())
    require(tag['ref'] == f'refs/tags/{TAG}' and tag['object']['sha'] == COMMIT and tag['object']['type'] == 'commit',
            'tag différent')
    release = json.loads((dir_ / 'release.json').read_text())
    require(release['tag_name'] == TAG and release['prerelease'] is True and release['draft'] is False, 'préversion non publiée')
    assets = asset_map(release['assets'])
    for name in ('engines-nvidia.lock', 'engines-nvidia.lock.sig', 'SHA256SUMS', 'SHA256SUMS-windows.txt'):
        path = dir_ / name
        require(assets[name]['size'] == path.stat().st_size and assets[name]['digest'] == 'sha256:' + file_digest(path),
                f'empreinte ou taille du petit fichier différente : {name}')
    index = dir_ / 'engines-nvidia.lock'
    require(signature_matches(index, dir_ / 'engines-nvidia.lock.sig', source / 'src/app/CMakeLists.txt'),
            'signature de l’index non authentique')
    locked = tomllib.loads(index.read_text())
    require(locked['tag'] == TAG and locked['version'] == 1, 'index d’une autre version')
    engines = {entry['platform']: entry for entry in locked['engine']}
    require(set(engines) == set(ENGINE_TAGS) and len(locked['engine']) == len(engines), 'index moteur incomplet')
    vendors = []
    for platform, engine_tag in ENGINE_TAGS.items():
        proof = json.loads((engine_receipts / engine_tag / 'github.json').read_text())
        require(proof['tag_name'] == engine_tag and proof['draft'] is False, 'archive du moteur non publiée')
        name = f'kirari-engine-tensorrt-{platform}-x64.tar.gz'
        asset = asset_map(proof['assets'])[name]
        entry = engines[platform]
        require(entry['id'] == 'tensorrt' and entry['version'] == VERSION and entry['url'] == asset['browser_download_url']
                and entry['size'] == asset['size'] and 'sha256:' + entry['sha256'] == asset['digest'],
                f'moteur {platform} différent du paquet construit')
        vendors += tomllib.loads((source / f'tools/release/nvidia-vendor/tensorrt-{platform}-x64.lock').read_text())['vendor_file']
    require(canonical(locked['vendor_file']) == canonical(vendors), 'verrous NVIDIA différents de la source')
    sums(dir_, ('SHA256SUMS', 'SHA256SUMS-windows.txt'), assets)
    return {'tag': TAG, 'commit': COMMIT, 'signed_index': file_digest(index), 'engine_version': VERSION,
            'engine_platforms': sorted(engines), 'vendor_entries': len(vendors), 'application_assets': sorted(APP_FILES),
            'scope': 'signature et métadonnées de publication ; archives volumineuses non redéchargées, aucune exécution Windows GPU'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('small_files', type=Path)
    p.add_argument('source', type=Path)
    p.add_argument('engine_receipts', type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.small_files, args.source, args.engine_receipts), ensure_ascii=False, indent=2))
