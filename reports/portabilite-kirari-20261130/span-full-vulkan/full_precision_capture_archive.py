#!/usr/bin/env python3
"""Lossless evidence archive of candidate captures; XOR against already immutable base, then zstd."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / 'rife-fused-diagnostic/wide-private/motion-b2-private/span-private'
UP = HERE.parents[2] / 'build/chantier-nvidia/upgrade-11.5-20261130'
BASE = UP / 'rife-motion-b2-span-v1/captures'
TEMP = Path('/tmp/kirari-span-full-precision-captures-v4')
PROOF = REPORT / 'retune-full-only-private/quality/result.json'
BASE_PROOF = REPORT / 'cold-quality/result-precision-correction-v2.json'
ARCHIVE = UP / 'span-full-precision-retune-v3/capture-xor-zstd'
MANIFEST = REPORT / 'retune-full-only-private/quality/capture-archive.json'
CHUNK = 4*1024**2


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def xor(a, b):
    need(len(a) == len(b), 'unexpected raw length')
    return np.bitwise_xor(np.frombuffer(a, dtype=np.uint8), np.frombuffer(b, dtype=np.uint8)).tobytes()


def encode(base, candidate, delta):
    with base.open('rb') as a, candidate.open('rb') as b, subprocess.Popen(
        ['zstd', '-q', '-3', '-T1', '-o', str(delta), '-'], stdin=subprocess.PIPE) as z:
        while chunk := a.read(CHUNK):
            z.stdin.write(xor(chunk, b.read(len(chunk))))
        need(not b.read(1), 'candidate extra bytes')
        z.stdin.close()
        need(z.wait() == 0, 'zstd encoder failed')


def reconstruct(base, delta, expected_length, destination=None):
    total = 0
    result = hashlib.sha256()
    with base.open('rb') as a, subprocess.Popen(['zstd', '-qdc', str(delta)], stdout=subprocess.PIPE) as z:
        while chunk := a.read(CHUNK):
            actual = xor(chunk, z.stdout.read(len(chunk)))
            total += len(actual)
            result.update(actual)
            if destination:
                destination.write(actual)
        need(not z.stdout.read(1), 'delta extra bytes')
        need(z.wait() == 0 and total == expected_length, 'zstd decoder/length failed')
    return result.hexdigest()


def archive(release):
    orig = json.loads(BASE_PROOF.read_text())
    candidate = json.loads(PROOF.read_text())
    need(orig['completed'] and candidate['completed'], 'qualification incomplete')
    names = set(orig['raw_sha256'])
    need(names == set(candidate['raw_sha256']) == {p.name for p in TEMP.iterdir()} and len(names) == 5,
         'capture inventory changed')
    need(not ARCHIVE.exists() and not MANIFEST.exists(), 'archive must be fresh')
    for name in sorted(names):
        a = BASE/name; b = TEMP/name
        need(a.is_file() and b.is_file() and not b.is_symlink() and a.stat().st_size == b.stat().st_size,
             'capture size/type changed')
        need(sha(a) == orig['raw_sha256'][name] and sha(b) == candidate['raw_sha256'][name], 'capture identity changed')
    ARCHIVE.mkdir()
    entries = {}
    for name in sorted(names):
        a = BASE/name; b = TEMP/name; delta = ARCHIVE/(name+'.xor.zst')
        encode(a,b,delta)
        n = b.stat().st_size
        reconstructed = reconstruct(a,delta,n)
        need(reconstructed == candidate['raw_sha256'][name], 'reconstruction SHA mismatch')
        need(sha(a) == orig['raw_sha256'][name] and sha(b) == reconstructed, 'capture changed during archive')
        entries[name] = {'base': str(a),'base_sha256': sha(a),'candidate_sha256': reconstructed,
                         'raw_bytes': n,'delta': str(delta),'delta_sha256': sha(delta),'delta_bytes': delta.stat().st_size}
    summary = {'algorithm': 'byte XOR base/candidate, Zstandard level3 T1', 'base_proof_sha256': sha(BASE_PROOF),
               'candidate_proof_sha256': sha(PROOF), 'entries': entries,
               'raw_bytes': sum(e['raw_bytes'] for e in entries.values()),
               'archive_bytes': sum(e['delta_bytes'] for e in entries.values()),
               'all_reconstructed_sha256_exact': True, 'temporary_path': str(TEMP), 'released_temp': False}
    MANIFEST.write_text(json.dumps(summary,indent=2)+'\n')
    if release:
        # Delete only the five owned files, after all five reconstruct and original witnesses are verified.
        need(TEMP.is_dir() and not TEMP.is_symlink() and {p.name for p in TEMP.iterdir()} == names, 'temp changed')
        for name,e in entries.items():
            p = TEMP/name
            need(sha(p) == e['candidate_sha256'] and sha(e['base']) == e['base_sha256'] and
                 sha(e['delta']) == e['delta_sha256'], 'late integrity failure')
        for name in sorted(names):
            (TEMP/name).unlink()
        summary['released_temp'] = True
        MANIFEST.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k != 'entries'}))


def restore(directory):
    manifest = json.loads(MANIFEST.read_text())
    need(sha(BASE_PROOF) == manifest['base_proof_sha256'] and sha(PROOF) == manifest['candidate_proof_sha256'],
         'proof changed')
    need(directory.is_dir() and not any(directory.iterdir()), 'restore target must be an empty existing directory')
    for name,e in manifest['entries'].items():
        base=Path(e['base']); delta=Path(e['delta'])
        need(sha(base)==e['base_sha256'] and sha(delta)==e['delta_sha256'],'source/archive changed')
        with (directory/name).open('xb') as out:
            reconstructed=reconstruct(base,delta,e['raw_bytes'],out)
        need(reconstructed==e['candidate_sha256'] and sha(directory/name)==reconstructed,'restore SHA mismatch')
    print('restored all five candidates with exact SHA')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release-temp', action='store_true')
    p.add_argument('--restore', type=Path)
    a=p.parse_args()
    if a.restore:
        need(not a.release_temp,'restore and release mutually exclusive')
        restore(a.restore)
    else:
        archive(a.release_temp)
