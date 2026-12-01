"""Déduplique des fichiers générés anciens du chantier, sans suppression ni changement d'octets.

Rapport d'abord. Les couples exacts sont corroborés par SHA et par le noyau Btrfs.
N'examine jamais le profil utilisateur, ses vidéos ou le chantier 11.5 actif.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile

BASE = Path(__file__).resolve().parents[2] / 'build/chantier-nvidia'
MIN = 16 << 20
GROUP = re.compile(r'(release-stable[-\w]*|lot[023]-[-.\w]+|nvof-nia[-.\w]+)')
MODULE_PAIRS = (('b4549681', '4b7e15a6'), ('250f0e32', '06f4fa9f'))


def paths():
    for folder in BASE.iterdir():
        if not folder.is_dir() or folder.is_symlink() or not GROUP.fullmatch(folder.name):
            continue
        for p in folder.rglob('*'):
            try:
                info = p.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_size >= MIN and p.resolve() == p:
                yield p, info


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sample(p):
    with p.open('rb') as f:
        prefix = f.read(32768)
        f.seek(-32768, 2)
        return hashlib.sha256(prefix + f.read()).digest()


def duplicates():
    by_size = defaultdict(list)
    for p, info in paths():
        by_size[info.st_size].append((p, info))
    for size, members in sorted(by_size.items(), reverse=True):
        if len(members) < 2:
            continue
        by_sample = defaultdict(list)
        for p, info in members:
            by_sample[sample(p)].append((p, info))
        for candidates in by_sample.values():
            if len(candidates) < 2:
                continue
            by_sha = defaultdict(list)
            for p, info in candidates:
                by_sha[sha(p)].append((p, info))
            for digest, same in by_sha.items():
                inode = set()
                exact = []
                for p, info in sorted(same):
                    if (info.st_dev, info.st_ino) not in inode:
                        exact.append(p)
                    inode.add((info.st_dev, info.st_ino))
                for dst in exact[1:]:
                    yield exact[0], dst, size, digest


def exclusive(path):
    # --raw n'est pas fourni par toutes les versions ; afficher sans estimer le gain physique.
    return subprocess.check_output(['btrfs', 'filesystem', 'du', '-s', str(path)], text=True).splitlines()[-1]


def replace_verified(src, dst, digest, ranges=()):
    src_info, dst_info = src.stat(), dst.stat()
    if dst_info.st_nlink != 1 or (dst_info.st_uid, dst_info.st_gid) != (os.getuid(), os.getgid()):
        return False
    assert sha(dst) == digest and src_info.st_size == dst_info.st_size and src_info.st_dev == dst_info.st_dev
    assert src.resolve() == src and dst.resolve() == dst
    fd, temporary = tempfile.mkstemp(prefix='.bench-reflink-', dir=dst.parent)
    os.close(fd)
    tmp = Path(temporary)
    try:
        subprocess.run(['cp', '--reflink=always', str(dst if ranges else src), str(tmp)], check=True)
        if ranges:
            assert not any(c.isspace() for c in str(src))
            for start, length in ranges:
                result = subprocess.check_output(['xfs_io', '-c', f'reflink {src} {start} {start} {length}', str(tmp)],
                                                 text=True, stderr=subprocess.STDOUT)
                assert not re.search(r'error|invalid|failed|not supported', result, re.I), result
        shutil.copystat(dst, tmp, follow_symlinks=False)
        assert sha(tmp) == digest and sha(dst) == digest
        assert dst.stat().st_ino == dst_info.st_ino and dst.stat().st_mtime_ns == dst_info.st_mtime_ns
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    assert sha(dst) == digest
    return True


def identical_ranges(src, dst):
    assert src.stat().st_size == dst.stat().st_size
    block = os.statvfs(dst).f_frsize
    with src.open('rb') as a, dst.open('rb') as b, mmap.mmap(a.fileno(), 0, access=mmap.ACCESS_READ) as x, mmap.mmap(b.fileno(), 0, access=mmap.ACCESS_READ) as y:
        start = None
        end = len(x) // block * block
        for i in range(0, end, block):
            if x[i:i + block] == y[i:i + block]:
                if start is None:
                    start = i
            elif start is not None:
                yield start, i - start
                start = None
        if start is not None:
            yield start, end - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true', help='partager les seuls extents vérifiés sans changer les fichiers')
    p.add_argument('--partial-modules', action='store_true', help='examiner seulement deux anciens couples de modules à pages communes')
    a = p.parse_args()
    if a.partial_modules:
        for first, second in MODULE_PAIRS:
            src, dst = [BASE / f'release-stable-{x}/kirari_backend_tensorrt.so' for x in (first, second)]
            ranges = tuple(identical_ranges(src, dst))
            digest = sha(dst)
            print(json.dumps({'source': str(src), 'target': str(dst), 'same_pages_bytes': sum(n for _, n in ranges),
                              'ranges': len(ranges), 'sha256': digest, 'before': exclusive(dst)}), flush=True)
            if a.apply and ranges and replace_verified(src, dst, digest, ranges):
                print(json.dumps({'target': str(dst), 'after': exclusive(dst)}), flush=True)
        return
    for src, dst, size, digest in duplicates():
        before = exclusive(dst)
        print(json.dumps({'source': str(src), 'target': str(dst), 'logical_bytes': size,
                          'sha256': digest, 'before': before}, ensure_ascii=False), flush=True)
        if not a.apply or before.split()[1] == '0.00B':
            continue
        assert sha(src) == digest
        if replace_verified(src, dst, digest):
            print(json.dumps({'target': str(dst), 'after': exclusive(dst)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
