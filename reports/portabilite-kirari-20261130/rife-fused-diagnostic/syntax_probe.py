#!/usr/bin/env python3
"""CPU syntax check only. Build wrapper/header overlay in isolated RAM scratch."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

root = Path(__file__).resolve().parents[3]
here = Path(__file__).resolve().parent
u = root / 'build/chantier-nvidia/upgrade-11.5-20261130'
candidate = u / 'rc115-stack-only-candidate'
db = json.loads((u / 'build/compile_commands.json').read_text())
entry = next(e for e in db if e['file'].endswith('/rife_fused_chain_test.cpp'))
parser = argparse.ArgumentParser()
parser.add_argument('--binary', type=Path, help='optional new /dev/shm binary; never executed')
args_cli = parser.parse_args()
if args_cli.binary is not None:
    assert args_cli.binary.is_absolute() and str(args_cli.binary).startswith('/dev/shm/')
    assert not args_cli.binary.exists()
header_rel = Path('gpu/vulkan/backend/rife_fused_engine.h')
needle = '  std::uint64_t encodes() const { return encodes_; }'
declaration = '  std::vector<std::pair<std::string, Tensor>> diagnostic_stages() const;'
header = (candidate / 'src' / header_rel).read_text()
assert header.count(needle) == 1
with tempfile.TemporaryDirectory(prefix='kirari-rife-stage-syntax-', dir='/dev/shm') as t:
    d = Path(t)
    overlay = d / header_rel
    overlay.parent.mkdir(parents=True)
    overlay.write_text(header.replace(needle, needle + '\n' + declaration))
    src = d / 'probe.cpp'
    src.write_text(f'#include "{candidate / "tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n'
                   f'#include "{here / "stage_probe.inc"}"\n')
    raw = shlex.split(entry['command'])
    args = [raw[0], '-I' + str(d), '-I' + str(candidate / 'tests/unit/vk_backend')]
    i = 1
    while i < len(raw):
        a = raw[i]
        if a == '-o':
            i += 2
            continue
        if a == '-c':
            i += 1
            continue
        if a != entry['file']:
            args.append(a.replace(str(u / 'src/src'), str(candidate / 'src'))
                         .replace(str(u / 'src/tests/support'), str(candidate / 'tests/support')))
        i += 1
    if args_cli.binary is None:
        args += ['-fsyntax-only', str(src)]
        subprocess.run(args, check=True, cwd=entry['directory'])
        print('syntax-only RC11 candidate: OK (no GPU, no objects)')
    else:
        # Existing static target with precisely matching core source; replace one test object only.
        for rel in ('src/gpu/vulkan/backend/rife_fused_engine.cpp', 'src/gpu/vulkan/backend/net_build.cpp',
                    'src/gpu/vulkan/compute/queue.cpp', 'src/gpu/vulkan/compute/memory.cpp',
                    'tests/unit/vk_backend/backend_rig.cpp', 'tests/unit/vk_backend/rife_fused_chain_test.cpp'):
            assert (u / 'src' / rel).read_bytes() == (candidate / rel).read_bytes(), rel
        obj = d / 'probe.o'
        args += ['-O1', '-c', str(src), '-o', str(obj)]
        subprocess.run(args, check=True, cwd=entry['directory'])
        lines = subprocess.check_output(['ninja', '-t', 'commands', 'kirari_vk_backend_tests'],
                                        text=True, cwd=entry['directory']).splitlines()
        link = shlex.split(lines[-1])
        assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':']
        link = link[2:-2]
        old = 'tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/rife_fused_chain_test.cpp.o'
        assert link.count(old) == 1
        link = [str(obj) if a == old else a for a in link if not a.startswith('-Wl,--dependency-file=')]
        outidx = link.index('-o') + 1
        assert link[outidx] == 'tests/unit/vk_backend/kirari_vk_backend_tests'
        link[outidx] = str(args_cli.binary)
        subprocess.run(link, check=True, cwd=entry['directory'])
        print('linked diagnostic only:', args_cli.binary, hashlib.sha256(args_cli.binary.read_bytes()).hexdigest())
