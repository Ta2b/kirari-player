"""Verify the compiled probe, then run GPU parity only after local authorization."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import probe as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('--local-authorized', action='store_true')
    parser.add_argument('--memcheck', action='store_true')
    args = parser.parse_args()
    build = args.build.resolve()
    p.check(build.parent == p.BUILD and build.name.startswith('gmfss-mixed-splat-'), 'build privé')
    receipt = p.load(build / 'receipt.json')
    binary = build / 'probe'
    p.check(p.sha(binary) == receipt['probe_sha'] and p.sha(HERE / 'consumer.patch') == receipt['patch_sha'],
            'identité du binaire et du correctif')
    if not args.local_authorized:
        subprocess.run([binary], env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, check=True, timeout=10)
        return
    out = build / ('memcheck-v1' if args.memcheck else 'gpu-parity-v1')
    command = [str(binary), '--local-authorized']
    if args.memcheck:
        command = ['compute-sanitizer', '--tool', 'memcheck', '--error-exitcode', '42', *command]
    with p.split.gpu_lock(quiet=False):
        out.mkdir()
        p.graphics_preflight(out)
        p.dump(out / 'argv.json', command)
        with (out / 'run.log').open('x') as log:
            result = subprocess.run(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'},
                                    stdout=log, stderr=subprocess.STDOUT, timeout=90)
        p.dump(out / 'result.json', {'probe_sha': receipt['probe_sha'], 'exit': result.returncode})
        result.check_returncode()
    print((out / 'run.log').read_text().strip())


if __name__ == '__main__':
    main()
