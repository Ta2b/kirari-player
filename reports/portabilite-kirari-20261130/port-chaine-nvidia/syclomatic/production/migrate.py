#!/usr/bin/env python3
"""Essaie les unités CUDA du lecteur sans les modifier ni les exécuter."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

out = Path(__file__).resolve().parent
repo = out.parents[4]
build = repo / 'build/chantier-nvidia'
tool = build / 'portable-syclomatic-pool-20261130/tool'
cuda_headers = build / 'portable-syclomatic-pool-20261130/cuda12/include'
acpp = build / 'portable-adaptivecpp-vulkan-source-v1/install-vulkan-ce-v1/bin/acpp'
dpcpp = build / 'portable-toolchains-v1/dpcpp/bin/icpx'
src = repo / 'src'
units = (
    'span_native16', 'span_fp8_net48', 'rife_native_net', 'rife_native_pick',
    'tfix_native_net', 'drba_tail_native', 'gmfss_conv_plan', 'gmfss_ifnet_native',
    'gmfss_pair_native_net', 'gmflow_backbone_net', 'gmflow_convex_net', 'gmflow_mlp_net',
)

def run(label, argv, dst):
    args = list(map(str, argv))
    log = dst / f'{label}.log'
    with log.open('wb') as stream:
        result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, cwd=repo, check=False)
    return {
        'argv': args, 'exit': result.returncode, 'log': str(log.relative_to(out)),
        'sha256': hashlib.sha256(log.read_bytes()).hexdigest(),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--portable-options', action='store_true')
    parser.add_argument('--additional', action='store_true')
    args = parser.parse_args()
    campaign = out / 'portable-options' if args.portable_options else out
    if args.additional:
        campaign = out / 'specializations'
    campaign.mkdir(exist_ok=True)
    selected = ('tfix_head', 'rife_native_glue', 'rife_native_finish') if args.additional else units
    receipt = {'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(), 'units': {}}
    for unit in selected:
        source = src / 'gpu/cuda/backend' / f'{unit}.cu'
        if not source.is_file():
            raise FileNotFoundError(source)
        dst = campaign / unit
        dst.mkdir(exist_ok=True)
        translated = dst / 'translated'
        include_overlay = build / 'upgrade-11.5-20261130/span-vertical-port/syclomatic/curand-headers'
        cuda_options = []
        migration_options = []
        if args.portable_options or args.additional:
            migration_options = ['--no-dpcpp-extensions=all']
            cuda_options = ['-I', src.parent / 'third_party/cutlass/include',
                            '-I', build / 'upgrade-11.5-20261130/src/third_party/cutlass/include',
                            '-I', '/opt/cuda/include/cccl']
        commands = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
        commands['migration'] = run('dpct', [
            tool / 'bin/dpct', *migration_options, f'--in-root={src}', f'--out-root={translated}',
            f'--cuda-include-path={cuda_headers}', source, '--', '-std=c++20',
            '-nocudalib', '-I', src, '-I', include_overlay, *cuda_options,
        ], dst)
        generated = translated / 'gpu/cuda/backend' / f'{unit}.dp.cpp'
        if generated.exists():
            commands['translation_sha256'] = hashlib.sha256(generated.read_bytes()).hexdigest()
            for name, compiler, extra in [('acpp-syntax', acpp, ['--acpp-targets=generic']), ('dpcpp-syntax', dpcpp, ['-fsycl'])]:
                commands[name] = run(name, [
                    compiler, *extra, '-O2', '-std=c++20', '-I', tool / 'include',
                    '-I', translated, '-I', src, *cuda_options, '-fsyntax-only', generated,
                ], dst)
        receipt['units'][unit] = commands
        (campaign / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(unit, {name: entry['exit'] for name, entry in commands.items() if isinstance(entry, dict)}, flush=True)

if __name__ == '__main__':
    main()
