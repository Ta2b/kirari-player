"""Construit les modules C1 à partir de la vraie convolution et certifie poids et biais contre la fixture."""
import argparse
from pathlib import Path
import re
import subprocess
import shlex

import numpy as np


def module(source, weights, width, height, acc):
    m = source.read_text()
    filt = re.search(r'dense<"0x([0-9A-Fa-f]+)"> : tensor<64x3x3x64xf16>', m)[1]
    bias = re.search(r'dense<\[([^\]]+)\]> : tensor<64xf32>', m)[1]
    if bytes.fromhex(filt) + np.fromstring(bias, dtype='<f4', sep=',').tobytes() != weights.read_bytes():
        raise ValueError('Poids ou biais SDK différents du témoin natif')
    conv = next(s.strip().split(' loc(')[0] for s in m.splitlines() if 'stablehlo.convolution' in s)
    t = f'tensor<1x{height}x{width}x64xf16>'
    f = t.replace('f16', 'f32')
    conv = conv.replace('tensor<1x540x960x64xf16>', t).replace('%1 =','%conv =').replace('%arg0','%input').replace('%cst_0','%filter')
    prefix = f'''module @span_c1 {{
  func.func @main(%input: {t}) -> {t} {{
    %filter = stablehlo.constant dense<"0x{filt}"> : tensor<64x3x3x64xf16>
    %bias = stablehlo.constant dense<[{bias}]> : tensor<64xf32>
'''
    if acc == 'f32':
        conv = conv.split(' -> ')[0] + ' -> ' + f
        total = '%conv'
    else:
        total = '%sum'
    operations = [conv]
    if acc == 'f16':
        operations.append(f'%sum = stablehlo.convert %conv : ({t}) -> {f}')
    operations += [f'%b = stablehlo.broadcast_in_dim %bias, dims = [3] : (tensor<64xf32>) -> {f}',
                   '%lo = stablehlo.constant dense<-6.550400e+04> : tensor<f32>',
                   '%hi = stablehlo.constant dense<6.550400e+04> : tensor<f32>',
                   '%zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>',
                   f'%zeros = stablehlo.broadcast_in_dim %zero, dims = [] : (tensor<f32>) -> {f}',
                   f'%valid = stablehlo.compare EQ, {total}, {total}, FLOAT : ({f}, {f}) -> {f.replace("f32", "i1")}',
                   f'%clean = stablehlo.select %valid, {total}, %zeros : {f.replace("f32", "i1")}, {f}',
                   f'%bounded = stablehlo.clamp %lo, %clean, %hi : (tensor<f32>, {f}, tensor<f32>) -> {f}',
                   f'%added = stablehlo.add %bounded, %b : {f}',
                   f'%relu = stablehlo.clamp %zero, %added, %hi : (tensor<f32>, {f}, tensor<f32>) -> {f}',
                   f'%out = stablehlo.convert %relu : ({f}) -> {t}', f'return %out : {t}']
    return prefix + ''.join('    '+s+'\n' for s in operations) + '  }\n}\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('source','fixture','out','bin'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--targets',nargs='+',choices=['cuda','vulkan','rocm','metal','rocm-gfx11','vulkan-gfx1152','vulkan-rdna3','rocm-hal'],default=['cuda','vulkan','rocm-hal'])
    args = p.parse_args()
    build = {'cuda':['--iree-hal-target-backends=cuda','--iree-cuda-target=sm_89'],
             'vulkan':['--iree-hal-target-backends=vulkan-spirv','--iree-vulkan-target=sm_89'],
             'rocm':['--iree-hal-target-backends=rocm','--iree-rocm-target=gfx1152'],
             'rocm-hal':['--iree-hal-target-device='+' '.join(Path(__file__).with_name('gfx1152.hal').read_text().split())],
             'rocm-gfx11':['--iree-hal-target-backends=rocm','--iree-rocm-target=gfx11-generic'],
             'vulkan-gfx1152':['--iree-hal-target-backends=vulkan-spirv','--iree-vulkan-target=gfx1152'],
             'vulkan-rdna3':['--iree-hal-target-backends=vulkan-spirv','--iree-vulkan-target=rdna3'],
             'metal':['--iree-hal-target-backends=metal-spirv','--iree-metal-target-platform=macos']}
    failed = False
    for acc in ('f16','f32'):
        for w,h in [(31,17),(960,540)]:
            args.out.mkdir(parents=True,exist_ok=True)
            path = args.out / f'c1-{acc}-{w}x{h}.mlir'
            path.write_text(module(args.source,args.fixture/'poids.bin',w,h,acc))
            for name in args.targets:
                if name not in ('cuda','vulkan') and w != 960:
                    continue
                dest = args.out / f'{name}-{acc}-{w}x{h}'
                dest.mkdir(exist_ok=True)
                cmd = [args.bin/'iree-compile',path,'--iree-input-type=stablehlo',*build[name],
                       '--iree-hal-dump-executable-files-to='+str(dest),'-o',dest/'module.vmfb']
                (dest/'commande.sh').write_text(shlex.join([str(v) for v in cmd])+'\n')
                with (dest/'compilation.log').open('w') as stream:
                    run = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
                failed |= run.returncode != 0
                print(name,acc,w,h,run.returncode,flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
