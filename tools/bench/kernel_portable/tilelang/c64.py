"""SPAN Balanced C1 en TileLang. Entrées HWC, poids KRSC, bords nuls, biais FP32 et ReLU."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import tilelang
import tilelang.language as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualifier import differences, digest, essai_exclusif


def layer(width, height, accum):
    # 64 positions, 64 sorties. Les neuf produits utilisent successivement la même tuile de registres.
    @T.prim_func
    def conv(image: T.Tensor((height, width, 64), 'float16'),
             filt: T.Tensor((64, 9, 64), 'float16'), bias: T.Tensor((64,), 'float32'),
             result: T.Tensor((height, width, 64), 'float16')):
        with T.Kernel(T.ceildiv(width, 16), T.ceildiv(height, 4), threads=128) as (bx, by):
            a = T.alloc_shared((64, 64), 'float16')
            b = T.alloc_shared((64, 64), 'float16')
            c = T.alloc_fragment((64, 64), accum)
            T.clear(c)
            for tap in T.serial(9):
                for p, k in T.Parallel(64, 64):
                    y = by * 4 + p // 16 + tap // 3 - 1
                    x = bx * 16 + p % 16 + tap % 3 - 1
                    a[p, k] = T.if_then_else((y >= 0) & (y < height) & (x >= 0) & (x < width),
                                              image[y, x, k], T.float16(0))
                for n, k in T.Parallel(64, 64):
                    b[n, k] = filt[n, tap, k]
                T.gemm(a, b, c, transpose_B=True)
            for p, n in T.Parallel(64, 64):
                y = by * 4 + p // 16
                x = bx * 16 + p % 16
                if y < height and x < width:
                    value = T.cast(c[p, n], 'float32')
                    bounded = T.if_then_else(T.isnan(value), 0.0, T.max(-65504.0, T.min(65504.0, value)))
                    result[y, x, n] = T.cast(T.max(0.0, T.min(65504.0, bounded + bias[n])), 'float16')
    return conv


def qualify(a):
    import torch
    device = torch.cuda.get_device_name()
    if a.gpu and a.gpu not in device:
        raise ValueError(f'GPU inattendu : {device}')
    if a.arch == 'gfx1152':
        properties = torch.cuda.get_device_properties(0)
        if not torch.version.hip or getattr(properties, 'gcnArchName', '').split(':')[0] != a.arch:
            raise ValueError(f'Périphérique ROCm {a.arch} requis')
    elif torch.version.hip or torch.cuda.get_device_capability() != (8, 9):
        raise ValueError('Périphérique CUDA sm_89 requis')
    image = np.fromfile(a.fixture / 'activations.f16', '<f2').reshape(540, 960, 64)
    raw = (a.fixture / 'poids.bin').read_bytes()
    if len(raw) != 73984:
        raise ValueError('Taille de poids incorrecte')
    w = torch.from_numpy(np.frombuffer(raw[:73728], '<f2').reshape(64, 9, 64).copy()).cuda()
    bias = torch.from_numpy(np.frombuffer(raw[73728:], '<f4').copy()).cuda()
    report = {'device': device, 'version': tilelang.__version__, 'accum': a.accum, 'target': a.target,
              'sha256_entree': digest(a.fixture / 'activations.f16'), 'sha256_poids': digest(a.fixture / 'poids.bin'),
              'passages': []}
    for width, height, n in [(31, 17, 4), (960, 540, 32)]:
        x = torch.from_numpy(image[:height, :width].copy()).cuda()
        out = torch.empty_like(x)
        compiled = tilelang.compile(layer(width, height, a.accum), target=a.target, execution_backend='tvm_ffi')
        backend, suffix = ('cuda', 'cu') if a.arch == 'sm_89' else ('hip', 'cpp')
        (a.out / f'{backend}-{width}x{height}-{a.accum}.{suffix}').write_text(compiled.get_kernel_source())
        compiled(x, w, bias, out)
        torch.cuda.synchronize()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
        for start, stop in events:
            start.record()
            compiled(x, w, bias, out)
            stop.record()
        torch.cuda.synchronize()
        times = [start.elapsed_time(stop) * 1000 for start, stop in events]
        ref = a.oracles / f'cuda-direct-{width}x{height}.f16'
        refhash = digest(ref)
        signatures = (row.split(maxsplit=1) for row in (a.oracles / 'SHA256SUMS').read_text().splitlines())
        if not any(sha == refhash and Path(name).name == ref.name for sha, name in signatures):
            raise ValueError('Empreinte de référence incorrecte')
        with tempfile.TemporaryDirectory(dir=a.out) as temp:
            dest = Path(temp) / 'resultat.f16'
            out.cpu().numpy().tofile(dest)
            quality = differences(dest, ref, width, height)
            if any(region['non_finis'] for region in quality.values()):
                raise ValueError('Sortie non finie')
            row = dict(width=width, height=height, gpu_us=times, mediane_us=float(np.median(times)),
                       p95_us=float(np.percentile(times, 95)), qualite=quality, sha256_sortie=digest(dest),
                       sha256_oracle=refhash)
        report['passages'].append(row)
        (a.out / f'rapport-{a.accum}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        print(width, height, row['mediane_us'], row['p95_us'], quality, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--target', required=True, choices=('sm_89', 'gfx1152'))
    ap.add_argument('--accum', choices=('float16', 'float32'), default='float16')
    ap.add_argument('--lower', action='store_true', help='émettre la source du noyau hors ligne')
    ap.add_argument('--fixture', type=Path)
    ap.add_argument('--oracles', type=Path)
    ap.add_argument('--gpu', help='nom du GPU attendu en plus du contrôle de la cible')
    a = ap.parse_args()
    a.arch = a.target
    a.target = {'kind': 'cuda', 'arch': 'sm_89'} if a.arch == 'sm_89' else {'kind': 'hip', 'mcpu': 'gfx1152'}
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.lower and (a.fixture is None or a.oracles is None):
        ap.error('indiquer --fixture et --oracles')
    with essai_exclusif():
        if a.lower:
            from tilelang import tvm
            with tvm.target.Target(a.target) as target:
                lowered = tilelang.lower(layer(960, 540, a.accum), target=target, enable_device_compile=False)
            (a.out / f'c64-{a.accum}-{a.arch}.cpp').write_text(lowered.kernel_source)
        else:
            qualify(a)


if __name__ == '__main__':
    main()
