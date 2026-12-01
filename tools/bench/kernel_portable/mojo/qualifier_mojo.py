"""Mesure d'un noyau C64 compilé par Mojo et comparaison de tous les codes de sortie au stencil natif."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualifier import differences, digest, essai_exclusif


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('module', 'fixture', 'oracles'):
        p.add_argument('--' + arg, type=Path, required=True)
    p.add_argument('--temp', type=Path)
    p.add_argument('--slang-globals', action='store_true', help='ABI Slang, quatre vues et une taille en mémoire constante')
    p.add_argument('--packed-filter', type=Path, help='Fichier de tuiles K×N 16×16 du banc Slang Vulkan')
    args = p.parse_args()
    root = args.module.resolve()
    ptx, = root.glob('*.ptx')
    text = ptx.read_text()
    entry, = re.findall(r'\.visible \.entry (\w+)\(', text)
    opcodes = sorted(set(re.findall(r'mma\.sync\.aligned\.[\w.]+', text)))
    sass = sorted(set(re.findall(r'\bHMMA[\w.]+', (root/'c64.sass').read_text())))
    source = args.fixture / 'activations.f16'
    weights = args.fixture / 'poids.bin'
    layout = 'OHWI' if args.slang_globals else 'OHWI→(HWI)O, avant les mesures'
    manifest = root / 'variante.json'
    variant = json.loads(manifest.read_text()) if manifest.exists() else {}
    if bool(variant.get('packed_filter')) != bool(args.packed_filter):
        raise ValueError('Le format des poids doit correspondre au noyau compilé')
    if args.packed_filter:
        raw = weights.read_bytes()
        packed = np.frombuffer(raw[:73728], dtype='<u2').reshape(4,16,9,4,16).transpose(2,3,0,4,1).copy()
        if packed.tobytes() + raw[73728:] != args.packed_filter.read_bytes():
            raise ValueError('Les tuiles K×N doivent contenir les poids et biais exacts de la fixture')
        weights = args.packed_filter
        layout = '[tap,bloc K,bloc N,K16,N16]'
    cubin = root / 'c64.cubin'
    checksums = set((args.oracles / 'SHA256SUMS').read_text().split())
    results = dict(activation=digest(source), poids=digest(weights), cubin=digest(cubin), ptx=opcodes,
                   sass=sass, graine='aucune', conditionnement_poids=layout, variante=variant, passages=[])
    for i, (w,h,n) in enumerate([(31,17,4), (960,540,32), (960,540,32)]):
        oracle = args.oracles / f'cuda-direct-{w}x{h}.f16'
        if digest(oracle) not in checksums or oracle.stat().st_size != w*h*128:
            raise ValueError(f'Oracle natif incorrect pour {w}×{h}')
        with tempfile.TemporaryDirectory(dir=args.temp) as dirname:
            output = Path(dirname) / 'sortie.f16'
            with essai_exclusif():
                run = subprocess.run([root/'driver', cubin, entry, source, weights, output, str(w), str(h), str(n), *(['--slang-globals'] if args.slang_globals else [])],
                                     capture_output=True, text=True, timeout=160)
            (root/f'passage-{i+1}.log').write_text(run.stdout + run.stderr)
            run.check_returncode()
            rows = [line.split('\t',1) for line in run.stdout.splitlines() if '\t' in line]
            result = dict(taille=[w,h], mesures=n, carte=dict(rows)['device'], temoin=digest(oracle),
                          sortie=digest(output), qualite=differences(output,oracle,w,h))
            for batch in (1,8):
                times = [float(v) for key,v in rows if key == f'gpu_us_{batch}']
                if len(times) != n or not all(0 < us < float('inf') for us in times):
                    raise ValueError('Temps GPU invalides')
                result[f'GPU_us_lot_{batch}'] = dict(mediane=float(np.median(times)), p95=float(np.percentile(times,95)))
            results['passages'].append(result)
            (root/'rapport.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
            print(json.dumps(result,ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
