"""Qualification de C1 sur les pilotes autonomes IREE avec des entrées GPU résidentes pour le chronométrage."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qualifier import differences, digest, essai_exclusif


def run(cmd, log):
    log.with_suffix('.sh').write_text(shlex.join([str(v) for v in cmd])+'\n')
    with log.open('w') as stream:
        r = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,timeout=160)
    if r.returncode:
        raise RuntimeError(f'{log.name} (code {r.returncode})')


def qualify(root, fixture, oracles, bin_dir, temp, device, acc, w, h):
    module = root / f'{device}-{acc}-{w}x{h}'
    oracle = oracles/f'cuda-direct-{w}x{h}.f16'
    golden = digest(oracle)
    if golden not in (oracles/'SHA256SUMS').read_text().split():
        raise ValueError(f'Empreinte invalide pour {oracle}')
    src = fixture/'activations.f16'
    with tempfile.TemporaryDirectory(dir=temp) as td:
        folder = Path(td)
        output = folder/'result.bin'
        if w != 960:
            pixels = np.memmap(src,dtype='<u2',mode='r',shape=(540,960,64))
            src = folder/'crop.bin'
            pixels[:h,:w].tofile(src)
        base = [f'--device={device}',f'--module={module / "module.vmfb"}','--function=main',
                f'--input=1x{h}x{w}x64xf16=@{src}']
        with essai_exclusif():
            run([bin_dir/'iree-run-module',*base,f'--output=@{output}'],module/'qualite.log')
        quality = differences(output,oracle,w,h)
        stats = dict(codes=w*h*64,temoin=golden,sortie=digest(output),qualite=quality)
        if w == 960:
            path = module/'chronos.json'
            with essai_exclusif():
                run([bin_dir/'iree-benchmark-module',*base,'--batch_size=1','--benchmark_min_time=8x',
                    '--benchmark_min_warmup_time=0.1','--benchmark_repetitions=5','--benchmark_time_unit=us',
                    '--benchmark_out_format=json',f'--benchmark_out={path}'],module/'benchmark.log')
            samples = [v for v in json.loads(path.read_text())['benchmarks'] if v['run_type']=='iteration']
            stats['temps_module_us'] = [s['real_time'] * {'ns':.001,'us':1,'ms':1000,'s':1e6}[s['time_unit']] for s in samples]
        return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('bin','out','fixture','oracles','temp'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--targets',nargs='+',choices=['cuda','vulkan'],default=['cuda','vulkan'])
    args = p.parse_args()
    root = args.out.resolve()
    path = root/'rapport.json'
    rep = json.loads(path.read_text()) if path.exists() else {}
    failed = False
    for dev in args.targets:
        for acc in ('f16','f32'):
            for w,h in [(31,17),(960,540)]:
                tag=f'{dev}-{acc}-{w}x{h}'
                try:
                    r=qualify(root,args.fixture,args.oracles,args.bin,args.temp,dev,acc,w,h)
                except (RuntimeError,subprocess.TimeoutExpired) as e:
                    r={'erreur':str(e)}
                    failed=True
                rep[tag]=r
                path.write_text(json.dumps(rep,indent=2,ensure_ascii=False)+'\n')
                print(tag, r,flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
