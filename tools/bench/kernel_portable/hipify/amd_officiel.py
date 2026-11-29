"""Compile chaque conversion brute avec la distribution officielle ROCm, en ciblant la Radeon 860M."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"zml"))
from serie import essai_exclusif


def compile_projects(rocm, result):
    compiler = rocm / "lib/llvm/bin/clang++"
    version = subprocess.check_output([compiler,"--version"],text=True).splitlines()[0]
    report = {"compilateur":version}
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        # Contrôle du frontal, des en-têtes FP16 et des bibliothèques de l'appareil.
        control=tmp/"temoin.hip"
        control.write_text('#include <hip/hip_runtime.h>\n#include <hip/hip_fp16.h>\n'
                           'extern "C" __global__ void demi(__half* x) {\n'
                           '  int i = blockDim.x * blockIdx.x + threadIdx.x; x[i]=__hadd(x[i], x[i]);\n}\n')
        for label in ('temoin','perl','clang'):
            tree=result/label
            src=control if label=='temoin' else tree/'direct.cu'
            output=tmp/(label+'.hsaco')
            command=[compiler,'-x','hip','-std=c++20','-O3','--offload-arch=gfx1152','--offload-device-only',
                     f'--rocm-path={rocm}',f'-I{tree}',src,'-o',output]
            proc=subprocess.run(command,capture_output=True,text=True)
            log=result/f'{label}-amd-officiel.log'
            log.write_text(proc.stdout+proc.stderr)
            errors=[line.split(' error: ',1)[1] for line in log.read_text().splitlines() if ' error: ' in line]
            report[label]={"code":proc.returncode,"arguments":list(map(str,command)),"diagnostics":errors}
            if proc.returncode==0:
                if output.read_bytes()[:4] != b"\x7fELF":
                    targets=subprocess.check_output(['clang-offload-bundler','-type=o','-input='+str(output),'-list'],text=True)
                    target,=[v for v in targets.splitlines() if 'gfx1152' in v]
                    binary=tmp/(label+'-device.hsaco')
                    subprocess.run(['clang-offload-bundler','-type=o','-unbundle','-targets='+target,
                                    '-input='+str(output),'-output='+str(binary)],check=True)
                    output=binary
                header=subprocess.check_output(['llvm-readelf','-h',output],text=True)
                if 'gfx1152' not in header: raise ValueError(f'architecture inattendue pour {label}')
                (result/(label+'-amd-officiel.hsaco')).write_bytes(output.read_bytes())
            elif label=='temoin': raise RuntimeError(log.read_text())
    (result/'amd-officiel.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print({k:v['diagnostics'][:5] for k,v in report.items() if isinstance(v,dict)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rocm",type=Path);p.add_argument("resultats",type=Path)
    args=p.parse_args()
    with essai_exclusif():compile_projects(args.rocm.resolve(),args.resultats.resolve())
