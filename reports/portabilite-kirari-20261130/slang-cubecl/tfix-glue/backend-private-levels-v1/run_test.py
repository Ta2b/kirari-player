"""CPU RED/GREEN : vraie lecture de six manifestes et de leurs quinze pièces authentiques."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
base=up/'rc115-stack-only-candidate/src'
build=up/'build'
corrected=job.parent/'backend-private-corrected-v1/overlay/src'
new=job/'overlay/src'
audit=root/'reports/portabilite-kirari-20261130/tfix-stock-import-20261130/summary.json'


def run(args, logfile, *, check=True):
    with logfile.open('x') as f:
        f.write(shlex.join(args)+'\n');f.flush()
        return subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=check).returncode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('red','green'))
    p.add_argument('--out-name', choices=('green-v2',))
    a=p.parse_args()
    out=job/(a.out_name or a.mode);out.mkdir()
    obj=out/'test.o';binary=out/'test'
    includes=[f'-I{corrected}',f'-I{base}']
    if a.mode=='green':includes[:0]=[f'-I{new}','-DTEST_STOCK_IDENTITY']
    run(['g++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',*includes,
         '-c',str(job/'test_levels.cpp'),'-o',str(obj)],out/'compile.log')
    line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','kirari_onnx_info'],text=True).splitlines()[-1]
    cmd=shlex.split(line);assert cmd[:2]==[':','&&'] and cmd[-2:]==['&&',':']
    args=[];skip=False
    for x in cmd[2:-2]:
        if skip:skip=False;continue
        if x=='-o':args+=['-o',str(binary)];skip=True;continue
        if x.startswith('-Wl,--dependency-file='):continue
        if x.endswith('onnx_info_main.cpp.o'):args.append(str(obj));continue
        args.append(x)
    run(args,out/'link.log')
    cells={r['label']:r for r in json.loads(audit.read_text())['cells']}
    paths=[]
    for level in ('s1','s2','s3'):
        for piece in ('encode','bloc0'):
            name=cells[f'{level}-{piece}-cooperative']['command'][1]
            suffix=f'-{piece}.onnx'
            assert name.endswith(suffix)
            manifest=name.removesuffix(suffix)+'.tfixfused'
            assert Path(manifest).is_file()
            paths.append(manifest)
    log=out/'run.log'
    rc=run([str(binary),*paths],log,check=False)
    if a.mode=='red':assert rc==1 and 'niveau stock authentique refusé' in log.read_text()
    else:assert rc==0 and 'CPU PASS' in log.read_text()
    print(a.mode, 'exit', rc, log.read_text().splitlines()[-1])


if __name__=='__main__':main()
