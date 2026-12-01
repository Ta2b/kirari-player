"""Conserver un test CPU léger, parser réellement les manifestes S1 stock RC11."""
from pathlib import Path
import subprocess,shlex

job=Path(__file__).resolve().parent;root=job.parents[4];base=root/'build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate/src'
build=root/'build/chantier-nvidia/upgrade-11.5-20261130/build';over=job/'overlay/src'
output=job/'contract-test';obj=job/'contract-test.o'
cmd=['g++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',f'-I{over}',f'-I{base}','-c',str(job/'contract_test.cpp'),'-o',str(obj)]
def run(argv,log):
    with (job/log).open('w') as f:
        f.write(shlex.join(argv)+'\n');f.flush();subprocess.run(argv,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
run(cmd,'contract-compile.log')
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','kirari_onnx_info'],text=True).splitlines()[-1]
cmd=shlex.split(line);assert cmd[:2]==[':','&&'] and cmd[-2:]==['&&',':']
args=[];skip=False
for x in cmd[2:-2]:
    if skip:skip=False;continue
    if x=='-o':args+=['-o',str(output)];skip=True;continue
    if x.startswith('-Wl,--dependency-file='):continue
    if x.endswith('onnx_info_main.cpp.o'):args.append(str(obj));continue
    args.append(x)
run(args,'contract-link.log')
folder=root/'build/chantier-nvidia/upgrade-11.5-20261130/combined-11.5/profil/.cache/kirari/modeles'
paths=[next(folder.glob(f'temporalfix_s1*{role}-half-540x960-90deed0d4b672c91.tfixfused')) for role in ('encoder','window')]
run([str(output),*map(str,paths)],'contract-run.log')
print((job/'contract-run.log').read_text().splitlines()[-1])
