"""Stage diagnostic CPU uniquement : app levels inchangée, module private4, actifs publics RC11."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
stage=up/'tfix-vulkan-public-catalog-reader-v1'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(ok,why):
    if not ok:raise RuntimeError(why)


def rec(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}


def main():
    prior_path=job.parent/'backend-private-levels-v1/public-libs-stage-receipt.json'
    prior=json.loads(prior_path.read_text());relink=json.loads((job/'relink-receipt.json').read_text())
    source=prior['stages']['levels-diagnostic'];inv=prior['public_assets'];public=Path(source['assets'])
    check(not prior['gpu'] and not relink['gpu'] and source['can_enable_tfix'] and source['abi']==relink['abi'],'ABI/provenance')
    for p in inv.values():check(sha(p['path'])==p['sha256'],'actif public modifié')
    bin=Path(source['bin']['path']);module=Path(relink['outputs']['kirari_backend_vulkan.so']['path'])
    check(sha(bin)==source['bin']['sha256']==relink['unchanged_reader']['sha256'] and
          sha(module)==relink['outputs']['kirari_backend_vulkan.so']['sha256'],'binaire différent')
    check(shutil.disk_usage(up).free>1024**3,'disque insuffisant')
    stage.mkdir()
    for name,src in (('kirari',bin),('kirari_backend_vulkan.so',module)):
        target=stage/name;shutil.copyfile(src,target);target.chmod(0o500);check(sha(target)==sha(src),'copie byte-exact')
    for name in ('lib','luts','models','fonts','kirari.png','engines.lock'):
        src=public/name;check(src.exists(),'actif absent');(stage/name).symlink_to(src,target_is_directory=src.is_dir())
    profile=stage/'cpu-profile';profile.mkdir()
    env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH')}
    env.update(LD_LIBRARY_PATH=str(public/'lib'),HOME=str(profile),XDG_CACHE_HOME=str(profile/'cache'),
               XDG_CONFIG_HOME=str(profile/'config'),XDG_DATA_HOME=str(profile/'data'),XDG_STATE_HOME=str(profile/'state'))
    def run(argv,name):
        p=subprocess.run(argv,env=env,capture_output=True,text=True,timeout=20,check=True)
        with (job/name).open('x') as f:f.write(p.stdout+p.stderr)
        return p.stdout+p.stderr
    libs={}
    for name in ('kirari','kirari_backend_vulkan.so'):
        log=run(['ldd','-r',str(stage/name)],name+'.ldd.log');resolved={}
        check('not found' not in log and 'undefined symbol' not in log,'dépendance/symbole absent')
        for soname,path in re.findall(r'^\s*(\S+)\s+=>\s+(\S+)\s+\(',log,re.M):
            if 'lib/'+soname in inv:
                check(sha(path)==inv['lib/'+soname]['sha256'] and Path(path).resolve()==(public/'lib'/soname).resolve(),'lib RC11 différente')
                resolved[soname]=sha(path)
        check(resolved==source['ldd'][name],'ensemble librairies publiques différent');libs[name]=resolved
    check(run([str(stage/'kirari'),'--version'],'reader.version.log').strip()==source['version'],'version différente')
    code=('import ctypes,os,sys,json; d=ctypes.CDLL(sys.argv[1],mode=os.RTLD_NOW|os.RTLD_LOCAL); '
          'd.kirari_backend_abi.restype=ctypes.c_int; d.kirari_backend_layout.restype=ctypes.c_uint64; '
          'print(json.dumps({"abi":d.kirari_backend_abi(),"layout":format(d.kirari_backend_layout(),"016x")}))')
    abi=json.loads(run([sys.executable,'-c',code,str(stage/'kirari_backend_vulkan.so')],'reader.abi.log'))
    check(abi==relink['abi'] and all(sha(p['path'])==p['sha256'] for p in inv.values()),'ABI/actifs modifiés')
    result={'gpu':False,'scope':'diagnostic only, public libraries; private4 fixed/tuned never renamed',
            'prior_stage_sha256':sha(prior_path),'relink_sha256':sha(job/'relink-receipt.json'),
            'stage':str(stage),'public_assets':str(public),'module':rec(stage/'kirari_backend_vulkan.so'),
            'reader':rec(stage/'kirari'),'abi':abi,'ldd':libs}
    with (job/'stage-reader-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU PASS private4 stage, exact diagnostic executable and public libraries, ABI66')


if __name__=='__main__':main()
