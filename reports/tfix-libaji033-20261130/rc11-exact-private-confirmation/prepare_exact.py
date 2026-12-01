#!/usr/bin/env python3
"""RC11 exact 11.5 : deux relinks CPU instrumentés p99, seul membre CUDA conf diffère."""
import ctypes
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent;LAB=HERE.parent;ROOT=HERE.parents[2]
UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BUILD=UP/'build';OLD=UP/'src';BASE=UP/'rc115-stack-only-candidate'
STAGE=UP/'cert-exact-stage/stage';CAND=LAB/'conf-product-candidate';OUT=HERE/'prepared'
BACKEND='src/gpu/cuda/backend';MODULE=BACKEND+'/kirari_backend_tensorrt.so';ARCHIVE=BACKEND+'/libkirari_backend_tensorrt_kernels.a'
GMFSS=BACKEND+'/tensorrt_gmfss_fused.cpp';TIMING=BACKEND+'/gpu_timing.cpp';CUDA=BACKEND+'/tfix_blend_kernels.cu';HEADER=BACKEND+'/tfix_conf_filter_tile.cuh'
MEMBER=Path(CUDA).name+'.o'


def need(ok,why):
    if not ok:raise RuntimeError(why)


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')


def run(argv,log,cwd=BUILD,env=None,timeout=120):
    argv=list(map(str,argv));p=OUT/log
    with p.open('x') as f:
        print(shlex.join(argv),file=f,flush=True);subprocess.run(argv,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)
    return p


def boundary(paths):
    result={}
    for p in paths:
        d=ctypes.CDLL(p,mode=os.RTLD_NOW|os.RTLD_LOCAL);abi=d.kirari_backend_abi;abi.restype=ctypes.c_int
        layout=d.kirari_backend_layout;layout.restype=ctypes.c_uint64
        result[p]={'abi':abi(),'layout':f'{layout():016x}'}
    print(json.dumps(result))


def recipe_audit(rows):
    records={}
    for folder in ('src','tests'):
        a={p.relative_to(BASE) for p in (BASE/folder).rglob('*') if p.is_file()}
        b={p.relative_to(OLD) for p in (OLD/folder).rglob('*') if p.is_file()}
        need(a==b,'ensemble sources différent '+folder)
        diff=sorted(str(p) for p in a if sha(BASE/p)!=sha(OLD/p))
        need(diff==([GMFSS] if folder=='src' else []),'nouvelle divergence historique '+str(diff));records[folder]={'count':len(a),'differences':diff}
    need(not (BASE/HEADER).exists(),'header candidat déjà présent stock')
    stock=BUILD/ARCHIVE;b=CAND/'link'/Path(ARCHIVE).name;proof=json.loads((CAND/'link/proof.json').read_text())
    need(sha(stock)==proof['stock_archive_sha256'] and sha(b)==proof['candidate_archive_sha256'], 'archive différente')
    members=subprocess.check_output(['ar','t',stock],text=True).splitlines()
    need(len(members)==38 and len(set(members))==38 and members==subprocess.check_output(['ar','t',b],text=True).splitlines(),'membres archive')
    different=[]
    for member in members:
        a0=subprocess.check_output(['ar','p',stock,member]);b0=subprocess.check_output(['ar','p',b,member])
        if a0!=b0:different.append(member)
        if member==MEMBER:need(hashlib.sha256(b0).hexdigest()==proof['candidate_object_sha256']==sha(CAND/'separable.o')==sha(CAND/'link'/MEMBER),'objet CUDA candidat différent')
    need(different==[MEMBER],'plus d’un membre CUDA modifié')
    stock_row=next(r for r in rows if r['file']==str(OLD/CUDA));stock_args=shlex.split(stock_row['command']);old_obj=stock_args[stock_args.index('-o')+1]
    logged_stock=shlex.split((CAND/'stock.command.txt').read_text());normalized=[str(CAND/'stock.o') if a==old_obj else a for a in stock_args]
    need(normalized==logged_stock,'flags stock nvcc différents')
    cand_args=shlex.split((CAND/'separable.command.txt').read_text());expected=logged_stock.copy()
    expected.insert(1,'-I'+str(CAND/'src'));expected=[str(CAND/CUDA) if a==str(OLD/CUDA) else str(CAND/'separable.o') if a==str(CAND/'stock.o') else a for a in expected]
    need(cand_args==expected and '-O3' in cand_args and '--generate-code=arch=compute_89,code=[sm_89]' in cand_args,'recette CUDA candidate différente')
    need(sha(STAGE/Path(MODULE).name)==proof['stock_module_sha256'],'stage stock divergent')
    patch=''
    for rel in (CUDA,HEADER):
        base=(BASE/rel).read_text().splitlines(keepends=True) if (BASE/rel).exists() else []
        new=(CAND/rel).read_text().splitlines(keepends=True)
        patch+=''.join(difflib.unified_diff(base,new,fromfile='a/'+rel if base else '/dev/null',tofile='b/'+rel))
    pp=OUT/'rc11-conf-separable.patch';pp.write_text(patch)
    # Check/apply seulement sur deux fichiers, pas dans le checkout ni le vrai snapshot.
    with TemporaryDirectory(prefix='kirari-conf-apply.',dir=OUT) as td:
        td=Path(td);(td/CUDA).parent.mkdir(parents=True);shutil.copy2(BASE/CUDA,td/CUDA)
        env={**os.environ,'GIT_CEILING_DIRECTORIES':str(OUT)}
        run(['git','apply','--check',pp],'patch-check.log',cwd=td,env=env);run(['git','apply',pp],'patch-apply.log',cwd=td,env=env)
        need(all(sha(td/p)==sha(CAND/p) for p in (CUDA,HEADER)),'patch non reproductible')
    return {'sources':records,'patch_sha256':sha(pp),'patch_files':{p:sha(CAND/p) for p in (CUDA,HEADER)},
            'archive_stock_sha256':sha(stock),'archive_candidate_sha256':sha(b),'cuda_member_candidate_sha256':sha(CAND/'separable.o'),
            'archive_equal_members':37,'candidate_nvcc_flags_byte_exact':True,
            'candidate_ptxas_log_sha256':sha(CAND/'separable.ptxas.log'),'stock_ptxas_log_sha256':sha(CAND/'stock.ptxas.log')}


def main():
    OUT.mkdir();rows=json.loads((BUILD/'compile_commands.json').read_text());receipt={'gpu':False,'scope':'RC11 exact stock GMFSS in A/B, same p99 instrumentation, CUDA conf member only diff','status':'running'}
    try:
        receipt['source_audit']=recipe_audit(rows);save(OUT/'receipt.json',receipt)
        timing_patch=LAB/'window_p99_timing.patch';need(sha(timing_patch)=='3e08072ca8f5d96cd5cc3d1acc82578d238c3c89277eabd2e30240dfbca7cedc','patch p99 changé')
        timing_src=OUT/'gpu_timing.cpp';run(['patch','--batch','--fuzz=0','-o',timing_src,BASE/TIMING,timing_patch],'p99.patch.log')
        replaced={};objs={}
        for rel,src in ((GMFSS,BASE/GMFSS),(TIMING,timing_src)):
            row=next(r for r in rows if r['file']==str(OLD/rel));args=shlex.split(row['command']);oldobj=args[args.index('-o')+1];obj=OUT/Path(oldobj).name
            args=[a.replace(str(OLD),str(BASE)) for a in args];args[args.index('-o')+1]=str(obj);args[args.index('-c')+1]=str(src)
            if rel==TIMING:args.insert(1,'-I'+str(LAB))
            run(args+['-Werror'],obj.name+'.compile.log');replaced[oldobj]=str(obj);objs[rel]={'source_sha256':sha(src),'object_sha256':sha(obj),'path':str(obj)}
        receipt['objects']=objs;receipt['p99_patch_sha256']=sha(timing_patch);save(OUT/'receipt.json',receipt)
        line=subprocess.check_output(['ninja','-C',BUILD,'-t','commands',MODULE],text=True).splitlines()[-1];link=shlex.split(line)
        need(link[:2]==[':','&&'] and link[-2:]==['&&',':'],'commande link inattendue');link=link[2:-2]
        need(all(link.count(x)==1 for x in (*replaced,MODULE,ARCHIVE)),'lien non unique')
        proof=json.loads((STAGE.parent/'stage-proof.json').read_text());stages={}
        for arm in ('A','B'):
            stage=OUT/arm/'stage';stage.mkdir(parents=True)
            module=stage/Path(MODULE).name;archive=BUILD/ARCHIVE if arm=='A' else CAND/'link'/Path(ARCHIVE).name
            cmd=[replaced.get(a,str(archive) if a==ARCHIVE else str(module) if a==MODULE else a) for a in link if not a.startswith('-Wl,--dependency-file=')]
            run(cmd,arm+'.link.log');
            for p in STAGE.iterdir():
                if p.name==module.name:continue
                if p.name in ('kirari','kirari_backend_vulkan.so'):
                    subprocess.run(['cp','--reflink=auto','--preserve=mode',p,stage/p.name],check=True)
                else:(stage/p.name).symlink_to(p)
            for name,row in proof['binaries'].items():
                if name!=module.name:need(sha(stage/name)==row['sha256'],'app/Vulkan différent')
            for name,row in proof['vendor'].items():need(sha(stage/name)==row['sha256'],'vendor différent '+name)
            for name,digest in proof['models'].items():need(sha(stage/'models'/name)==digest,'modèle différent '+name)
            env={**os.environ,'LD_LIBRARY_PATH':str(stage)};env.pop('LD_PRELOAD',None)
            run(['readelf','-d',module],arm+'.readelf.log',env=env)
            log=run(['ldd',module],arm+'.loader.log',env=env);need('not found' not in log.read_text(),'loader incomplet')
            log=run([sys.executable,Path(__file__),'--boundary',module,stage/'kirari_backend_vulkan.so'],arm+'.abi.log',env=env)
            ab=json.loads(log.read_text().splitlines()[-1]);need(all(v=={'abi':66,'layout':'b7be1118b57903de'} for v in ab.values()),'ABI/layout différent')
            run([stage/'kirari','--version'],arm+'.version.log',env=env,timeout=20)
            stages[arm]={'stage':str(stage),'module_sha256':sha(module),'app_sha256':sha(stage/'kirari'),'vulkan_sha256':sha(stage/'kirari_backend_vulkan.so'),
                         'archive_sha256':sha(archive),'abi':ab}
        receipt['stages']=stages;receipt['stock_stage_proof_sha256']=sha(STAGE.parent/'stage-proof.json');receipt['status']='pass';save(OUT/'receipt.json',receipt)
        print('CPU relink exact RC11 PASS, un member CUDA diffère',OUT,flush=True)
    except BaseException as e:
        receipt['status']='fail';receipt['error']=str(e);save(OUT/'receipt.json',receipt);raise


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--boundary':boundary(sys.argv[2:])
    else:main()
