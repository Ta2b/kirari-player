"""Relink CPU privé RC11 à objets ciblés, max 2 jobs et scratch RAM <500 MiB; aucun GPU."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile


job=Path(__file__).resolve().parent;root=job.parents[4];over=job/'overlay/src'
up=root/'build/chantier-nvidia/upgrade-11.5-20261130';build=up/'build';base=up/'rc115-stack-only-candidate';old=up/'src/src'
logs=job/'relink-logs';logs.mkdir(exist_ok=True)
assert shutil.disk_usage('/dev/shm').free > 1024*1024*1024
scratch=Path(tempfile.mkdtemp(prefix='kirari-tfix-vk-reviewed.',dir='/dev/shm'));obj=scratch/'objects';obj.mkdir();gen=scratch/'spirv';gen.mkdir()
receipt={'scratch':str(scratch),'base':str(base),'gpu':False,'objects':[],'shaders':[],'outputs':{}}


def check(ok,why):
    if not ok:raise RuntimeError(why)


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save():
    (job/'relink-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


def cap():
    n=sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file())
    check(n<=500*1024*1024,'scratch >500 Mio');receipt['scratch_bytes']=n


def run(argv,name,timeout=150):
    with (logs/name).open('w') as f:
        f.write(shlex.join(map(str,argv))+'\n');f.flush();subprocess.run(argv,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)


def source_audit():
    diff=[];n=0
    for p in sorted((base/'src').rglob('*')):
        if not p.is_file():continue
        q=old/p.relative_to(base/'src');n+=1
        if not q.exists() or sha(p)!=sha(q):diff.append(str(p.relative_to(base/'src')))
    check(diff in ([],['gpu/cuda/backend/tensorrt_gmfss_fused.cpp']),'base et objets CMake divergent hors GMFSS')
    check(sha(over/'gpu/backend.h')==sha(base/'src/gpu/backend.h'),'en-tête frontière modifié')
    proof=json.loads((job/'patch-manifest.json').read_text())['combined']
    check(proof['patch_sha256']=='608a38e88d9d47edb85a4794084a70cddda3cc4364dc8864e8fe20eca94f3d07' and
          sha(job/proof['patch'])==proof['patch_sha256'] and proof['apply_byte_exact'],'patch combiné non attesté')
    for row in proof['files']:
        rel=Path(row['file']);source=job/'overlay'/rel;stock=base/rel
        check(sha(source)==row['overlay_sha256'] and (sha(stock) if stock.exists() else None)==row['base_sha256'],
              f'source overlay modifiée: {rel}')
    receipt['source_audit']={'compared':n,'differences':diff,'backend_header_sha256':sha(base/'src/gpu/backend.h')}
    receipt['reviewed_patch_sha256']=proof['patch_sha256']


def shader_table():
    # Même compilateur/flags et conversion CMake que Kirari, pas les SPIR-V glslang de syntaxe.
    prev=build/'src/gpu/vulkan/compute/kirari_vk_compute_spirv';folder=over/'kernels/glsl'
    names=('pool','pyramid','first','glue','conf_full','conf','blend','half_out')
    for name in names:
        n=f'tfix_vk_{name}';f=folder/(n+'.comp');spv=gen/(n+'.spv');inc=gen/(n+'.spv.inc')
        run(['/bin/glslc','--target-env=vulkan1.2','-Werror','-O','-I',str(build/'src/kernels/glsl'),'-I',str(folder),'-o',str(spv),str(f)],n+'.glslc.log')
        run(['/usr/bin/spirv-val','--target-env','vulkan1.2',str(spv)],n+'.val.log')
        run(['cmake',f'-DKIRARI_SPIRV_IN={spv}',f'-DKIRARI_SPIRV_OUT={inc}','-P',str(base/'cmake/KirariSpirv.cmake')],n+'.embed.log')
        receipt['shaders'].append({'id':n,'sha256':sha(spv),'bytes':spv.stat().st_size,'source_sha256':sha(f)})
    prior=json.loads((job.parent/'backend-private/relink-receipt.json').read_text())
    check(receipt['shaders']==prior['shaders'],'SPIR-V ou sources différents du prototype ee15cc')
    table=(prev/'kirari_vk_compute_spirv.cpp').read_text()
    a='constexpr std::uint32_t k_yuv_window[] = {';b='    SpirvShader{"yuv_window", k_yuv_window},'
    check(table.count(a)==table.count(b)==1,'ancre ordre CMake table')
    arrays=''.join(f'constexpr std::uint32_t k_tfix_vk_{n}[] = {{\n#include "tfix_vk_{n}.spv.inc"\n}};\n' for n in names)
    rows=''.join(f'    SpirvShader{{"tfix_vk_{n}", k_tfix_vk_{n}}},\n' for n in names)
    table=table.replace(a,arrays+a).replace(b,rows+b)
    path=gen/'kirari_vk_compute_spirv.cpp';path.write_text(table)
    # Le header n'a pas changé ; le point d'entrée words/shaders reste identique.
    shutil.copy2(prev/'kirari_vk_compute_spirv.h',gen/'kirari_vk_compute_spirv.h')
    return path


def compile_commands():
    rows=json.loads((build/'compile_commands.json').read_text());byout={}
    for row in rows:
        args=shlex.split(row['command']);byout[args[args.index('-o')+1]]=row
    return byout


def dependent_objects():
    raw=subprocess.check_output(['ninja','-C',str(build),'-t','deps'],text=True);current='';result={}
    for line in raw.splitlines():
        if line and not line[0].isspace():current=line.split(': #deps',1)[0].rstrip(':')
        if current.startswith('src/') and line.strip().endswith(('/src/gpu/vulkan/backend/vulkan_backend.h',
                '/src/app/play/links.h','/src/app/play/stage_fallback.h')):
            result.setdefault(current,set()).add(Path(line.strip()).name)
    vk=[x for x in result if x.startswith('src/gpu/vulkan/backend/CMakeFiles/')]
    app=[x for x in result if x.startswith('src/app/CMakeFiles/kirari_app.dir/')]
    check(len(vk)==9 and len(app)==74 and len(result)==83 and any('ring_stage.cpp.o' in q for q in app),
          'inventaire dépendances Vulkan/app changé')
    return vk,app,{k:sorted(v) for k,v in result.items()}


def compile_args(row,source,output,generated=True):
    args=[];skip=False
    for x in shlex.split(row['command']):
        if skip:skip=False;continue
        if x=='-o':args+=['-o',str(output)];skip=True;continue
        if x==row['file']:args.append(str(source));continue
        args.append(x.replace(str(old),str(base/'src')))
    args.insert(1,f'-I{over}')
    if generated:args.insert(2,f'-I{gen}')
    args+=['-Werror']
    return args

def compile_one(row,source,output):
    args=compile_args(row,source,output)
    run(args,output.name+'.compile.log')
    return {'source':str(source),'source_sha256':sha(source),'object':str(output),'sha256':sha(output),'bytes':output.stat().st_size,'reused':False}

def reuse_one(row,source,output,prior):
    rec=prior.get(str(source.relative_to(over))) if source.is_relative_to(over) else None
    if not rec:return None
    oldobj=job/'objects'/rec['object'];log=job/'objects'/rec['log']
    check(rec['returncode']==0 and sha(source)==rec['source_sha256'] and sha(oldobj)==rec['object_sha256'],
          'objet préparé différent')
    check(shlex.split(log.read_text().splitlines()[0])==compile_args(row,source,oldobj,False),
          'flags de compilation objet préparé différents')
    check(sha(gen/'kirari_vk_compute_spirv.h')==sha(build/'src/gpu/vulkan/compute/kirari_vk_compute_spirv/kirari_vk_compute_spirv.h'),
          'header généré différent de celui vu lors du codegen initial')
    shutil.copyfile(oldobj,output)
    return {'source':str(source),'source_sha256':sha(source),'object':str(output),'sha256':sha(output),'bytes':output.stat().st_size,
            'reused':True,'original_compile_log':str(log)}


def compile_all(generated):
    rows=compile_commands();affected,app,inventory=dependent_objects()
    receipt['dependent_objects']=affected;receipt['app_dependent_objects']=app;receipt['dependency_inventory']=inventory;work=[]
    for target in affected+app:
        row=rows[target];rel=Path(row['file']).relative_to(old)
        source=over/rel if (over/rel).exists() else base/'src'/rel
        work.append((row,source,obj/Path(target).name))
    template=next(rows[t] for t in affected if t.endswith('/vulkan_backend.cpp.o'))
    for n in ('tfix_fused_engine.cpp','vulkan_tfix_fused.cpp'):
        work.append((template,over/'gpu/vulkan/backend'/n,obj/(n+'.o')))
    target=next(t for t in rows if t.endswith('/kirari_vk_compute_spirv.cpp.o'))
    work.append((rows[target],generated,obj/Path(target).name))
    check(len({p for _,_,p in work})==len(work),'collision objets')
    prepared=json.loads((job/'objects/receipt.json').read_text());prior={p['file']:p for p in prepared}
    remaining=[]
    for row,source,out in work:
        reused=reuse_one(row,source,out,prior)
        if reused:receipt['objects'].append(reused);print('CPU reuse',out.name,flush=True)
        else:remaining.append((row,source,out))
    check(sum(r['reused'] for r in receipt['objects'])==7,'objets préparés manquants')
    cap();save()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for r in pool.map(lambda q:compile_one(*q),remaining):
            receipt['objects'].append(r);cap();save();print('CPU compiled',Path(r['object']).name,flush=True)


def archive(rel,replacements):
    src=build/rel;dest=scratch/src.name;shutil.copy2(src,dest)
    oldmembers=subprocess.check_output(['ar','t',str(src)],text=True).splitlines()
    check(len(oldmembers)==len(set(oldmembers)),'archive membres dupliqués')
    run(['ar','rcs',str(dest),*map(str,replacements)],dest.name+'.archive.log')
    members=subprocess.check_output(['ar','t',str(dest)],text=True).splitlines()
    check(set(members)==set(oldmembers)|{p.name for p in replacements},'membres archive perdus')
    check(len(members)==len(set(members)),'doublon après relink')
    return dest


def link(target,output,substitute):
    line=subprocess.check_output(['ninja','-C',str(build),'-t','commands',target],text=True).splitlines()[-1]
    cmd=shlex.split(line);check(cmd[:2]==[':','&&'] and cmd[-2:]==['&&',':'],'commande lien différente')
    args=[];skip=False
    for x in cmd[2:-2]:
        if skip:skip=False;continue
        if x=='-o':args+=['-o',str(output)];skip=True;continue
        if x.startswith('-Wl,--dependency-file='):continue
        args.append(str(substitute.get(x,x)))
    run(args,output.name+'.link.log');check(output.exists(),'sortie lien absente')
    return output


def relink():
    vb='src/gpu/vulkan/backend/libkirari_vk_backend.a';vc='src/gpu/vulkan/compute/libkirari_vk_compute.a';ap='src/app/libkirari_app.a'
    existing=[obj/Path(t).name for t in receipt['dependent_objects'] if not t.endswith('/entry.cpp.o')]
    vk_backend=archive(vb,existing+[obj/'tfix_fused_engine.cpp.o',obj/'vulkan_tfix_fused.cpp.o'])
    vk_compute=archive(vc,[obj/'kirari_vk_compute_spirv.cpp.o'])
    app=archive(ap,[obj/Path(t).name for t in receipt['app_dependent_objects']])
    entry=next(t for t in receipt['dependent_objects'] if t.endswith('/entry.cpp.o'))
    plugin=link('kirari_backend_vulkan',scratch/'kirari_backend_vulkan.so',{vb:vk_backend,vc:vk_compute,entry:obj/'entry.cpp.o'})
    reader=link('kirari',scratch/'kirari',{ap:app})
    for path in (vk_backend,vk_compute,app,plugin,reader):receipt['outputs'][path.name]={'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
    cap();save();return plugin,reader,vk_compute


def check_cpu(plugin,reader,compute):
    # Dlopen + 2 exports purement CPU ; jamais Backend::create ni SDL/GPU.
    def boundary(path):
        dll=ctypes.CDLL(str(path),mode=os.RTLD_NOW|os.RTLD_LOCAL)
        abi=dll.kirari_backend_abi;abi.restype=ctypes.c_int
        layout=dll.kirari_backend_layout;layout.restype=ctypes.c_uint64
        return {'abi':abi(),'layout':f'{layout():016x}'}
    a=boundary(build/'src/gpu/vulkan/backend/kirari_backend_vulkan.so');b=boundary(plugin)
    check(a==b and b['abi']==66,'ABI/layout différent du module Vulkan stock RC11')
    receipt['boundary']={'stock':a,'private':b,'device_created':False}
    run([str(reader),'--version'],'kirari-version.log',timeout=20);receipt['reader_version']=(logs/'kirari-version.log').read_text().splitlines()[-1]
    # Vérification du blob réellement lié dans l'archive privée (sans ouvrir Vulkan).
    test=scratch/'spirv_check'
    run(['g++','-std=c++23','-O2','-Wall','-Wextra','-Werror',f'-I{gen}',str(job/'embedded_check.cpp'),str(compute),'-o',str(test)],'embedded_check.compile.log')
    run([str(test),str(gen),str(build/'src/gpu/vulkan/compute/kirari_vk_compute_spirv')],'embedded_check.run.log')
    receipt['embedded_check']=(logs/'embedded_check.run.log').read_text().splitlines()[-1]
    cap();save();print('CPU relink/link/smoke PASS',scratch,flush=True)


if __name__=='__main__':
    save();source_audit();save();generated=shader_table();save();compile_all(generated);plugin,reader,compute=relink();check_cpu(plugin,reader,compute)
