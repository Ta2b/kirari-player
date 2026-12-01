"""Relink ciblé CPU du backend privé corrigé depuis archives privées antérieures authentifiées."""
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

job=Path(__file__).resolve().parent;root=job.parents[4];over=job/'overlay/src';prior=job.parent/'backend-private-reviewed'
up=root/'build/chantier-nvidia/upgrade-11.5-20261130';build=up/'build';base=up/'rc115-stack-only-candidate';old=up/'src/src'
logs=job/'relink-logs';logs.mkdir();scratch=Path(tempfile.mkdtemp(prefix='kirari-tfix-vk-corrected.',dir='/dev/shm'));obj=scratch/'objects';obj.mkdir();gen=scratch/'spirv';gen.mkdir()
previous=json.loads((prior/'relink-receipt.json').read_text());receipt={'scratch':str(scratch),'gpu':False,'outputs':{},'objects':[],'shaders':[],'window_proofs':{},'prior_receipt_sha256':hashlib.sha256((prior/'relink-receipt.json').read_bytes()).hexdigest()}


def check(ok,why):
    if not ok:raise RuntimeError(why)


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save():
    receipt['scratch_bytes']=sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file());check(receipt['scratch_bytes']<500*1024**2,'scratch hors cap')
    (job/'relink-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


def run(argv,name,timeout=150):
    with (logs/name).open('x') as f:
        f.write(shlex.join(map(str,argv))+'\n');f.flush();subprocess.run(argv,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)


def audit():
    check(previous['reviewed_patch_sha256']=='608a38e88d9d47edb85a4794084a70cddda3cc4364dc8864e8fe20eca94f3d07' and not previous['gpu'],'ancienne base privée différente')
    for v in [*previous['outputs'].values(),previous['diagnostic_reader'],previous['private_window']]:check(sha(v['path'])==v['sha256'],'ancien artefact différent')
    for name in ('gpu-first013-v1','gpu-first002-v1'):
        p=job.parent/'window-corrected-v1'/name/'summary.json';r=json.loads(p.read_text())
        check(r['complete'] and r['flow_barrier_pass'] and all(x['pass'] for x in r['outputs'].values()),'fenêtre indépendante non qualifiée')
        receipt['window_proofs'][name]=sha(p)
    p=json.loads((job/'patch-manifest.json').read_text());d=p['delta'];c=p['combined'];check(d['apply_byte_exact'] and c['apply_byte_exact'],'patch pas appliqué exactement')
    check(sha(job/d['patch'])==d['patch_sha256'] and sha(job/c['patch'])==c['patch_sha256'],'patch changé')
    changed={v['file'] for v in d['files']};expected={'src/gpu/vulkan/backend/'+x for x in ('tfix_fused_contract.h','tfix_fused_engine.h','tfix_fused_engine.cpp')}
    expected|={'src/gpu/vulkan/compute/CMakeLists.txt'}|{'src/kernels/glsl/'+x for x in ('tfix_vk_pyramid.comp','tfix_vk_glue.comp','tfix_vk_flow.comp','tfix_vk_prev.glsl','tfix_vk_final.glsl','tfix_vk_round_half.glsl')}
    check(changed==expected,'delta hors périmètre')
    for v in c['files']:
        rel=v['file'];q=base/rel;check(sha(job/'overlay'/rel)==v['overlay_sha256'] and (sha(q) if q.exists() else None)==v['base_sha256'],'source patch différente')
    for v in sorted((prior/'overlay').rglob('*')):
        if v.is_file():
            rel=str(v.relative_to(prior/'overlay'));current=job/'overlay'/rel
            if rel not in changed:check(current.exists() and sha(current)==sha(v),'source privée inchangée non identique')
    check(sha(over/'gpu/backend.h')==sha(base/'src/gpu/backend.h'),'ABI publique modifiée')
    # Le seul header privé modifié est inclus dans ces trois TU, toutes recompilées.
    includes=[]
    for f in over.rglob('*.cpp'):
        if any(x in f.read_text() for x in ('tfix_fused_engine.h','tfix_fused_contract.h')):includes.append(f.name)
    check(set(includes)=={'tfix_fused_engine.cpp','vulkan_tfix_fused.cpp','vulkan_backend.cpp'},'consommateurs header différents')
    receipt.update(reviewed_patch_sha256=c['patch_sha256'],delta_sha256=d['patch_sha256'],header_consumers=sorted(includes),app_unchanged=True)


def shader_table():
    prev=build/'src/gpu/vulkan/compute/kirari_vk_compute_spirv';folder=over/'kernels/glsl'
    names=('pool','pyramid','first','glue','conf_full','conf','blend','half_out','flow')
    for name in names:
        n='tfix_vk_'+name;f=folder/(n+'.comp');spv=gen/(n+'.spv');inc=gen/(n+'.spv.inc')
        run(['/bin/glslc','--target-env=vulkan1.2','-Werror','-O','-I',str(build/'src/kernels/glsl'),'-I',str(folder),'-o',str(spv),str(f)],n+'.glslc.log')
        run(['/usr/bin/spirv-val','--target-env','vulkan1.2',str(spv)],n+'.val.log')
        run(['cmake',f'-DKIRARI_SPIRV_IN={spv}',f'-DKIRARI_SPIRV_OUT={inc}','-P',str(base/'cmake/KirariSpirv.cmake')],n+'.embed.log')
        asm=subprocess.check_output(['spirv-dis',str(spv)],text=True);check(re.findall(r'OpCapability (\w+)',asm)==['Shader'],'capacité SPIR-V nouvelle')
        (logs/(n+'.spvasm')).write_text(asm)
        if name=='pyramid':
            check('OpFDiv' not in asm and re.search(r'OpMemberDecorate %\S+ 8 Offset 32',asm) and 'ArrayStride 4' in asm,'ratios shape optimisé différent')
        if name in ('conf_full','conf','blend'):
            check('OpBitcast' in asm and 'OpShiftRightLogical' in asm and '0' in asm,'RNE entier absent')
            # Aucun PackHalf2x16 ne doit nourrir directement un Unpack dans le même shader.
            definitions={m.group(1):m.group(2) for m in re.finditer(r'^\s*(%\S+) = (.+)$',asm,re.MULTILINE)}
            def packed(id,seen):
                if id in seen:return False
                seen.add(id);op=definitions.get(id,'')
                if 'PackHalf2x16' in op and 'UnpackHalf2x16' not in op:return True
                if op.startswith(('OpBitwiseAnd','OpBitwiseOr','OpShift','OpCopyObject','OpBitcast','OpPhi','OpSelect')):
                    return any(packed(x,seen) for x in re.findall(r'%\S+',op))
                return False
            for line in asm.splitlines():
                if ' UnpackHalf2x16 ' in line:check(not packed(line.split()[-1],set()),'pack→unpack direct réintroduit')
        receipt['shaders'].append({'id':n,'sha256':sha(spv),'bytes':spv.stat().st_size,'source_sha256':sha(f)})
    stock=previous['shaders'];lookup={v['id']:v for v in stock}
    for n in ('tfix_vk_pool','tfix_vk_first'):
        check(next(r for r in receipt['shaders'] if r['id']==n)['sha256']==lookup[n]['sha256'],'shader inchangé différent')
    table=(prev/'kirari_vk_compute_spirv.cpp').read_text();a='constexpr std::uint32_t k_yuv_window[] = {';b='    SpirvShader{"yuv_window", k_yuv_window},'
    check(table.count(a)==table.count(b)==1,'ancre table SPIR-V')
    arrays=''.join(f'constexpr std::uint32_t k_tfix_vk_{n}[] = {{\n#include "tfix_vk_{n}.spv.inc"\n}};\n' for n in names)
    rows=''.join(f'    SpirvShader{{"tfix_vk_{n}", k_tfix_vk_{n}}},\n' for n in names)
    path=gen/'kirari_vk_compute_spirv.cpp';path.write_text(table.replace(a,arrays+a).replace(b,rows+b))
    shutil.copy2(prev/'kirari_vk_compute_spirv.h',gen/'kirari_vk_compute_spirv.h')
    return path


def compile_one(row,source,output):
    args=[];skip=False
    for x in shlex.split(row['command']):
        if skip:skip=False;continue
        if x=='-o':args+=['-o',str(output)];skip=True;continue
        if x==row['file']:args.append(str(source));continue
        args.append(x.replace(str(old),str(base/'src')))
    args.insert(1,f'-I{over}');args.insert(2,f'-I{gen}');args+=['-Werror']
    run(args,output.name+'.compile.log');return {'source':str(source),'source_sha256':sha(source),'object':str(output),'sha256':sha(output),'bytes':output.stat().st_size}


def archive(old_entry,replacements):
    src=Path(old_entry['path']);check(sha(src)==old_entry['sha256'],'archive historique modifiée')
    dest=scratch/src.name;shutil.copyfile(src,dest);before=subprocess.check_output(['ar','t',str(src)],text=True).splitlines()
    check(len(before)==len(set(before)),'archive historique doublons')
    check(all(p.name in before for p in replacements),'remplacement membre inexistant')
    run(['ar','rcs',str(dest),*map(str,replacements)],dest.name+'.archive.log')
    after=subprocess.check_output(['ar','t',str(dest)],text=True).splitlines();check(before==after,'inventaire archive modifié')
    return dest


def link(target,output,substitute):
    cmd=shlex.split(subprocess.check_output(['ninja','-C',str(build),'-t','commands',target],text=True).splitlines()[-1]);check(cmd[:2]==[':','&&'] and cmd[-2:]==['&&',':'],'commande lien différente')
    args=[];skip=False
    for x in cmd[2:-2]:
        if skip:skip=False;continue
        if x=='-o':args+=['-o',str(output)];skip=True;continue
        if x.startswith('-Wl,--dependency-file='):continue
        args.append(str(substitute.get(x,x)))
    run(args,output.name+'.link.log')


def record(path):return {'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
def immutable_link(entry):
    src=Path(entry['path']);check(sha(src)==entry['sha256'],'artefact app différent');out=scratch/src.name;os.link(src,out);return out


def relink(table):
    rows=json.loads((build/'compile_commands.json').read_text());template=next(r for r in rows if r['file'].endswith('/vulkan_backend.cpp'))
    generated=next(r for r in rows if r['file'].endswith('/kirari_vk_compute_spirv.cpp'))
    work=[(template,over/'gpu/vulkan/backend'/n,obj/(n+'.o')) for n in ('tfix_fused_engine.cpp','vulkan_tfix_fused.cpp','vulkan_backend.cpp')]+[(generated,table,obj/'kirari_vk_compute_spirv.cpp.o')]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for x in pool.map(lambda a:compile_one(*a),work):receipt['objects'].append(x);print('CPU compiled',Path(x['object']).name,flush=True)
    vb=archive(previous['outputs']['libkirari_vk_backend.a'],[p for _,_,p in work[:3]])
    vc=archive(previous['outputs']['libkirari_vk_compute.a'],[work[3][2]])
    entry=next(r for r in previous['objects'] if Path(r['object']).name=='entry.cpp.o');check(sha(entry['object'])==entry['sha256'],'objet entry privé modifié')
    plugin=scratch/'kirari_backend_vulkan.so';entry_target=next(t for t in previous['dependent_objects'] if t.endswith('/entry.cpp.o'))
    link('kirari_backend_vulkan',plugin,{'src/gpu/vulkan/backend/libkirari_vk_backend.a':vb,'src/gpu/vulkan/compute/libkirari_vk_compute.a':vc,entry_target:entry['object']})
    app=immutable_link(previous['outputs']['libkirari_app.a']);reader=immutable_link(previous['outputs']['kirari']);diag=immutable_link(previous['diagnostic_reader'])
    for p in (vb,vc,app,reader,plugin):receipt['outputs'][p.name]=record(p)
    receipt['diagnostic_reader']={**previous['diagnostic_reader'],**record(diag),'reused_without_recompile':True}
    receipt['app_reuse']='app+diagnostic+archive hardlinks immuables, aucune modification header externe ni sources app'
    return plugin,reader,diag,vc


def check_cpu(plugin,reader,diag,compute):
    def boundary(path):
        dll=ctypes.CDLL(str(path),mode=os.RTLD_NOW|os.RTLD_LOCAL);abi=dll.kirari_backend_abi;abi.restype=ctypes.c_int
        layout=dll.kirari_backend_layout;layout.restype=ctypes.c_uint64;return {'abi':abi(),'layout':f'{layout():016x}'}
    a=boundary(build/'src/gpu/vulkan/backend/kirari_backend_vulkan.so');b=boundary(plugin);check(a==b==previous['boundary']['private'] and b['abi']==66,'ABI/layout')
    receipt['boundary']={'stock':a,'private':b,'device_created':False}
    run([str(reader),'--version'],'kirari-version.log',timeout=20);run([str(diag),'--version'],'diagnostic-version.log',timeout=20)
    test=scratch/'spirv_check';run(['g++','-std=c++23','-O2','-Wall','-Wextra','-Werror',f'-I{gen}',str(job/'embedded_check.cpp'),str(compute),'-o',str(test)],'embedded_check.compile.log')
    run([str(test),str(gen),str(build/'src/gpu/vulkan/compute/kirari_vk_compute_spirv')],'embedded_check.run.log')
    receipt['embedded_check']=(logs/'embedded_check.run.log').read_text().splitlines()[-1]


if __name__=='__main__':
    save();audit();save();table=shader_table();save();plugin,reader,diag,compute=relink(table);save();check_cpu(plugin,reader,diag,compute);save();print('CPU corrected backend relink PASS',scratch,flush=True)
