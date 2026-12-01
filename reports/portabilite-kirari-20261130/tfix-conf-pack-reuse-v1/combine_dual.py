#!/usr/bin/env python3
"""CPU-only convergence on public catalogue, private dual RIFE + conf reuse."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess

import prepare as p

HERE=p.HERE/'combined-dual';DEST=p.UP/'portable-combined-dual-conf-v1';CAP=100*1024**2
WIDE=p.HERE.parent/'rife-fused-diagnostic/wide-private/engine-private/overlay/src'
DUAL=p.HERE.parent/'rife-fused-diagnostic/wide-private/dual-engine-private'
NEW=DUAL/'overlay/src';HEADER=p.UP/'rife-dual-engine-private-v1/compile';PARENT=p.HERE.parent/'combined-private-wide-tfix-v1/build-receipt.json'
PARENT_SCRATCH=p.UP/'portable-combined-wide-tfix-v1';PUBLIC_COMPUTE=p.UP/'tfix-vulkan-public-catalog-v1/libkirari_vk_compute.a'
NAMES=('rife_fused_engine.cpp','vulkan_backend.cpp','vulkan_rife_fused.cpp','entry.cpp')


def run(argv,name,timeout=180):
    argv=list(map(str,argv));file=HERE/(name+'.log')
    with file.open('x') as out:
        out.write(shlex.join(argv)+'\n');out.flush()
        subprocess.run(argv,stdout=out,stderr=subprocess.STDOUT,cwd=p.BUILD,check=True,timeout=timeout)
    return argv


def members(path):
    import hashlib
    names=subprocess.check_output(['ar','t',str(path)],text=True).splitlines();assert len(names)==len(set(names))
    return {n:hashlib.sha256(subprocess.check_output(['ar','p',str(path),n])).hexdigest() for n in names}


def main():
    assert not HERE.exists() and not DEST.exists() and shutil.disk_usage(p.UP).free>CAP+128*1024**2
    prior=json.loads(PARENT.read_text());conf=json.loads(p.REC.read_text());dual=json.loads((DUAL/'build-v1.json').read_text());dual_gate=json.loads((DUAL/'key-audit-v1.json').read_text())
    parent_arc=Path(prior['archive']);parent_module=Path(prior['module']);app=Path(prior['reader']);assert p.sha(parent_arc)==prior['archive_sha256'] and p.sha(app)==prior['reader_sha256'] and p.sha(parent_module)==prior['module_sha256']
    assert p.sha(PUBLIC_COMPUTE)==prior['private4_compute_archive_sha256'] and all(p.sha(f)==h for f,h in prior['sources'].items())
    compute=p.DEST/'libkirari_vk_compute.a';tfobj=p.DEST/'objects/tfix_fused_engine.cpp.o';conf_module=Path(conf['module']['path']);assert p.sha(conf_module)==conf['module']['sha256']
    pm,cm=members(PUBLIC_COMPUTE),members(compute);assert list(pm)==list(cm) and [k for k in pm if pm[k]!=cm[k]]==['kirari_vk_compute_spirv.cpp.o']
    dual_sources={str(NEW/'gpu/vulkan/backend'/n):p.sha(NEW/'gpu/vulkan/backend'/n) for n in (*NAMES,'rife_fused_engine.h')}
    assert all(dual_sources[str(NEW/'gpu/vulkan/backend'/n)]==dual['sources'][n]['overlay_sha256'] for n in (*NAMES,'rife_fused_engine.h'))
    assert p.sha(WIDE/'gpu/vulkan/backend/vulkan_backend.cpp')==p.sha(NEW/'gpu/vulkan/backend/vulkan_backend.cpp')  # root's TFix backend stays authoritative
    shader_hashes={k:p.sha(HEADER/(k+'.spv')) for k in dual['shaders']};assert shader_hashes==dual['shaders'] and {k:shader_hashes[k] for k in prior['private_rife_glue']}==prior['private_rife_glue']
    HERE.mkdir();DEST.mkdir();objs=DEST/'objects';objs.mkdir();commands={}
    for n in NAMES:
        argv=prior['commands'][n];old_include='-I'+str(WIDE);old_shader='-I'+str(PARENT_SCRATCH/'rife-shaders');assert argv.count(old_include)==argv.count(old_shader)==1
        argv=[('-I'+str(NEW)) if x==old_include else ('-I'+str(HEADER)) if x==old_shader else str(NEW/'gpu/vulkan/backend'/n) if x==str(WIDE/'gpu/vulkan/backend'/n) else x for x in argv]
        # Preserve EXACT TFix corrected vulkan_backend.cpp implementation, header lookup is dual.
        if n=='vulkan_backend.cpp':assert str(p.OLD_SRC/'gpu/vulkan/backend/vulkan_backend.cpp') in argv
        else:assert str(NEW/'gpu/vulkan/backend'/n) in argv
        commands[n]=run(p.change_output(argv,objs/(n+'.o')),n+'.compile')
    arc=DEST/'libkirari_vk_backend.a';shutil.copy2(parent_arc,arc)
    replacements=[*(objs/(n+'.o') for n in NAMES if n!='entry.cpp'),tfobj]
    run(['ar','r',arc,*replacements],'archive');run(['ranlib',arc],'ranlib')
    old_m,new_m=members(parent_arc),members(arc);assert list(old_m)==list(new_m)
    assert all(new_m[x.name]==p.sha(x) for x in replacements)
    changed=[k for k in old_m if old_m[k]!=new_m[k]];assert set(changed)<=set(x.name for x in replacements) and tfobj.name in changed and 'rife_fused_engine.cpp.o' in changed
    stage=DEST/'stage';stage.mkdir();module=stage/'kirari_backend_vulkan.so';link=prior['link'];old_obj=PARENT_SCRATCH/'objects/entry.cpp.o'
    mapping={str(parent_arc):str(arc),str(PUBLIC_COMPUTE):str(compute),str(old_obj):str(objs/'entry.cpp.o')};assert all(link.count(n)==1 for n in mapping)
    link=[mapping.get(x,x) for x in link];commands['link']=run(p.change_output(link,module),'module.link')
    abi=p.abi(module);assert abi==p.abi(parent_module)==p.abi(conf_module) and abi['abi']==66 and f"{abi['layout']:016x}"==prior['abi']['layout']
    # Six glue exact in module; conf new exact, all public other SPIR-V kept byte exact by archive proof.
    blob=module.read_bytes();occurrences={k:blob.count((HEADER/(k+'.spv')).read_bytes()) for k in shader_hashes};assert all(x>=1 for x in occurrences.values())
    conf_shader=p.DEST/'spirv/tfix_vk_conf.spv';assert conf_shader.exists();assert blob.count(conf_shader.read_bytes())>=1;del blob
    shutil.copy2(app,stage/'kirari');assert p.sha(stage/'kirari')==prior['reader_sha256']
    for name in ('models','fonts','lib','luts','engines.lock','kirari.png'):
        src=app.parent/name;assert src.exists();(stage/name).symlink_to(src.resolve(),target_is_directory=src.is_dir())
    run(['ldd','-r',module],'ldd-module');run(['ldd','-r',stage/'kirari'],'ldd-reader')
    for n in ('ldd-module','ldd-reader'):assert not any(s in (HERE/(n+'.log')).read_text() for s in ('not found','undefined symbol:'))
    size=sum(x.stat().st_size for x in DEST.rglob('*') if x.is_file() and not x.is_symlink());assert size<CAP
    result={'scope':'CPU private convergence, public catalogue from combined parent; dual switches image/B2 motion, TFix conf two phases. No GPU or new graph plans. Reader app from combined parent (stock image selection, not motion promotion).','gpu_accessed':False,'parent_receipt_sha256':p.sha(PARENT),'conf_receipt_sha256':p.sha(p.REC),'dual_receipt_sha256':p.sha(DUAL/'build-v1.json'),'dual_keys_receipt_sha256':p.sha(DUAL/'key-audit-v1.json'),'source_sha256':dual_sources,'shader_header_sha256':p.sha(HEADER/'mixed_spirv.h'),'six_rife_glue_sha256':shader_hashes,'six_rife_glue_occurrences':occurrences,'conf_shader_sha256':p.sha(conf_shader),'compute_archive_sha256':p.sha(compute),'compute_changed_members':['kirari_vk_compute_spirv.cpp.o'],'backend_archive_sha256':p.sha(arc),'changed_backend_members':changed,'unchanged_backend_members':len(old_m)-len(changed),'commands':commands,'abi':{'abi':abi['abi'],'layout':f"{abi['layout']:016x}",'exports_count':len(abi['exports'])},'module':str(module),'module_sha256':p.sha(module),'reader':str(stage/'kirari'),'reader_sha256':p.sha(stage/'kirari'),'scratch_bytes':size,'cap_bytes':CAP,'qualification_required':['same 5 TFix window plans from public catalogue, validate conf combined bit exact','public image derived graphs exact, validate image generations','motion B2 FP32 plan MUST be built cold for public catalogue; never import local catalogue plan','direct dual source/scene/generation qualification new namespace before reader routing; current reader app not motion opt-in']}
    (HERE/'build.json').write_text(json.dumps(result,indent=2)+'\n');print('CPU combined dual/conf ready',result['module_sha256'],size)


if __name__=='__main__':main()
