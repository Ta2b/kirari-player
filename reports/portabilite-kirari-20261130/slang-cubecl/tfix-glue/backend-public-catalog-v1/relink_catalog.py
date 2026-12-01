"""CPU diagnostic-only relink of exact public stock shader bytes and private TFix glue."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


job=Path(__file__).resolve().parent;root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130';build=up/'build'
levels=job.parent/'backend-private-levels-v1';corrected=job.parent/'backend-private-corrected-v1'
generated=job/'generated-audit';overlay=job/'overlay/src'
scratch=up/'tfix-vulkan-public-catalog-v1';logs=job/'relink-logs'


def require(ok,why):
    if not ok:raise RuntimeError(why)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def record(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}


def cmd(log):return shlex.split(log.read_text().splitlines()[0])


def run(argv,name,timeout=180):
    with (logs/name).open('x') as f:
        f.write(shlex.join(argv)+'\n');f.flush();subprocess.run(argv,cwd=build,stdout=f,stderr=subprocess.STDOUT,
                                                               timeout=timeout,check=True)


def rewrite(argv,dest,sub):
    out=[];skip=False
    for x in argv:
        if skip:skip=False;continue
        if x=='-o':out+=['-o',str(dest)];skip=True;continue
        out.append(str(sub.get(x,x)))
    require(out.count('-o')==1,'sortie de commande inattendue')
    return out


def archive(src,dst,objs):
    shutil.copyfile(src,dst)
    old=subprocess.check_output(['ar','t',str(src)],text=True).splitlines()
    names={p.name:p for p in objs}
    require(len(old)==len(set(old)) and set(names)<=set(old),'membres archive inattendus')
    run(['ar','rcs',str(dst),*map(str,objs)],dst.name+'.archive.log')
    require(subprocess.check_output(['ar','t',str(dst)],text=True).splitlines()==old,'inventaire archive changé')
    for n in old:
        got=hashlib.sha256(subprocess.check_output(['ar','p',str(dst),n])).hexdigest()
        expected=sha(names[n]) if n in names else hashlib.sha256(subprocess.check_output(['ar','p',str(src),n])).hexdigest()
        require(got==expected,'octets archive modifiés')
    return {'members':len(old),'replaced':sorted(names),'untouched_byte_exact':True}


def boundary(path):
    d=ctypes.CDLL(str(path),mode=os.RTLD_NOW|os.RTLD_LOCAL)
    d.kirari_backend_abi.restype=ctypes.c_int;d.kirari_backend_layout.restype=ctypes.c_uint64
    return {'abi':d.kirari_backend_abi(),'layout':f'{d.kirari_backend_layout():016x}'}


def main():
    os.nice(10)
    old=json.loads((levels/'relink-receipt.json').read_text());cat=json.loads((job/'catalog-audit-receipt.json').read_text())
    check=json.loads((job/'relocation-cross-check.json').read_text())
    require(not old['gpu'] and not cat['gpu'] and not cat['all_spirv_val'] and cat['audit_only'],'scope diagnostic')
    require(sha(cat['public_module'])==cat['public_module_sha256'],'module public modifié')
    require({x['name'] for x in cat['stock_validation_failures']}=={'net_copy','net_pad','net_copy_f16','net_pad_f16'} and
            all('VUID-StandaloneSpirv-None-10684' in x['stderr'] for x in cat['stock_validation_failures']),
            'nouveau refus shader non attendu')
    require(check=={'backend':{'count':35,'relocation_table_matches_symbols':True},
                    'compute':{'count':59,'relocation_table_matches_symbols':True}},'preuve extraction table absente')
    for group in ('backend','compute'):
        for name,entry in cat['catalogs'][group]['entries'].items():
            p=generated/group/(name+'.spv')
            require(p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],'octets SPIR-V modifiés')
            if entry['origin']!='public ELF .rodata':require(entry['spirv_val'],'garde privée non passée')
    require(shutil.disk_usage(up).free>1024**3,'disque insuffisant')
    scratch.mkdir();logs.mkdir();objects=scratch/'objects';objects.mkdir()
    for info in old['outputs'].values():require(sha(info['path'])==info['sha256'],'sortie relink levels différente')
    vb_old=Path(old['outputs']['libkirari_vk_backend.a']['path']);vc_old=Path(old['compute_archive_reused']['path'])
    require(sha(vc_old)==old['compute_archive_reused']['sha256'],'archive compute différente')
    # Les trois consommateurs du header private4, mêmes fichiers source/flags, nouvelle couche d'include.
    records=[];backend_objs=[]
    for name in ('tfix_fused_engine.cpp','vulkan_tfix_fused.cpp','vulkan_backend.cpp'):
        src_log=levels/'objects-v2'/f'{name}.compile.log';obj=objects/(name+'.o')
        argv=rewrite(cmd(src_log),obj,{})
        argv.insert(1,'-I'+str(overlay));run(argv,name+'.compile.log')
        records.append(record(obj));backend_objs.append(obj)
    rows=json.loads((build/'compile_commands.json').read_text())
    vc_obj=None
    for group in ('backend','compute'):
        name=f'kirari_vk_{group}_spirv.cpp';src=generated/group/name;obj=objects/(name+'.o')
        row=next(r for r in rows if Path(r['file']).name==name)
        argv=rewrite(shlex.split(row['command']),obj,{row['file']:src})
        argv.insert(1,'-I'+str(generated/group));argv+=['-Werror'];run(argv,name+'.compile.log')
        records.append(record(obj))
        if group=='backend':backend_objs.append(obj)
        else:vc_obj=obj
    require(vc_obj is not None,'objet compute absent')
    vb=scratch/'libkirari_vk_backend.a';vc=scratch/'libkirari_vk_compute.a'
    archive_proofs={vb.name:archive(vb_old,vb,backend_objs),vc.name:archive(vc_old,vc,[vc_obj])}
    module=scratch/'kirari_backend_vulkan.so'
    prior_link=cmd(levels/'relink-logs/module.link.log')
    require(str(vb_old) in prior_link and str(vc_old) in prior_link,'lien ancien incomplet')
    run(rewrite(prior_link,module,{str(vb_old):vb,str(vc_old):vc}),'module.link.log')
    # Recompile harnais + audit CPU avec le header private4 et les mêmes deux archives.
    prev_compile=cmd(levels/'relink-logs/private_window.compile.log')
    old_src=str(corrected/'private_window.cpp')
    require(old_src in prev_compile,'source harnais historique absente')
    prev_link=cmd(levels/'relink-logs/private_window.link.log')
    old_obj=old['outputs']['private_window.cpp.o']['path']
    binaries={}
    for label,source in (('private_window',Path(old_src)),('check_catalog',job/'check_catalog.cpp')):
        obj=objects/(label+'.cpp.o');exe=scratch/label
        argv=rewrite(prev_compile,obj,{old_src:source});argv.insert(1,'-I'+str(overlay))
        run(argv,label+'.compile.log')
        run(rewrite(prev_link,exe,{old_obj:obj,str(vb_old):vb,str(vc_old):vc}),label+'.link.log')
        binaries[label]=exe;records.append(record(obj))
    run([str(binaries['private_window']),'--help'],'private_window.help.log',20)
    prior_gpu=levels/'gpu-publiclibs-combined-s1-v1';old_cache=Path(json.loads((prior_gpu/'scratch.json').read_text())['path'])/'profil/.cache/kirari/engines/vulkan'
    span=next(old_cache.glob('2x_*.ajpvk'));rife=next(old_cache.glob('rife_v4.25*.ajpvk'))
    require(sha(span)=='9964f00d2d35acd6284e26fde171280d9b036911597754f3628ad3dbd6718574' and
            sha(rife)=='afbb1d3eacac909a509c7042fd1fb3f718a273fba8ff0b7d6e56ad8f9d45af02','stock cache modifié')
    run([str(binaries['check_catalog']),str(span),str(rife)],'check-stock-artifacts.log',60)
    # Auditer le catalogue réellement embarqué dans le .so, et non seulement les sources.
    sys.path.insert(0,str(job.parents[1]/'span-qualification'))
    from public_mix_prepare import embedded_table
    want={name:entry for group in cat['catalogs'].values() for name,entry in group['entries'].items()}
    blob=embedded_table(module,want)
    require(all(hashlib.sha256(blob[n]).hexdigest()==entry['sha256'] for n,entry in want.items()),'catalogue lié différent')
    abi=boundary(module);require(abi==old['boundary']['private'] and abi['abi']==66,'ABI/layout')
    total=sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file());require(total<100*1024**2,'scratch relink >100 Mio')
    result={'scope':'private diagnostic only; public stock bytes, four historical validator refusals kept; no GPU',
            'gpu':False,'scratch':str(scratch),'scratch_bytes':total,'catalog_receipt_sha256':sha(job/'catalog-audit-receipt.json'),
            'stock_validation_failures':cat['stock_validation_failures'],'header_sha256':sha(overlay/'gpu/vulkan/backend/tfix_fused_contract.h'),
            'cache_namespace':'private4-public-stock-{fixed,tuned}','archive_proofs':archive_proofs,'objects':records,
            'embedded_byte_exact':len(blob),'abi':abi,'stock_artifact_cpu_check':record(logs/'check-stock-artifacts.log'),
            'outputs':{p.name:record(p) for p in (vb,vc,module,*binaries.values())},
            'unchanged_reader':old['outputs']['kirari-tfix-vk-diagnostic']}
    with (job/'relink-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU PASS public stock cache 2/2, 104 shader arrays exact, ABI66; diagnostic only')


if __name__=='__main__':main()
