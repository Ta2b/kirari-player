"""Relink CPU privé exact des niveaux TFix : aucun GPU, aucune modification du témoin."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
build=up/'build'
old=job.parent/'backend-private-corrected-v1'
reviewed=job.parent/'backend-private-reviewed'
new=job/'overlay/src'
scratch=up/'tfix-vulkan-private-levels-v1'
logs=job/'relink-logs'


def require(ok,why):
    if not ok:raise RuntimeError(why)


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def record(p):
    return {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}


def checked(info):
    p=Path(info['path']);require(p.is_file() and p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],'artefact historique modifié')
    return p


def run(args,name,timeout=180):
    with (logs/name).open('x') as f:
        f.write(shlex.join(args)+'\n');f.flush();subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)


def command(log):return shlex.split(log.read_text().splitlines()[0])


def rewrite(cmd,replace,dest):
    result=[];skip=False
    for token in cmd:
        if skip:skip=False;continue
        if token=='-o':result.extend((token,str(dest)));skip=True;continue
        result.append(str(replace.get(token,token)))
    require(result.count('-o')==1,'commande lien invalide')
    return result


def archive(src,dst,replacements):
    shutil.copyfile(src,dst)
    before=subprocess.check_output(['ar','t',str(src)],text=True).splitlines()
    byname={p.name:p for p in replacements}
    require(len(before)==len(set(before)) and len(byname)==len(replacements) and byname.keys()<=set(before),'archive/membres inattendus')
    run(['ar','rcs',str(dst),*map(str,replacements)],dst.name+'.archive.log')
    after=subprocess.check_output(['ar','t',str(dst)],text=True).splitlines()
    require(before==after,'inventaire archive changé')
    # Vérifier individuellement les bytes réellement consommés, pas seulement la liste de noms.
    for name in after:
        actual=hashlib.sha256(subprocess.check_output(['ar','p',str(dst),name])).hexdigest()
        expected=sha(byname[name]) if name in byname else hashlib.sha256(subprocess.check_output(['ar','p',str(src),name])).hexdigest()
        require(actual==expected,f'membre archive inattendu : {name}')
    return {'members':len(after),'replaced':sorted(byname),'untouched_byte_exact':True}


def boundary(path):
    dll=ctypes.CDLL(str(path),mode=os.RTLD_NOW|os.RTLD_LOCAL)
    abi=dll.kirari_backend_abi;abi.restype=ctypes.c_int
    layout=dll.kirari_backend_layout;layout.restype=ctypes.c_uint64
    return {'abi':abi(),'layout':f'{layout():016x}'}


def main():
    os.nice(10)
    prior=json.loads((old/'relink-receipt.json').read_text());pr=json.loads((reviewed/'relink-receipt.json').read_text())
    compiled=json.loads((job/'compile-receipt-v2.json').read_text());patch=json.loads((job/'patch-receipt.json').read_text())
    require(patch['apply_byte_exact'] and patch['patch_sha256']==sha(job/'tfix-private-levels-delta.patch') and not prior['gpu'],'patch/reçu invalide')
    require(sha(old/'rc11-tfix-vulkan-corrected.patch')==patch['base_combined_patch_sha256'],'base corrigée modifiée')
    for row in patch['files']:
        require(sha(job/'overlay'/row['file'])==row['overlay_sha256'] and sha(old/'overlay'/row['file'])==row['base_sha256'],'source delta différente')
    require(shutil.disk_usage(up).free>1024**3,'disque insuffisant')
    scratch.mkdir();logs.mkdir()
    objects={Path(v['object']).name:Path(v['object']) for v in compiled['objects']}
    for v in compiled['objects']:
        require(sha(v['object'])==v['object_sha256'] and sha(v['source'])==v['source_sha256'],'objet nouveau modifié')
    require(set(objects)=={'tfix_fused_engine.cpp.o','vulkan_tfix_fused.cpp.o','vulkan_backend.cpp.o','chain_temporal.cpp.o'},'objet non couvert')
    base_backend=checked(prior['outputs']['libkirari_vk_backend.a'])
    base_app=checked(prior['outputs']['libkirari_app.a'])
    compute=checked(prior['outputs']['libkirari_vk_compute.a'])
    old_diag=command(reviewed/'relink-logs/diagnostic-reader.link.log')
    diag_archive=Path(next(x for x in old_diag if x.endswith('/libkirari_app_diagnostic.a')))
    require(sha(diag_archive)==pr['diagnostic_reader']['archive_sha256'],'archive diagnostic historique différente')
    for name in ('kirari','kirari_backend_vulkan.so'):checked(prior['outputs'][name])
    checked(prior['private_window']);checked(prior['diagnostic_reader'])
    vb=scratch/'libkirari_vk_backend.a';app=scratch/'libkirari_app.a';diag=scratch/'libkirari_app_diagnostic.a'
    archive_proofs={
        vb.name:archive(base_backend,vb,[objects[x] for x in ('tfix_fused_engine.cpp.o','vulkan_tfix_fused.cpp.o','vulkan_backend.cpp.o')]),
        app.name:archive(base_app,app,[objects['chain_temporal.cpp.o']]),
        diag.name:archive(diag_archive,diag,[objects['chain_temporal.cpp.o']])}
    entry=next(r for r in pr['objects'] if Path(r['object']).name=='entry.cpp.o')
    require(sha(entry['object'])==entry['sha256'],'entry privé historique non authentifié')
    plugin=scratch/'kirari_backend_vulkan.so';reader=scratch/'kirari';diagnostic=scratch/'kirari-tfix-vk-diagnostic'
    p_cmd=command(old/'relink-logs/kirari_backend_vulkan.so.link.log')
    require(str(base_backend) in p_cmd and str(compute) in p_cmd and entry['object'] in p_cmd,'lien module historique')
    run(rewrite(p_cmd,{str(base_backend):vb},plugin),'module.link.log')
    a_cmd=command(reviewed/'relink-logs/kirari.link.log')
    historical_app=pr['outputs']['libkirari_app.a']['path']
    require(historical_app in a_cmd and pr['outputs']['libkirari_app.a']['sha256']==prior['outputs']['libkirari_app.a']['sha256'],'lien app historique')
    run(rewrite(a_cmd,{historical_app:app},reader),'reader.link.log')
    run(rewrite(old_diag,{str(diag_archive):diag},diagnostic),'diagnostic.link.log')
    # Le harnais utilise le contrat privé changé : recompilation explicite du même code.
    w_cmd=command(old/'relink-logs/private_window.compile.log')
    require(str(old/'private_window.cpp') in w_cmd and sha(old/'private_window.cpp')==prior['private_window']['source_sha256'],'source harnais différente')
    w_obj=scratch/'private_window.cpp.o';w_bin=scratch/'private_window'
    w_args=rewrite(w_cmd,{},w_obj);w_args.insert(1,'-I'+str(new))
    run(w_args,'private_window.compile.log')
    w_link=command(old/'relink-logs/private_window.link.log')
    historical_obj=next(x for x in w_link if x.endswith('/private_window.cpp.o'))
    require(str(base_backend) in w_link and str(compute) in w_link,'lien harnais historique')
    run(rewrite(w_link,{historical_obj:w_obj,str(base_backend):vb},w_bin),'private_window.link.log')
    stock=boundary(build/'src/gpu/vulkan/backend/kirari_backend_vulkan.so');private=boundary(plugin)
    require(stock==private==prior['boundary']['private'] and private['abi']==66,'ABI/layout')
    for p in (reader,diagnostic):run([str(p),'--version'],p.name+'.version.log',20)
    run([str(w_bin),'--help'],'private_window.help.log',20)
    bytes_total=sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file())
    require(bytes_total<200*1024**2,'budget relink disque >200 Mio')
    result={'scope':'private relink CPU only, corrected S1 archived inputs unchanged, no main, no device',
            'gpu':False,'scratch':str(scratch),'scratch_bytes':bytes_total,'patch_sha256':patch['patch_sha256'],
            'objects':compiled['objects'],'archive_proofs':archive_proofs,
            'boundary':{'stock':stock,'private':private,'device_created':False},
            'shaders_reused_exact':prior['shaders'],'compute_archive_reused':record(compute),
            'outputs':{p.name:record(p) for p in (vb,app,diag,plugin,reader,diagnostic,w_obj,w_bin)}}
    with (job/'relink-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU PASS relink 3 archives, module app diagnostic harnais, ABI66, no GPU',bytes_total)


if __name__=='__main__':main()
