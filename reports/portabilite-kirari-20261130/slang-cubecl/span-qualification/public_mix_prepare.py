#!/usr/bin/env python3
"""Corrige uniquement la provenance SPIR-V du harnais mix, par table ELF du vrai paquet RC11."""
import json
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess

from full_mix import HERE,ROOT,FULL,need,sha,dump,preflight

UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BUILD=UP/'build'
GEN=BUILD/'src/gpu/vulkan/backend/kirari_vk_backend_spirv'
PUBLIC=Path('/dev/shm/kirari-rc11-published.mxqODU/app/kirari-linux-x64/kirari_backend_vulkan.so')
PUBLIC_SHA='bf4072fd7d61005b0076dcdb933db5c1de586bdc16f3bdeccbd386d942ddc995'
LOCAL=UP/'cert-exact-stage/stage/kirari_backend_vulkan.so'
ARTIFACT_FNV={'net_conv_coopmat_f16':'8c8cf3192d2515b2','net_depth_space_f16':'cb362535b8e44304'}
ARCHIVE='src/gpu/vulkan/backend/libkirari_vk_backend.a'
OUT=HERE/'mix-public-cpu-v3';SCRATCH=Path('/dev/shm/kirari-span-mix-public-v3')


def fnv(b):
    h=0xcbf29ce484222325
    for x in b:h=((h^x)*0x100000001b3)&0xffffffffffffffff
    return f'{h:016x}'


def segments(p):
    rows=[]
    for l in subprocess.check_output(['readelf','-Wl',p],text=True).splitlines():
        if l.lstrip().startswith('LOAD '):
            a=l.split();rows.append((int(a[1],16),int(a[2],16),int(a[4],16)))
    return rows


def offset(seg,addr,n):
    match=[off+addr-va for off,va,size in seg if va<=addr and addr+n<=va+size]
    need(len(match)==1,'adresse ELF non ambiguë');return match[0]


def relocations(p):
    rows={}
    for l in subprocess.check_output(['readelf','-rW',p],text=True).splitlines():
        a=l.split()
        if len(a)==4 and a[2]=='R_X86_64_RELATIVE':rows[int(a[0],16)]=int(a[3],16)
    return rows


def public_table(p,names):
    b=p.read_bytes();seg=segments(p);rel=relocations(p);result={}
    for name in names:
        candidates=[];needle=name.encode()+b'\0'
        for address,addend in rel.items():
            try:off=offset(seg,addend,len(needle))
            except RuntimeError:continue
            if b[off:off+len(needle)]!=needle:continue
            try:row=offset(seg,address-8,32)
            except RuntimeError:continue
            length,ptr,words,n=struct.unpack_from('<4Q',b,row)
            if length!=len(name) or ptr!=addend or rel.get(address+8)!=words or not 5<n<262144:continue
            try:word_off=offset(seg,words,n*4)
            except RuntimeError:continue
            blob=b[word_off:word_off+4*n]
            if blob[:4]!=b'\x03\x02\x23\x07':continue
            candidates.append((address,word_off,blob))
        need(len(candidates)==1,'table public ambiguë '+name)
        rel_addr,off,blob=candidates[0];result[name]=(rel_addr,off,blob)
    return result


def embedded_table(p,names):
    b=p.read_bytes();seg=segments(p);known={};wanted=set(names)
    for l in subprocess.check_output(['nm','-aSC',p],text=True).splitlines():
        m=re.fullmatch(r'([0-9a-f]+) ([0-9a-f]+) r .*::k_(\w+)',l)
        if not m or m[3] not in wanted:continue
        need(m[3] not in known,'symboles dupliqués');a,n=int(m[1],16),int(m[2],16);off=offset(seg,a,n);known[m[3]]=b[off:off+n]
    need(set(known)==wanted,'table ELF liée incomplète')
    return known


def run(args,name):
    args=list(map(str,args));log=OUT/name
    with log.open('x') as f:
        print(shlex.join(args),file=f,flush=True);subprocess.run(args,cwd=BUILD,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
    return log


def main():
    full,mix,pre=preflight(small=False);old=Path(mix['scratch']);artifact=Path(mix['artifact'])
    need(sha(PUBLIC)==PUBLIC_SHA and sha(LOCAL)=='47829cb4b2f991ae95f63b2d4daa238ca777bf4cbe7c855d2e9896c5da71336a','provenance package')
    OUT.mkdir();SCRATCH.mkdir();gen=OUT/'spv';gen.mkdir()
    table_source=GEN/'kirari_vk_backend_spirv.cpp';source=table_source.read_text();local_names=re.findall(r'SpirvShader\{"([^"]+)"',source)
    need(len(local_names)==36 and len(set(local_names))==36,'catalogue différent')
    # Le paquet public ne contient pas l'extension FP8 optionnelle (absente du vrai tableau).
    optional='net_conv_coopmat_fp8_f16';names=[n for n in local_names if n!=optional]
    try:public_table(PUBLIC,[optional])
    except RuntimeError as exc:need(str(exc)=='table public ambiguë '+optional,'inspection optionnelle inattendue')
    else:raise RuntimeError('FP8 public présent contrairement au relevé')
    raw=public_table(PUBLIC,names)
    addresses=[raw[n][0] for n in names];need(len(names)==35 and addresses==list(range(addresses[0],addresses[0]+32*35,32)),'table public non contiguë')
    local=embedded_table(LOCAL,local_names);original=embedded_table(old/'mix-vkgraph',local_names)
    # La garde stricte elle-même passe puis abaisse les graphes de référence et jumeau float.
    # Ne pas forcer un vieux module que le validateur actuel refuse sur un chemin consommé.
    planlog=run([HERE/'artifact-plan-cpu/artifact_shaders','--plan',artifact],'required-route-cpu.log')
    required={l.split('\t')[2] for l in planlog.read_text().splitlines()[1:]}
    need(required=={'net_conv','net_depth_space','net_conv_f16','net_depth_space_f16','net_conv_coopmat_f16','net_conv_coopmat_acc16'},'fermeture GPU inattendue')
    known_unused_invalid={'net_copy','net_pad','net_copy_f16','net_pad_f16'};failed=set()
    records=[]
    for name in names:
        reloc,off,blob=raw[name];need(local[name]==original[name]==(GEN/(name+'.spv')).read_bytes(),'base locale / harnais différents')
        p=gen/(name+'.spv');p.write_bytes(blob)
        cmd=['/usr/bin/spirv-val','--target-env','vulkan1.2',str(p)]
        with (OUT/(name+'.val.log')).open('x') as f:
            print(shlex.join(cmd),file=f,flush=True);code=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=30).returncode
        if code:
            failed.add(name);need(name in known_unused_invalid and name not in required,'module consommé ou échec nouveau '+name)
        words=struct.unpack(f'<{len(blob)//4}I',blob)
        (gen/(name+'.spv.inc')).write_text(',\n'.join(f'0x{x:08x}u' for x in words)+',\n')
        records.append({'name':name,'public_shader_table_relocation':hex(reloc),'file_offset':off,'bytes':len(blob),
                        'public_sha256':sha(p),'public_fnv':fnv(blob),'local_fnv':fnv(local[name]),'local_equal_public':local[name]==blob,
                        'required_span_gate':name in required,'spirv_val_exit':code})
    need(failed==known_unused_invalid and not failed&required,'audit validation public non conforme')
    for name,expect in ARTIFACT_FNV.items():need(fnv(raw[name][2])==expect,'FNV public ne correspond pas au cache')
    # Même implémentation generated-table que RC11, retirer uniquement la ligne et le blob
    # non présents dans le catalogue public (pas de FP8 dans SPAN M17 FP16).
    source,n=re.subn(r'constexpr std::uint32_t k_'+optional+r'\[\] = \{\n#include "'+optional+r'\.spv\.inc"\n\};\n','',source)
    need(n==1,'déclaration FP8 à retirer absente')
    source,n=re.subn(r'    SpirvShader\{"'+optional+r'", k_'+optional+r'\},\n','',source)
    need(n==1,'entrée FP8 à retirer absente')
    src=gen/table_source.name;src.write_text(source)
    obj=OUT/'kirari_vk_backend_spirv.cpp.o';row=next(x for x in json.loads((BUILD/'compile_commands.json').read_text()) if x['file']==str(table_source))
    cmd=shlex.split(row['command']);cmd[cmd.index('-o')+1]=str(obj);cmd[cmd.index('-c')+1]=str(src)
    run(cmd+['-Werror'],'table.compile.log')
    archive=OUT/'libkirari_vk_backend.a';shutil.copy2(BUILD/ARCHIVE,archive)
    members=subprocess.check_output(['ar','t',archive],text=True).splitlines();need(members.count(obj.name)==1,'membre shader stock absent')
    run(['ar','rcs',archive,obj],'archive.log');need(subprocess.check_output(['ar','t',archive],text=True).splitlines()==members,'membres archive changés')
    # Même objet mix déjà attesté, aucune réécriture de son algorithme, aucune modification du cache.
    cmd=shlex.split((old/'link.log').read_text().splitlines()[0]);need(str(old/'mix.o') in cmd and cmd.count(ARCHIVE)==1,'lien initial différent')
    cmd[cmd.index(ARCHIVE)]=str(archive);cmd[cmd.index('-o')+1]=str(SCRATCH/'mix-vkgraph');run(cmd,'mix.link.log')
    linked=embedded_table(SCRATCH/'mix-vkgraph',names);need(all(linked[n]==raw[n][2] for n in names),'table finale différente du paquet')
    # Validateur RC11 officiel source/API : désérialise le cache intact, compare à la table relinkée.
    check_obj=OUT/'artifact_shaders.o';cmd=shlex.split((HERE/'artifact-cpu/compile.log').read_text().splitlines()[0]);cmd[cmd.index('-o')+1]=str(check_obj);run(cmd,'checker.compile.log')
    cmd=shlex.split((HERE/'artifact-cpu/link.log').read_text().splitlines()[0]);cmd[cmd.index(ARCHIVE)]=str(archive)
    cmd[cmd.index(str(HERE/'artifact-cpu/artifact_shaders.o'))]=str(check_obj);checker=OUT/'artifact_shaders';cmd[cmd.index('-o')+1]=str(checker)
    run(cmd,'checker.link.log');result=run([checker,artifact],'checker-artifact.log').read_text().splitlines()[1:]
    need(len(result)==2 and all(l.endswith('\tMATCH') for l in result),'authentification cache CPU non verte')
    actual=run([checker,'--table'],'checker-table.log').read_text().splitlines()[1:]
    want=[f'{r["name"]}\t{r["public_fnv"]}\t{r["bytes"]}' for r in records]
    need(actual==want,'table linkée validateur différente')
    prep=dict(mix);prep['scratch']=str(SCRATCH);prep['binary_sha256']=sha(SCRATCH/'mix-vkgraph')
    prep['future_commands_require_owner_gpu_authorization']={cell:{phase:[str(x).replace(str(old),str(SCRATCH)) for x in argv] for phase,argv in phases.items()}
                                                            for cell,phases in mix['future_commands_require_owner_gpu_authorization'].items()}
    prep['scope']='Provenance publique exacte shader table, même objet et même cache public; GPU non exécuté'
    prep['public_module_sha256']=PUBLIC_SHA;prep['old_mix_object_sha256']=sha(old/'mix.o');prep['private_shader_archive_sha256']=sha(archive)
    prep['public_shader_table']=records;prep['public_shader_absent_optional']=[optional];prep['cpu_artifact_shader_check']=result;prep['cpu_route_no_gpu']=True
    prep['required_span_gate_shaders']=sorted(required);prep['unused_public_shaders_rejected_by_installed_validator']=sorted(failed)
    dump(OUT/'mix-public-prepare-v1.json',prep)
    print('CPU public provenance PASS',len(records),'shaders, cache intact, binaire',prep['binary_sha256'])


if __name__=='__main__':main()
