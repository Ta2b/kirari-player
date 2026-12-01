#!/usr/bin/env python3
"""CPU-only TFix conf two-phase register reuse, exact private4 public catalogue and five plans."""
import ctypes
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BUILD=UP/'build'
BASE=UP/'rc115-stack-only-candidate';TF=HERE.parent/'slang-cubecl/tfix-glue';COR=TF/'backend-private-corrected-v1';PUB=TF/'backend-public-catalog-v1'
OLD_SRC=COR/'overlay/src';PUB_SRC=PUB/'overlay/src';OLD_G=PUB/'generated-audit/compute';OV=HERE/'overlay/src';DEST=UP/'tfix-conf-pack-reuse-v1';REC=HERE/'prepare-v1.json';CAP=150*1024**2


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def replace(txt,old,new):assert txt.count(old)==1,old;return txt.replace(old,new)


def run(argv,name,timeout=180):
    path=HERE/'logs'/name
    with path.open('x') as f:f.write(shlex.join(map(str,argv))+'\n');f.flush();subprocess.run(list(map(str,argv)),cwd=BUILD,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)
    return list(map(str,argv))


def cmd(path):return shlex.split(Path(path).read_text().splitlines()[0])


def change_output(argv,path):
    a=list(argv);a[a.index('-o')+1]=str(path);return a


def compile_shader(source,out,name):
    argv=['/bin/glslc','--target-env=vulkan1.2','-Werror','-O','-I',str(BUILD/'src/kernels/glsl'),'-I',str(OLD_SRC/'kernels/glsl'),'-o',str(out),str(source)]
    run(argv,name+'.glslc.log');run(['spirv-val','--target-env','vulkan1.2',out],name+'.spirv-val.log')
    dis=subprocess.check_output(['spirv-dis',str(out)],text=True,timeout=30);(HERE/'logs'/(name+'.spvasm')).write_text(dis)
    return {'source_sha256':sha(source),'sha256':sha(out),'bytes':out.stat().st_size,'no_contraction':dis.count('NoContraction'),'pack_half':dis.count(' PackHalf2x16 '),'unpack_half':dis.count(' UnpackHalf2x16 '),'fma_ext':len(re.findall(r'OpExtInst.*\bFma\b',dis)),'command':argv}


def generate_engine():
    rel='gpu/vulkan/backend/tfix_fused_engine.cpp';old=OLD_SRC/rel;out=OV/rel;out.parent.mkdir(parents=True,exist_ok=True);s=old.read_text()
    assert '[36]' not in s and not any('s.v[36]' in p.read_text() for p in (OLD_SRC/'kernels/glsl').glob('tfix_vk*') if p.is_file())
    s=replace(s,'static_assert(layout.x[1] % 128u == 0 && layout.x[2] % 128u == 0 && tfix_in_ld(kTfixX, false) == 26);',
        '''static_assert(layout.x[1] % 128u == 0 && layout.x[2] % 128u == 0 && tfix_in_ld(kTfixX, false) == 26);
// Le grain de la colle conf est un mot : deux pixels du même plan, jamais deux canaux.
static_assert(kTfixSupports==6 && kTfixConf==25 && half_level.plane()%2==0 && half_level.width%2==0);
static_assert(layout.conf_in%2==0 && layout.mask_half%2==0 && layout.conf_out%2==0);
static_assert(layout.conf_in+6*25*static_cast<std::size_t>(half_level.plane())<=layout.mask_half &&
              layout.mask_half+6*static_cast<std::size_t>(half_level.plane())<=layout.conf_out);''')
    s=replace(s,'  const auto s = window_shape(2);\n  const std::array<U, 4> n{36 * pixels / 2, static_cast<U>(6 * (kTfixConf + 1) * half_level.plane() / 2),',
        '''  const auto s = window_shape(2);
  if (s[26]!=0 || s[36]!=0 || s[39]!=25)
    return refuse(RefusalCode::InputMismatch, "TemporalFix Vulkan : contrat conf CHW/phase différent");
  auto shapePrep=s;
  shapePrep[36]=1;
  auto prep=record(5,final,shapePrep,static_cast<U>(6*5*half_level.plane()/2),true);
  if (!prep) return std::unexpected(prep.error());
  const std::array<U, 4> n{36 * pixels / 2, static_cast<U>(6 * 8 * half_level.plane() / 2),''')
    s=replace(s,'  if (auto ok = submit(q, std::move(r[3])); !ok) return ok;\n  if (auto ok = submit(q, std::move(r[4])); !ok) return ok;',
        '''  if (auto ok = submit(q, std::move(r[3])); !ok) return ok;
  // La préparation n'écrit que ses plans CHW conf/mask, la passe directe les autres.
  // La dépendance de file et la barrière finale de Recorder protègent le consommateur réseau.
  if (auto ok = submit(q, std::move(*prep)); !ok) return ok;
  if (auto ok = submit(q, std::move(r[4])); !ok) return ok;''')
    out.write_text(s);return old,out


def archive(old,out,replacement):
    shutil.copy2(old,out);names=subprocess.check_output(['ar','t',str(old)],text=True).splitlines();assert names.count(replacement.name)==1
    subprocess.run(['ar','rcs',str(out),str(replacement)],check=True);assert subprocess.check_output(['ar','t',str(out)],text=True).splitlines()==names
    def member(file,name):return hashlib.sha256(subprocess.check_output(['ar','p',str(file),name])).hexdigest()
    assert len(names)==len(set(names));changed=[n for n in names if member(old,n)!=member(out,n)];assert changed==[replacement.name]
    return {'source_sha256':sha(old),'sha256':sha(out),'changed_members':changed,'unchanged_members':len(names)-1}


def abi(path):
    lib=ctypes.CDLL(str(path));lib.kirari_backend_abi.restype=ctypes.c_int;lib.kirari_backend_layout.restype=ctypes.c_uint64
    symbols=subprocess.check_output(['nm','-D','--defined-only',str(path)],text=True).splitlines()
    return {'abi':lib.kirari_backend_abi(),'layout':lib.kirari_backend_layout(),'exports':sorted(r.split()[-1] for r in symbols)}


def main():
    assert not REC.exists() and not DEST.exists() and not (HERE/'logs').exists() and shutil.disk_usage(UP).free>CAP+128*1024**2
    pub=json.loads((PUB/'relink-receipt.json').read_text());audit=json.loads((PUB/'catalog-audit-receipt.json').read_text());load=json.loads((PUB/'loadonly-build-receipt-v3.json').read_text())
    base=HERE.parent/'tfix-private-stage-diagnostic-v1';diag=json.loads((base/'diagnostic.json').read_text());assert diag['complete'] and diag['output_exact']
    outputs=pub['outputs'];assert all(sha(v['path'])==v['sha256'] for v in outputs.values()) and sha(load['object']['path'])==load['object']['sha256']
    DEST.mkdir();(HERE/'logs').mkdir();obj=DEST/'objects';obj.mkdir();gen=DEST/'spirv';gen.mkdir()
    old_shader=OLD_SRC/'kernels/glsl/tfix_vk_conf.comp';new_shader=OV/'kernels/glsl/tfix_vk_conf.comp';original=compile_shader(old_shader,gen/'original.spv','original-conf');candidate=compile_shader(new_shader,gen/'tfix_vk_conf.spv','candidate-conf')
    entry=audit['catalogs']['compute']['entries']['tfix_vk_conf'];assert original['sha256']==entry['sha256']==sha(OLD_G/'tfix_vk_conf.spv') and candidate['sha256']!=original['sha256'] and candidate['no_contraction']>0
    blob=(gen/'tfix_vk_conf.spv').read_bytes();words=struct.unpack('<'+'I'*(len(blob)//4),blob);(gen/'tfix_vk_conf.spv.inc').write_text(''.join(f'0x{x:08x}u,\n' for x in words))
    table=gen/'kirari_vk_compute_spirv.cpp';shutil.copy2(OLD_G/table.name,table)
    assert sha(table)==sha(OLD_G/table.name);old_engine,new_engine=generate_engine();rec={'gpu_accessed':False,'original_shader':original,'candidate_shader':candidate,'engine_source_sha256':{'base':sha(old_engine),'new':sha(new_engine)},'scope':'one conf shader and one engine TU; exact original public catalogue except this private glue shader; no graph/model changes'}
    # Exact previous compile arguments, same private4 contract header first, only source and output changed.
    argv=cmd(PUB/'relink-logs/tfix_fused_engine.cpp.compile.log');assert str(old_engine) in argv;argv=[str(new_engine) if x==str(old_engine) else x for x in argv];eobj=obj/'tfix_fused_engine.cpp.o';rec['engine_compile']=run(change_output(argv,eobj),'engine.compile.log')
    argv=cmd(PUB/'relink-logs/kirari_vk_compute_spirv.cpp.compile.log');old_table=str(OLD_G/table.name);assert old_table in argv
    argv=[str(table) if x==old_table else x for x in argv];argv.insert(1,'-I'+str(gen));cobj=obj/'kirari_vk_compute_spirv.cpp.o';rec['table_compile']=run(change_output(argv,cobj),'table.compile.log')
    vb=DEST/'libkirari_vk_backend.a';vc=DEST/'libkirari_vk_compute.a';old_vb=outputs[vb.name]['path'];old_vc=outputs[vc.name]['path']
    rec['archive_proofs']={vb.name:archive(old_vb,vb,eobj),vc.name:archive(old_vc,vc,cobj)}
    module=DEST/'kirari_backend_vulkan.so';runner=DEST/'private_window_loadonly_conf_reuse';commands={}
    for label,log,output in (('module','module.link.log',module),('runner','loadonly-v3.link.log',runner)):
        argv=cmd(PUB/'relink-logs'/log);assert old_vb in argv and old_vc in argv;argv=[str(vb) if x==old_vb else str(vc) if x==old_vc else x for x in argv];commands[label]=run(change_output(argv,output),label+'.link.log')
    rec['link']=commands;old_module=Path(outputs[module.name]['path']);assert abi(old_module)==abi(module);rec['abi']=abi(module)
    old_bytes=old_module.read_bytes();new_bytes=module.read_bytes();exe_bytes=runner.read_bytes();proof={}
    for group in ('backend','compute'):
        for n,value in audit['catalogs'][group]['entries'].items():
            path=PUB/'generated-audit'/group/(n+'.spv');b=path.read_bytes();assert sha(path)==value['sha256'] and b in old_bytes
            if group=='compute' and n=='tfix_vk_conf':assert blob in new_bytes and blob in exe_bytes and b not in new_bytes;continue
            assert b in new_bytes and b in exe_bytes;proof[group+'/'+n]=value['sha256']
    rec['unchanged_shader_blobs']=proof;rec['module']={'path':str(module),'sha256':sha(module)};rec['runner']={'path':str(runner),'sha256':sha(runner),'loadonly_object_sha256':load['object']['sha256']}
    run([runner,'--help'],'runner.help.log',20)
    # Compile a tiny actual layout contract and run it without constructing a Vulkan context.
    prog=DEST/'layout-probe';layout_src=HERE/'layout_probe.cpp';layout_args=['/usr/bin/c++','-std=c++23','-O2','-Werror','-DKIRARI_BOUNDARY_HASH=0xf0c8ed2b280f0543ULL','-I'+str(PUB_SRC),'-I'+str(OLD_SRC),'-I'+str(BASE/'src'),str(layout_src),'-o',str(prog)]
    run(layout_args,'layout.compile.log');value=subprocess.check_output([str(prog)],text=True,timeout=10).strip();assert value.endswith('ownership=exact');rec['layout_cpu']={'source_sha256':sha(layout_src),'binary_sha256':sha(prog),'result':value}
    # The five original read-only graph plans remain untouched; new copy has no stale pipeline cache.
    old_cache=Path(diag['cmd'][2]);new_cache=DEST/'cache';(new_cache/'vulkan').mkdir(parents=True);files={}
    for name,digest in diag['artifacts_before'].items():
        source=old_cache/name;target=new_cache/name;assert sha(source)==digest;shutil.copy2(source,target);assert sha(target)==digest
        files[name]={'sha256':digest,'bytes':target.stat().st_size,'inode':target.stat().st_ino,'mtime_ns':target.stat().st_mtime_ns}
    assert len(files)==5 and all(sha(p)==h for p,h in diag['inputs'].items());rec['cached_graphs']=files;rec['cache']=str(new_cache);rec['original_diag_sha256']=sha(base/'diagnostic.json');rec['inputs']=diag['inputs'];rec['expected_reference_sha256']=diag['reference_sha256'];rec['expected_original_output_sha256']=sha(diag['cmd'][4]);rec['original_command']=diag['cmd']
    rec['quality_command']=[str(runner),'run',str(new_cache),diag['cmd'][3],str(DEST/'quality-first013.f16'),*diag['cmd'][5:9],diag['cmd'][9],'quality']
    rec['scratch_bytes']=sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file());assert rec['scratch_bytes']<CAP-32*1024**2
    REC.write_text(json.dumps(rec,indent=2)+'\n');print('CPU TFix conf reuse private4 PASS',candidate['sha256'],rec['module']['sha256'],rec['scratch_bytes'])


if __name__=='__main__':main()
