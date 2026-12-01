#!/usr/bin/env python3
"""CPU-only convergence of independently qualified TFix private4 and RIFE wide image.

Preserve the exact public stock shader catalog (TFix private4) and add separate
RIFE glue blobs. RIFE derived plans must be rebuilt; local-catalog caches are
not transferable. No production source, GPU, cache, or public artifact mutated.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130'
BASE=UP/'rc115-stack-only-candidate/src'
BUILD=UP/'build'
TF=HERE/'slang-cubecl/tfix-glue'
CAT=TF/'backend-public-catalog-v1'
RIFE=HERE/'rife-fused-diagnostic'
WIDE=RIFE/'wide-private/engine-private'
DEST=UP/'portable-combined-wide-tfix-v1'
REPORT=HERE/'combined-private-wide-tfix-v1'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def need(ok,why):
    if not ok:raise RuntimeError(why)


def read(p):return json.loads(Path(p).read_text())
def command(p):return shlex.split(Path(p).read_text().splitlines()[0])


def run(cmd,log,env=None):
    with (REPORT/log).open('x') as f:
        f.write(shlex.join(cmd)+'\n');f.flush();subprocess.run(cmd,cwd=BUILD,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)


def replace_output(cmd,out):
    need(cmd.count('-o')==1,'unique output option');cmd=list(cmd);cmd[cmd.index('-o')+1]=str(out);return cmd


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--preflight',action='store_true');parser.add_argument('--finish-existing',action='store_true');args=parser.parse_args()
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU compilation only')
    need(shutil.disk_usage(UP).free>2*1024**3,'disk margin below 2GiB')
    tr=read(CAT/'relink-receipt.json');stage=read(CAT/'stage-reader-receipt.json');wr=read(WIDE/'build-v1.json')
    need(not tr['gpu'] and not wr['gpu_accessed'] and tr['abi']=={'abi':66,'layout':'b7be1118b57903de'},'base receipts')
    original=Path(tr['outputs']['libkirari_vk_backend.a']['path']);compute=Path(tr['outputs']['libkirari_vk_compute.a']['path']);stock=Path(tr['outputs']['kirari_backend_vulkan.so']['path'])
    for path in (original,compute,stock):need(sha(path)==tr['outputs'][path.name]['sha256'],'TFix parent changed '+path.name)
    stage0=Path(stage['reader']['path']).parent;need(sha(stage0/'kirari')==stage['reader']['sha256'] and sha(stage0/'kirari_backend_vulkan.so')==stage['module']['sha256']==sha(stock),'stage parent changed')
    overlay=WIDE/'overlay/src';wd=overlay/'gpu/vulkan/backend'
    for name,row in wr['sources'].items():
        need(sha(BASE/'gpu/vulkan/backend'/name)==row['base_sha256'] and sha(wd/name)==row['overlay_sha256'],'RIFE source changed '+name)
    need(sha(wd/'vulkan_backend.cpp')==sha(BASE/'gpu/vulkan/backend/vulkan_backend.cpp'),'RIFE unexpected overlapping cpp changes')
    layers=[CAT/'overlay/src',TF/'backend-private-levels-v1/overlay/src',TF/'backend-private-corrected-v1/overlay/src']
    tfix_src=layers[-1]/'gpu/vulkan/backend/vulkan_backend.cpp'
    prior=read(TF/'backend-private-corrected-v1/patch-manifest.json')
    need(prior['combined']['apply_byte_exact'] and sha(TF/'backend-private-corrected-v1/rc11-tfix-vulkan-corrected.patch')==prior['combined']['patch_sha256'],'TFix corrected patch changed')
    for row in prior['combined']['files']:
        candidate=layers[-1].parent/row['file'];need(sha(candidate)==row['overlay_sha256'],'TFix overlay changed '+row['file'])
    levels=read(TF/'backend-private-levels-v1/patch-receipt.json')
    need(levels['apply_byte_exact'],'levels patch not exact')
    for row in levels['files']:need(sha(layers[1].parent/row['file'])==row['overlay_sha256'],'TFix levels overlay changed '+row['file'])
    need(sha(layers[0]/'gpu/vulkan/backend/tfix_fused_contract.h')==tr['header_sha256'],'private4 header changed')
    # Three known consumers of the changed header, plus entry compiled against TFix private layout.
    consumers={'rife_fused_engine.cpp','vulkan_backend.cpp','vulkan_rife_fused.cpp'}
    need({x.removesuffix('.o') for x in wr['private_header_consumers']}==consumers,'unexpected dependency closure')
    if args.preflight:print('PASS combined source and parent archive preflight');return
    generated=DEST/'rife-shaders';obj=DEST/'objects'
    if not args.finish_existing:DEST.mkdir();REPORT.mkdir();generated.mkdir();obj.mkdir()
    else:need(DEST.is_dir() and REPORT.is_dir() and generated.is_dir() and obj.is_dir() and not (REPORT/'build-receipt.json').exists(),'no unfinished compilation')
    sys.path.insert(0,str(RIFE));import mixed_engine_build as eb
    if args.finish_existing:
        shaders={k:sha(generated/(k+'.spv')) for k in wr['shaders']}
        need((generated/'mixed_spirv.h').is_file(),'shader header absent')
    else:shaders=eb.regenerate(generated,read(RIFE/'mixed-build-v1.json'))
    need(shaders==wr['shaders'],'private glue differs')
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=''
    commands={};objects={}
    for name in sorted(consumers|{'entry.cpp'}):
        if name=='vulkan_backend.cpp':
            cmd=command(CAT/'relink-logs/vulkan_backend.cpp.compile.log');source=tfix_src
            cmd=[cmd[0],'-I'+str(overlay),'-I'+str(generated),*cmd[1:]]
        else:
            cmd=list(wr['commands'][name]);source=wd/name
            # Replace only the obsolete generated header location; insert TFix layers ahead of RC11.
            cmd=[('-I'+str(generated)) if t.startswith('-I/dev/shm/kirari-rife-engine-wide-private-v1/compile') else t for t in cmd]
            baseflag='-I'+str(BASE);need(cmd.count(baseflag)==1,'include base unique');idx=cmd.index(baseflag);cmd[idx:idx]=['-I'+str(p) for p in layers]
        need(str(source) in cmd,'source command differs '+name)
        out=obj/(name+'.o');cmd=replace_output(cmd,out)
        if args.finish_existing:need(out.is_file() and out.stat().st_size>0 and command(REPORT/(name+'.compile.log'))==cmd,'existing object/command mismatch '+name)
        else:run(cmd,name+'.compile.log',env)
        commands[name]=cmd;objects[out.name]=out
    archive=DEST/'libkirari_vk_backend.a'
    if not args.finish_existing:shutil.copyfile(original,archive)
    names=subprocess.check_output(['ar','t',str(original)],text=True).splitlines();repl={k:v for k,v in objects.items() if k!='entry.cpp.o'}
    need(len(names)==len(set(names)) and set(repl)<=set(names),'archive replacement invalid')
    if not args.finish_existing:run(['ar','rcs',str(archive),*map(str,repl.values())],'archive.log',env)
    need(subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()==names,'archive member list changed')
    for name in names:
        actual=hashlib.sha256(subprocess.check_output(['ar','p',str(archive),name])).hexdigest()
        expect=sha(repl[name]) if name in repl else hashlib.sha256(subprocess.check_output(['ar','p',str(original),name])).hexdigest()
        need(actual==expect,'unexpected object change '+name)
    plugin=DEST/'kirari_backend_vulkan.so';link=command(CAT/'relink-logs/module.link.log')
    entry=[t for t in link if t.endswith('/entry.cpp.o')];need(len(entry)==1 and str(original) in link and str(compute) in link,'parent link invalid')
    link=[str(obj/'entry.cpp.o') if t==entry[0] else str(archive) if t==str(original) else t for t in link];link=replace_output(link,plugin)
    if args.finish_existing:need(plugin.is_file() and command(REPORT/'module.link.log')==link,'existing link mismatch')
    else:run(link,'module.link.log',env)
    # The TFix opt-in is owned by the APP, not by the module. The module retains the namespace/contract.
    blob=plugin.read_bytes();need(b'RIFE_VK_MIXED_WIDE_PRIVATE_V1' in blob and b'KIRARI_AB_RIFE_VK_GRID_WIDE_PRIVATE' in blob and
        b'tfix-fused-vk-private4-public-stock:' in blob and b'KIRARI_AB_TFIX_VK_PRIVATE' in (stage0/'kirari').read_bytes(),'feature guards not embedded')
    embedded={k:blob.count((generated/(k+'.spv')).read_bytes()) for k in shaders};need(all(n>=1 for n in embedded.values()),'private glue blob missing')
    # Exact parent catalog object retained byte-for-byte; verify all generated backend SPIR-V bytes in final ELF too.
    catalog={p.name:blob.count(p.read_bytes()) for p in (CAT/'generated/backend').glob('*.spv')}
    need(catalog and all(n>=1 for n in catalog.values()),'parent catalog blob disappeared')
    assets=DEST/'stage';assets.mkdir();shutil.copy2(stage0/'kirari',assets/'kirari');shutil.copy2(plugin,assets/plugin.name)
    for p in stage0.iterdir():
        if p.name not in ('kirari',plugin.name,'cpu-profile'):
            need(p.is_symlink(),'unexpected mutable asset');(assets/p.name).symlink_to(p.resolve(),target_is_directory=p.is_dir())
    runtime_env=dict(env);runtime_env['LD_LIBRARY_PATH']=str(assets/'lib')
    run(['ldd','-r',str(assets/plugin.name)],'ldd-module.log',runtime_env);run(['ldd','-r',str(assets/'kirari')],'ldd-reader.log',runtime_env)
    for name in ('ldd-module.log','ldd-reader.log'):
        log=(REPORT/name).read_text();need('not found' not in log and 'undefined symbol' not in log,'runtime linkage fail')
    abi_code='import ctypes,sys; p=ctypes.CDLL(sys.argv[1]);p.kirari_backend_abi.restype=ctypes.c_int;p.kirari_backend_layout.restype=ctypes.c_uint64;print(p.kirari_backend_abi(),format(p.kirari_backend_layout(),"016x"))'
    run([sys.executable,'-c',abi_code,str(assets/plugin.name)],'abi.log',runtime_env);need((REPORT/'abi.log').read_text().splitlines()[-1]=='66 b7be1118b57903de','ABI mismatch')
    info={'status':'compiled-cpu-only','gpu':False,'scope':'private4 TFix+wide image; new cold RIFE plans, no B2 motion yet',
          'parent_sha256':sha(stock),'parent_reader_sha256':sha(stage0/'kirari'),'module_sha256':sha(plugin),'reader_sha256':sha(assets/'kirari'),
          'module':str(assets/plugin.name),'reader':str(assets/'kirari'),'archive':str(archive),'archive_sha256':sha(archive),'archive_members':len(names),'replaced':sorted(repl),
          'unchanged_objects_byte_exact':True,'finish_existing_no_recompile':args.finish_existing,'private_rife_glue':shaders,'private_rife_glue_occurrences':embedded,'retained_parent_backend_catalog_occurrences':catalog,
          'private4_compute_archive_sha256':sha(compute),'abi':tr['abi'],'commands':commands,'link':link,'sources':{str(wd/k):sha(wd/k) for k in wr['sources']}|{str(tfix_src):sha(tfix_src)}}
    (REPORT/'build-receipt.json').write_text(json.dumps(info,indent=2)+'\n');print('PASS private combined CPU compile',info['module_sha256'])


if __name__=='__main__':main()
