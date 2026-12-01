#!/usr/bin/env python3
"""CPU-only relink of the opt-in mixed-prefix Vulkan module; stock reader and public ABI unchanged."""
import ctypes
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import tempfile

import grid_variant_build as g
from mixed_engine_sources import BACKEND, overlay


HERE=g.HERE
REPORT=HERE/'mixed-engine-private'
RESULT=REPORT/'build-v1.json'
DEST=Path('/dev/shm/kirari-rife-engine-private-v1')
MODULE_SCOPE='private module opt-in only, reader stock, fixed 384x640 RIFE4.25 bilinear image, no GPU'
MODULE_MARKER=b'RIFE_VK_MIXED_PRIVATE_V1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def regenerate(d,prior):
    # Same generator contract as mixed_build.py; refuse every SHA mismatch before relink.
    gl=d/'glsl';gl.mkdir();common=(g.GLSL/'rife_fused.glsl').read_text()
    common=g.replace(common,'float mix4(',g.FORMULA+'float mix4(')
    common=g.replace(common,'  return unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;',
                     '#ifdef MIXED_EARLY\n  return v;\n#else\n  return unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;\n#endif')
    (gl/'rife_fused.glsl').write_text(common)
    entry=(g.GLSL/'rife_fused_entry.comp').read_text()
    entry=g.replace(entry,'buffer Encode { KIRARI_TENSOR v[]; }','buffer Encode { float v[]; }')
    entry=g.replace(entry,'buffer X { KIRARI_TENSOR v[]; }','buffer X { float v[]; }')
    entry=g.replace(entry,'= KIRARI_TENSOR(v);','= v;')
    glue=(g.GLSL/'rife_fused_glue.comp').read_text()
    glue=g.replace(glue,'FusedTap tap = pixel_tap(px, py, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);',g.GLUE_CALL)
    glue=g.replace(glue,'buffer Encode { KIRARI_TENSOR v[]; }','buffer Encode { float v[]; }')
    for n in (0,1):glue=g.replace(glue,f'buffer Y{n} {{ KIRARI_TENSOR v[]; }}',f'buffer Y{n} {{ float v[]; }}')
    early=glue
    for n in (2,3):early=g.replace(early,f'buffer Y{n} {{ KIRARI_TENSOR v[]; }}',f'buffer Y{n} {{ float v[]; }}')
    early=g.replace(early,'buffer X { KIRARI_TENSOR v[]; }','buffer X { float v[]; }')
    early=g.replace(early,'= KIRARI_TENSOR(acc[c] * norm);','= acc[c] * norm;')
    finish=g.replace((g.GLSL/'rife_fused_finish.comp').read_text(),'FusedTap tap = pixel_tap(x, y, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);',g.GLUE_CALL)
    cast='''#version 450
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x=256) in;
layout(std430,binding=0) readonly buffer Input { float16_t v[]; } a;
layout(std430,binding=1) writeonly buffer Output { float v[]; } b;
layout(push_constant) uniform Push { uint n; } pc;
void main(){uint i=gl_GlobalInvocationID.x;if(i<pc.n)b.v[i]=float(a.v[i]);}
'''
    fi=gl/'finish-inc';fi.mkdir();(fi/'rife_fused.glsl').write_text(g.replace((g.GLSL/'rife_fused.glsl').read_text(),'float mix4(',g.FORMULA+'float mix4('))
    words=[];hashes={}
    for name,content in [('cast',cast),('entry',entry),('early',early),('late',glue),('finish',finish)]:
        folder=fi if name=='finish' else gl;source=folder/(name+'.comp');source.write_text(content);spv=d/(name+'.spv')
        cmd=['/usr/bin/glslc','--target-env=vulkan1.2','-Werror','-O','-I',str(folder),'-I',str(g.GLSL),'-I',str(g.BUILD/'src/kernels/glsl'),'-DKIRARI_TENSOR_F16']
        if name=='early':cmd+=['-DMIXED_EARLY']
        cmd+=['-o',str(spv),str(source)];subprocess.run(cmd,check=True);subprocess.run(['spirv-val','--target-env','vulkan1.2',str(spv)],check=True)
        assert sha(source)==prior['shaders'][name]['source_sha256'] and sha(spv)==prior['shaders'][name]['spirv_sha256'],name
        blob=spv.read_bytes();values=struct.unpack('<'+'I'*(len(blob)//4),blob)
        words.append('inline constexpr std::uint32_t '+name+'[]={'+','.join(hex(v)+'u' for v in values)+'};')
        hashes[name]=sha(spv)
    (d/'mixed_spirv.h').write_text('#pragma once\n#include <cstdint>\nnamespace mixed_spirv {\n'+'\n'.join(words)+'\n}\n')
    return hashes


def abi(p):
    lib=ctypes.CDLL(str(p));lib.kirari_backend_abi.restype=ctypes.c_int;lib.kirari_backend_layout.restype=ctypes.c_uint64
    symbols=subprocess.check_output(['nm','-D','--defined-only',str(p)],text=True).splitlines()
    return {'abi':lib.kirari_backend_abi(),'layout':lib.kirari_backend_layout(),'defined_exports':sorted(row.split()[-1] for row in symbols)}


def main():
    assert not DEST.exists() and not RESULT.exists() and not (REPORT/'overlay').exists()
    assert shutil.disk_usage('/dev/shm').free>512*1024**2
    prior=json.loads((HERE/'mixed-build-v1.json').read_text())
    for scene in ('stress','anime','calibration'):assert json.loads((HERE/f'mixed-{scene}-v1.json').read_text())['status']=='completed'
    REPORT.mkdir(exist_ok=True);DEST.mkdir();private=REPORT/'overlay';private.mkdir();src=overlay(private/'src')
    d=DEST/'compile';d.mkdir();logs=REPORT/'logs';logs.mkdir(exist_ok=True)
    rec={'scope':MODULE_SCOPE,'commands':{},'sources':{},'objects':{},'gpu_accessed':False}
    rec['shaders']=regenerate(d,prior)
    db=json.loads((g.BUILD/'compile_commands.json').read_text())
    consumers=[];current=''
    deps=subprocess.check_output(['ninja','-C',str(g.BUILD),'-t','deps'],text=True)
    for line in deps.splitlines():
        if line and not line[0].isspace():current=line.split(': #deps',1)[0].rstrip(':')
        if current.startswith('src/gpu/vulkan/backend/') and line.strip().endswith('/gpu/vulkan/backend/rife_fused_engine.h'):
            consumers.append(Path(current).name)
    assert sorted(consumers)==['rife_fused_engine.cpp.o','vulkan_backend.cpp.o','vulkan_rife_fused.cpp.o'],consumers
    rec['private_header_consumers']=consumers
    for name in ('rife_fused_engine.h','rife_fused_engine.cpp','vulkan_backend.cpp','vulkan_rife_fused.cpp','entry.cpp'):
        rel=BACKEND/name;base=g.BASE/'src'/rel;stock=g.UP/'src/src'/rel;assert sha(stock)==sha(base),name
        rec['sources'][name]={'base_sha256':sha(base),'overlay_sha256':sha(src/name)}
    assert sha(g.BASE/'src/gpu/backend.h')==sha(g.UP/'src/src/gpu/backend.h')
    rec['public_backend_header_sha256']=sha(g.BASE/'src/gpu/backend.h')
    for name in ('rife_fused_engine.cpp','vulkan_backend.cpp','vulkan_rife_fused.cpp','entry.cpp'):
        spec=next(e for e in db if e['file'].endswith('/'+str(BACKEND/name)));obj=d/(name+'.o')
        raw=shlex.split(spec['command']);args=[raw[0],'-I'+str(private/'src'),'-I'+str(d)];i=1
        while i<len(raw):
            a=raw[i];i+=1
            if a=='-o':i+=1;continue
            if a=='-c' or a==spec['file']:continue
            args.append(a.replace(str(g.UP/'src/src'),str(g.BASE/'src')))
        args+=['-Werror','-c',str(src/name),'-o',str(obj)]
        with (logs/(name+'.log')).open('w') as log:
            log.write(shlex.join(args)+'\n');log.flush();subprocess.run(args,check=True,cwd=spec['directory'],stdout=log,stderr=subprocess.STDOUT,timeout=180)
        rec['objects'][name]={'sha256':sha(obj),'bytes':obj.stat().st_size};rec['commands'][name]=args
    stock_archive=g.BUILD/'src/gpu/vulkan/backend/libkirari_vk_backend.a';archive=d/'libkirari_vk_backend.a';shutil.copy2(stock_archive,archive)
    replacement=[d/(n+'.o') for n in ('rife_fused_engine.cpp','vulkan_backend.cpp','vulkan_rife_fused.cpp')]
    stock_members=subprocess.check_output(['ar','t',str(stock_archive)],text=True).splitlines();assert len(stock_members)==len(set(stock_members)) and all(o.name in stock_members for o in replacement)
    subprocess.run(['ar','rcs',str(archive),*map(str,replacement)],check=True);assert subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()==stock_members
    rec['archive']={'stock_sha256':sha(stock_archive),'private_sha256':sha(archive),'replaced_members':[o.name for o in replacement]}
    line=subprocess.check_output(['ninja','-C',str(g.BUILD),'-t','commands','kirari_backend_vulkan'],text=True).splitlines()[-1]
    args=shlex.split(line);assert args[:2]==[':','&&'] and args[-2:]==['&&',':'];args=args[2:-2]
    module=DEST/'kirari_backend_vulkan.so';old='src/gpu/vulkan/backend/CMakeFiles/kirari_backend_vulkan.dir/entry.cpp.o'
    assert args.count(old)==1 and args.count('src/gpu/vulkan/backend/libkirari_vk_backend.a')==1
    args=[str(d/'entry.cpp.o') if x==old else str(archive) if x=='src/gpu/vulkan/backend/libkirari_vk_backend.a' else x for x in args if not x.startswith('-Wl,--dependency-file=')]
    args[args.index('-o')+1]=str(module);subprocess.run(args,check=True,cwd=g.BUILD,timeout=120);rec['commands']['link']=args
    finalize(rec)


def finalize(rec):
    module=DEST/'kirari_backend_vulkan.so'
    stock_module=g.BUILD/'src/gpu/vulkan/backend/kirari_backend_vulkan.so';a,b=abi(stock_module),abi(module)
    # libstdc++ inline/weak exports are present in both modules. Require the entire set unchanged,
    # not an artificial total of four symbols; four are the public Kirari entry points.
    public={'kirari_backend_abi','kirari_backend_layout','kirari_backend_create','kirari_backend_destroy'}
    assert a==b and a['abi']==66 and {n for n in a['defined_exports'] if n.startswith('kirari_')}==public,(a,b)
    rec['abi']={'stock':a,'private':b}
    app_source=g.BUILD/'src/app/kirari';app=DEST/'kirari';shutil.copy2(app_source,app);assert sha(app)==sha(app_source)
    stage=g.UP/'cert-exact-stage/stage'
    for n in ('models','luts'):(DEST/n).symlink_to(stage/n,target_is_directory=True)
    version=subprocess.check_output([str(app),'--version'],text=True,timeout=15);assert 'kirari' in version.lower()
    rec['reader']={'file':str(app),'stock_sha256':sha(app_source),'private_sha256':sha(app),'version':version.strip()}
    rec['module']={'file':str(module),'sha256':sha(module),'stock_sha256':sha(stock_module)}
    assert MODULE_MARKER in module.read_bytes() and MODULE_MARKER not in stock_module.read_bytes()
    rec['scratch_bytes']=sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file() and not p.is_symlink());assert rec['scratch_bytes']<128*1024**2
    RESULT.write_text(json.dumps(rec,indent=2)+'\n');print('CPU private mixed module PASS',rec['module']['sha256'])


def finalize_existing():
    """Mechanical receipt only after the historical len(exports)==4 assertion; never relinks."""
    assert DEST.is_dir() and not RESULT.exists() and not (DEST/'kirari').exists()
    d=DEST/'compile';src=REPORT/'overlay/src'/BACKEND;prior=json.loads((HERE/'mixed-build-v1.json').read_text())
    with tempfile.TemporaryDirectory(prefix='mixed-engine-source-audit-') as tmp:
        copy=overlay(Path(tmp));assert all((src/p.name).read_bytes()==p.read_bytes() for p in copy.iterdir())
    rec={'scope':'private module opt-in only, reader stock, fixed 384x640 RIFE4.25 image; no GPU',
         'gpu_accessed':False,'mechanical_finalization_no_relink':True,
         'initial_validator_failure':'incorrect assumption of four total dynamic exports, stock and private in fact identical (49)',
         'commands':{},'sources':{},'objects':{},'private_header_consumers':['rife_fused_engine.cpp.o','vulkan_rife_fused.cpp.o','vulkan_backend.cpp.o']}
    rec['shaders']={name:sha(d/(name+'.spv')) for name in prior['shaders']}
    assert rec['shaders']=={n:v['spirv_sha256'] for n,v in prior['shaders'].items()}
    for name in ('rife_fused_engine.h','rife_fused_engine.cpp','vulkan_backend.cpp','vulkan_rife_fused.cpp','entry.cpp'):
        rel=BACKEND/name;base=g.BASE/'src'/rel;stock=g.UP/'src/src'/rel;assert sha(stock)==sha(base),name
        rec['sources'][name]={'base_sha256':sha(base),'overlay_sha256':sha(src/name)}
        if name.endswith('.cpp'):
            obj=d/(name+'.o');log=REPORT/'logs'/(name+'.log');args=shlex.split(log.read_text().splitlines()[0]);assert '-Werror' in args and str(src/name) in args and args[-2:]==['-o',str(obj)]
            rec['objects'][name]={'sha256':sha(obj),'bytes':obj.stat().st_size};rec['commands'][name]=args
    assert sha(g.BASE/'src/gpu/backend.h')==sha(g.UP/'src/src/gpu/backend.h')
    rec['public_backend_header_sha256']=sha(g.BASE/'src/gpu/backend.h')
    stock=g.BUILD/'src/gpu/vulkan/backend/libkirari_vk_backend.a';archive=d/'libkirari_vk_backend.a'
    original=subprocess.check_output(['ar','t',str(stock)],text=True).splitlines()
    assert subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()==original
    changed={'rife_fused_engine.cpp.o','vulkan_backend.cpp.o','vulkan_rife_fused.cpp.o'}
    for name in original:
        actual=subprocess.check_output(['ar','p',str(archive),name]);expected=(d/name).read_bytes() if name in changed else subprocess.check_output(['ar','p',str(stock),name]);assert actual==expected,name
    rec['archive']={'stock_sha256':sha(stock),'private_sha256':sha(archive),'replaced_members':sorted(changed),'all_other_members_byte_identical':True}
    line=subprocess.check_output(['ninja','-C',str(g.BUILD),'-t','commands','kirari_backend_vulkan'],text=True).splitlines()[-1]
    args=shlex.split(line)[2:-2];old='src/gpu/vulkan/backend/CMakeFiles/kirari_backend_vulkan.dir/entry.cpp.o'
    args=[str(d/'entry.cpp.o') if x==old else str(archive) if x=='src/gpu/vulkan/backend/libkirari_vk_backend.a' else x for x in args if not x.startswith('-Wl,--dependency-file=')]
    args[args.index('-o')+1]=str(DEST/'kirari_backend_vulkan.so');rec['commands']['link']=args
    finalize(rec)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--finalize-existing',action='store_true');a=p.parse_args()
    if a.finalize_existing:finalize_existing()
    else:main()
