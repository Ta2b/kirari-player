#!/usr/bin/env python3
"""CPU key and artifact inventory proof for local dual image/motion module; no GPU or profile clone."""
import json
from pathlib import Path
import subprocess
import tempfile

import grid_variant_build as g
import mixed_dual_engine as dual
import mixed_wide_stage_build as image_stage
import mixed_motion_b2_stage as motion_stage
import mixed_motion_b2_reader_prepare as reader
import mixed_wide_engine as wide_engine
import mixed_wide_cpu as wide
from mixed_reader_cache_audit import fnv

OUT=dual.REPORT/'key-audit-v1.json';BIN=dual.DEST/'dual-key-probe'


def keys(contract,motion=False):
    h,w=contract['height'],contract['width'];reduce=contract['reduce'];pieces=contract['pieces'];device='10de:2782:NVIDIA:620.70.06:9b118180';result=[]
    lift=json.loads((motion_stage.eng.MODEL_REC).read_text())
    for i,p in enumerate(pieces):
        shape=(1,3,h,w) if i==0 else (1,15 if i==1 else 28,h//reduce[i-1],w//reduce[i-1]);dims='['+','.join(map(str,shape))+']'
        model=Path(lift['run_name'] if motion and i==3 else p['run_name']).stem;digest=lift['run_sha256'] if motion and i==3 else p['run_sha256'];half='false' if i<3 or(motion and i==3) else 'true'
        result.append(model+'-'+fnv('|'.join((model,digest,dims,half,device,'12','10'))+'|strict')+'.ajpvk')
    return result


def main():
    assert not OUT.exists() and not BIN.exists();build=json.loads(dual.RESULT.read_text());assert g.sha(build['module']['file'])==build['module']['sha256']
    contracts=wide_engine.contracts();matrix={case:{'mode':'image','piece_keys':keys(c),'float_prefix_blocks':2} for case,c in contracts.items()};matrix['425-1080-motion']={'mode':'motion','piece_keys':keys(contracts['425-1080'],True),'float_prefix_blocks':3}
    im=matrix['425-1080']['piece_keys'];mo=matrix['425-1080-motion']['piece_keys'];assert len(im)==len(mo)==6 and [i for i in range(6) if im[i]!=mo[i]]==[3]
    image=json.loads((wide.REPORT/'gpu-425-1080-nia1080-v1.json').read_text());motion=json.loads((motion_stage.REPORT/'gpu-425-1080-nia1080-v1.json').read_text());assert image['status']==motion['status']=='completed'
    actual_image=image_stage.DEST/'425-1080/cache/vulkan';actual_motion=motion_stage.DEST/'425-1080/cache/vulkan';rows={}
    for i,(a,b) in enumerate(zip(im,mo,strict=True)):
        ha=image['cache_after'][a]['sha256'];hb=motion['cache_after'][b]['sha256'];assert g.sha(actual_image/a)==ha and g.sha(actual_motion/b)==hb and (ha==hb)==(i!=3)
        rows[str(i)]={'image_key':a,'image_sha256':ha,'motion_key':b,'motion_sha256':hb,'shared_exact':ha==hb}
    archive=dual.DEST/'compile/libkirari_vk_backend.a';assert g.sha(archive)==build['archive']['private_sha256'];overlay=dual.REPORT/'overlay/src'
    db=json.loads((g.BUILD/'compile_commands.json').read_text())
    with tempfile.TemporaryDirectory(prefix='dual-key-compile-',dir=dual.DEST) as temp:
        obj=Path(temp)/'key.o';command=reader.compile_obj(db,'src/gpu/vulkan/backend/onnx_info_main.cpp',g.HERE/'mixed_dual_key_probe.cpp',obj,('-I'+str(overlay),))
        # Exact stock link dependencies, private backend archive replaced; key parser itself has no GPU side effects.
        link=reader.link('kirari_onnx_info',{'src/gpu/vulkan/backend/CMakeFiles/kirari_onnx_info.dir/onnx_info_main.cpp.o':obj,'src/gpu/vulkan/backend/libkirari_vk_backend.a':archive},BIN)
    planned=dual.DEST/'future-cache/vulkan';assert not planned.exists();argv=[str(BIN),*[str(planned/n) for n in im],*[str(planned/n) for n in mo]]
    text=subprocess.check_output(argv,text=True,timeout=20).splitlines();assert text[-1]=='PASS mode and exact distinct B2 key; five shared paths; old namespaces refused'
    module=Path(build['module']['file']).read_bytes();assert all((dual.DEST/'compile'/(n+'.spv')).read_bytes() in module for n in build['shaders'])
    result={'scope':'CPU exact dual mode keys; image four shapes, motion only 4251080; shared five graph artifacts, separate B2 half/FP32, no cache clone and no Vulkan context created','gpu_accessed':False,'build_sha256':g.sha(dual.RESULT),'binary_sha256':g.sha(BIN),'source_sha256':g.sha(g.HERE/'mixed_dual_key_probe.cpp'),
            'matrix':matrix,'4251080_actual_cache_identity':rows,'composite_key_probe':text,'compile':command,'link':link,'argv':argv,'private_module_scratch_bytes':build['scratch_bytes'],'future_gpu_scope':'distinct switch test must still verify load rejects crossed B2 paths and actual image/motion outputs remain exact across generation/seek; parser alone is not a loader proof'}
    OUT.write_text(json.dumps(result,indent=2)+'\n');print('CPU dual key proof PASS, 5 shared, B2 distinct; no GPU')


if __name__=='__main__':main()
