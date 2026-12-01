#!/usr/bin/env python3
"""Independent CPU validation of actual strict flow/mask + stock warp 1x/2x. No GPU replay."""
import argparse
import gc
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np

import mixed_motion_cpu as cpu
import mixed_motion_stage_build as b
import mixed_wide_stage_build as image_stage
import mixed_wide_cpu as wide
import stage_oracle as s
from grid_compare import require,sha


def inventory(cache):return {p.name:{'sha256':sha(p),'bytes':p.stat().st_size,'inode':p.stat().st_ino,'mtime_ns':p.stat().st_mtime_ns}
                             for p in sorted([*cache.glob('*.ajpvk'),cache/'autotune.tsv'])}


def peak55(m):return m['finite'] and (m['rmse']==0 or (m['db_peak'] is not None and m['db_peak']>=55.))


def main():
    global b
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--before',action='store_true');mode.add_argument('--after',action='store_true')
    p.add_argument('--case',choices=('425-1080','422lite-1080'),required=True);p.add_argument('--fixture',choices=('stress1080','nia1080'),required=True);p.add_argument('--capture-log',type=Path);p.add_argument('--check-only',action='store_true');p.add_argument('--mechanical-v2',action='store_true');p.add_argument('--b2-fp32',action='store_true');a=p.parse_args()
    if a.b2_fp32:
        require(a.case=='425-1080' and not a.mechanical_v2,'unique candidate B2 FP32, 4.25 1080 motion seulement')
        import mixed_motion_b2_stage as b
    require(not a.check_only or a.before,'check-only avant capture seulement')
    build=json.loads(b.RESULT.read_text());report=b.REPORT;dest=b.DEST/a.case/a.fixture;cache=b.DEST/a.case/'cache/vulkan'
    require(not a.mechanical_v2 or (a.case=='425-1080' and a.fixture=='stress1080'),'reprise seulement sur le défaut d’écriture pré-enqueue connu')
    version=2 if a.mechanical_v2 else 1
    pre=report/f'gpu-{a.case}-{a.fixture}-pre-v{version}.json';out=report/f'gpu-{a.case}-{a.fixture}-v{version}.json';require(not out.exists(),'reçu existant, pas de reroll')
    try:
        c,f=cpu.contract(a.case,a.fixture);h,w=c['height'],c['width'];top,ch,cw=f['crop'];require((h,w,ch,cw,top)==(1088,1920,1080,1920,4),'forme motion hors contrat')
        require(sha(build['binary'])==build['binary_sha256'],'binaire différent')
        require(all(sha(b.DEST/'models'/n)==d for n,d in build['models_sha256'].items()),'manifest/piece motion modifiée')
        current=inventory(cache)
        if a.b2_fp32:
            initial=build['cache_initial'];new=build['new_strict_b2_key'];expected=set(initial)|{new}
            require(all(current.get(n)==v for n,v in initial.items() if n!='autotune.tsv'),'une des cinq pièces strictes réutilisées a changé')
            if a.before and a.fixture=='stress1080':require(current==initial,'B2 froid préexistant/cache initial différent')
            else:require(set(current)==expected,'ensemble final exact des six clés strictes différent')
            if a.fixture=='nia1080':
                previous=json.loads((report/'gpu-425-1080-stress1080-v1.json').read_text());require(previous['status']=='completed' and current==previous['cache_after'],'B2 stress rouge ou cache warm différent')
            used=sum(p.stat().st_size for p in b.DEST.rglob('*') if p.is_file());require(used+(build['capture_bytes_per_case'] if a.before else 0)+32*1024**2<=build['cap_bytes'],'cap scratch B2')
        else:
            expected=build['contracts'][a.case]['cache_sha256'];require({n:v['sha256'] for n,v in current.items()}==expected,'artefacts stricts image différents')
        recovery=report/'capture-recovery-v2.json'
        if recovery.exists():
            rec=json.loads(recovery.read_text());link=rec['links'][a.case+'/'+a.fixture];workspace=Path(rec['workspace'])
            require(dest.is_symlink() and dest.resolve()==Path(link['workspace_destination']).resolve() and rec['binary_sha256']==build['binary_sha256'],'destination mécanique différente')
            total=sum(p.stat().st_size for p in workspace.rglob('*') if p.is_file())
            require(total+(rec['bytes_per_capture'] if a.before else 0)<=rec['workspace_cap_bytes'],'cap captures workspace')
            if a.before:require(shutil.disk_usage(workspace).free>rec['bytes_per_capture']+64*1024**2,'espace workspace insuffisant')
            if a.mechanical_v2:
                old=report/'gpu-425-1080-stress1080-v1.json';failure=json.loads(old.read_text())
                require(sha(old)==rec['original_failure_sha256'] and failure['status']=='stopped-preenqueue-write-failure' and failure['admitted_55db'] is None
                        and sha(failure['preserved_partial_file'])==failure['partial_input_sha256'] and current==rec['cache_before'],'preuve du défaut mécanique ou cache initial différente')
        else:require(not a.mechanical_v2,'reçu récupération mécanique absent')
        require(sha(f['file'])==build['fixture_sha256'][a.fixture],'fixture changée')
        if a.b2_fp32:
            proxy=wide.REPORT/'motion-private/cpu-425-1080-stress1080-b2-fp32-v1.json';require(sha(proxy)==build['cpu_proxy_sha256'],'proxy ablation CPU changé')
        else:
            proxy=report/f'cpu-{a.case}-{a.fixture}-v1.json';require(sha(proxy)==build['cpu_proxies'][a.case+'/'+a.fixture]['sha256'],'proxy CPU changé')
        if not a.check_only and a.fixture=='nia1080':
            previous=report/f'gpu-{a.case}-stress1080-v2.json'
            if not previous.exists():previous=report/f'gpu-{a.case}-stress1080-v1.json'
            require(json.loads(previous.read_text())['status']=='completed','stress motion non qualifié')
        if a.before:
            require(not pre.exists() and not list(dest.iterdir()),'prévol/capture existe déjà')
            if not a.check_only:pre.write_text(json.dumps({'case':a.case,'fixture':a.fixture,'cache_before':current,'build_sha256':sha(b.RESULT),'gpu_accessed':False},indent=2)+'\n')
            print(json.dumps({'preflight':'PASS','case':a.case,'fixture':a.fixture,'strict_cache_artifacts':len(current)-1,'gpu':False,'timeout_s':300 if a.b2_fp32 and a.fixture=='stress1080' else 90,'binary_sha256':build['binary_sha256'],'receipt_written':not a.check_only}));return 0
        require(pre.is_file() and a.capture_log and a.capture_log.is_file(),'prévol/journal absent')
        result={'scope':'actual motion private strict, same image strict cache, half fields and real Vulkan warp consumers 1×/2×; CPU analysis only',
                'case':a.case,'fixture':a.fixture,'build_sha256':sha(b.RESULT),'preflight_sha256':sha(pre),'capture_log_sha256':sha(a.capture_log),'cpu_only':True}
        if a.b2_fp32:result['scope']='actual strict motion B2 FP32, five unchanged image cache pieces + one new strict B2, unchanged physical and normalized RGB gates; CPU analysis only'
        if recovery.exists():result['workspace_recovery_sha256']=sha(recovery);result['mechanical_v2']=a.mechanical_v2
        before=json.loads(pre.read_text())['cache_before']
        if a.b2_fp32 and a.fixture=='stress1080':
            require(before==build['cache_initial'] and set(current)==set(before)|{build['new_strict_b2_key']},'B2 unique nouvel artefact non attesté')
            result.update(cache_before=before,cache_after=current,unchanged_five_image_artifacts=True,new_strict_b2_key=build['new_strict_b2_key'],cache_sha_inode_mtime_unchanged=False)
        else:
            require(before==current,'warm a réécrit un artefact ou autotune');result.update(cache_sha_inode_mtime_unchanged=True,cache_after=current)
        log=a.capture_log.read_text(errors='strict');m=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',log)
        require(m and '734b8f770247bd1e82eb5a94bb031e31' in log and 'NVIDIA 620.70.06' in log and ((a.b2_fp32 and a.fixture=='stress1080') or 'construit en ' not in log),'journal GPU invalide ou builder warm')
        result['assertions']=int(m[1]);shapes={'input':(11,h,w),'flow':(4,h,w),'mask':(1,h,w),'tail-x':(4,h,w),'tail-y':(20,h//2,w//2),'warp1':(3,ch,w),'warp2':(3,ch*2,w*2)}
        sizes={n+'.f16':int(np.prod(shape))*2 for n,shape in shapes.items()}|{'ring1.rgba16':ch*w*8}
        require({p.name:p.stat().st_size for p in dest.iterdir()}==sizes,'8 tailles de dumps non conformes')
        result['raw_sha256']={p.name:sha(p) for p in dest.iterdir()};require(result['raw_sha256']['input.f16']==f['sha256'],'entrée GPU non exacte')
        read=lambda n:np.fromfile(dest/(n+'.f16'),'<f2').astype(np.float32).reshape(shapes[n])
        data=read('input');flow=read('flow');mask=read('mask');tx=read('tail-x');ty=read('tail-y');image1=read('warp1');image2=read('warp2')
        require(all(np.isfinite(v).all() for v in (data,flow,mask,tx,ty,image1,image2)) and mask.min()>=0 and mask.max()<=1,'champ/sortie non finie ou masque hors [0,1]')
        s.H,s.W=h,w;s.GY,s.GX=np.mgrid[:h,:w].astype(np.float32)
        # Teacher: actual F16 tail views, no CNN or guess. Match peak-PSNR convention of stock unit test.
        z=ty.reshape(5,2,2,h//2,w//2).transpose(0,3,1,4,2).reshape(5,h,w);q=s.rounder(True)
        fteacher=q(tx+z[:4]);mteacher=q(1/(1+np.exp(-z[4:5])))
        teacher={'flow':s.metric(flow,fteacher),'mask':s.metric(mask,mteacher)};result['finish_teacher']=teacher
        result['finish_teacher_gate55']=all(peak55(m) for m in teacher.values())
        del z,tx,ty,fteacher,mteacher;gc.collect()
        ring=np.full((ch,w,4),65535,dtype='<u2');ring[:,:,:3]=(np.clip(image1,0.,1.).transpose(1,2,0)*np.float32(65535)+np.float32(.5)).astype('<u2')
        require(np.array_equal(ring,np.fromfile(dest/'ring1.rgba16','<u2').reshape(ch,w,4)),'RGBA16 ring1 non exact');result['ring1_exact']=True;del ring
        ref,ref_flow,ref_mask,names=cpu.whole_outputs(c,data);result['whole_tensors']=names
        result['fields_vs_independent_whole']=cpu.field_metrics(flow,mask,ref_flow,ref_mask)
        norm=cpu.normalized_image(data,flow,mask)
        result['normalized_rgb_vs_whole']={'whole':s.metric(norm,ref),'crop':s.metric(norm[:,top:top+ch],ref[:,top:top+ch])}
        old=wide.REPORT/f'gpu-{a.case}-{a.fixture}-v1.json';image_rec=json.loads(old.read_text());image_path=image_stage.DEST/a.case/a.fixture/'output.f16'
        require(image_rec['status']=='completed' and sha(image_path)==image_rec['raw_sha256']['output.f16'],'image-only capture changée')
        actual_image=np.fromfile(image_path,'<f2').astype(np.float32).reshape(3,h,w)
        result['normalized_rgb_vs_actual_image_route']=s.metric(norm,actual_image);del norm,actual_image;gc.collect()
        consumers={}
        for scale,im in ((1,image1),(2,image2)):
            teacher_rgb=cpu.physical_warp(data,flow,mask,top,ch,cw,scale,True)
            whole_rgb=cpu.physical_warp(data,ref_flow,ref_mask,top,ch,cw,scale,False)
            consumers[str(scale)]={'teacher_same_actual_fields':s.metric(im,teacher_rgb),'vs_independent_whole_fields':s.metric(im,whole_rgb)}
            if scale==1:
                consumers['1']['diagnostic_vs_normalized_onnx_whole']=s.metric(im,ref[:,top:top+ch])
                if a.fixture=='nia1080':
                    require(sha(f['B_file'])==f['B_sha256'],'B changé');real=np.fromfile(f['B_file'],'<f2').astype(np.float32).reshape(3,ch,w)
                    consumers['1']['diagnostic_vs_B']={'gpu':s.metric(im,real),'whole_fields':s.metric(whole_rgb,real)};del real
            del teacher_rgb,whole_rgb;gc.collect()
        result['physical_consumers']=consumers
        result['admitted_55db']=result['finish_teacher_gate55'] and result['fields_vs_independent_whole']['finite_and_mask_in_unit'] and all(cpu.psnr55(m) for m in result['normalized_rgb_vs_whole'].values()) and cpu.psnr55(result['normalized_rgb_vs_actual_image_route']) and all(cpu.psnr55(row['teacher_same_actual_fields']) and cpu.psnr55(row['vs_independent_whole_fields']) for row in consumers.values())
        result['status']='completed' if result['admitted_55db'] else 'red-unchanged-gate'
    except Exception as err:
        if a.before:raise
        if 'result' not in locals():result={'case':a.case,'fixture':a.fixture,'cpu_only':True,'build_sha256':sha(b.RESULT)}
        result.update(status='stopped',reason=str(err))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result.get(k) for k in ('case','fixture','status','reason','admitted_55db','finish_teacher','normalized_rgb_vs_whole','physical_consumers')}));return 0 if result['status']=='completed' else 3


if __name__=='__main__':sys.exit(main())
