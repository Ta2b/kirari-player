#!/usr/bin/env python3
"""CPU preflight for *distinct* 1080p and 4.22 Lite contracts, never launches GPU."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

import stage_oracle as s
import grid_variant_build as g

HERE=g.HERE;REPORT=HERE/'wide-private';DEST=Path('/dev/shm/kirari-rife-wide-cpu-v1');RECEIPT=REPORT/'prepare-v1.json'
RIFE=g.UP/'cert-exact-stage/stage/models/rife'
SOURCE=Path('/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv')
NIA=g.ROOT/'reports/nvidia-stack-upgrade-20261130/gmfss-split-product/midpoint-triplet18'
NIA_RECEIPT=REPORT/'nia1080-fixture-v1.json'
CASES={
    '425-1080':('rife_v4.25',1088,1920,(8,8,4,2,1),g.UP/'combined-11.5/profil/.cache/kirari/modeles','de0fb71ae50fe082','motion'),
    '422lite-1080':('rife_v4.22_lite',1088,1920,(8,4,2,1),g.ROOT/'build/chantier-nvidia/lot2-rife422-b2-abba-trt-20261129/profile-A/profil/.cache/kirari/modeles','8b30b93ef8ab0b3c','motion'),
    '422lite-360':('rife_v4.22_lite',384,640,(8,4,2,1),s.PARTS,'8b30b93ef8ab0b3c','image'),
}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def manifest(path):
    rows=[line.split() for line in path.read_text().splitlines()];assert rows[0]==['kirari-rife-fused','1']
    size=next(row[1:] for row in rows if row[0]=='size');reduce=next(row[1:] for row in rows if row[0]=='reduce')
    names=[row[1] for row in rows if row[0]=='piece'];sizes=list(map(int,next(row[1:] for row in rows if row[0]=='sizes')));digests=next(row[1:] for row in rows if row[0]=='digests')
    return tuple(map(int,size)),tuple(map(int,reduce)),list(zip(names,sizes,digests,strict=True))


def padded_inputs(a,b,h,w):
    assert a.shape==b.shape and a.shape[0]==3;ih,iw=a.shape[1:];top=((h-ih)//2)&~1;left=((w-iw)//2)&~1
    result=np.zeros((11,h,w),dtype='<f2');result[:3,top:top+ih,left:left+iw]=a;result[3:6,top:top+ih,left:left+iw]=b;result[6]=np.float16(.5)
    gx=np.float32(2)*np.arange(w,dtype=np.float32)/np.float32(w-1)-np.float32(1)
    gy=np.float32(2)*np.arange(h,dtype=np.float32)/np.float32(h-1)-np.float32(1)
    result[7]=gx;result[8]=gy[:,None];result[9]=np.float32(2)/np.float32(w-1);result[10]=np.float32(2)/np.float32(h-1)
    assert np.isfinite(result).all();return result


def prepare(resume=False,without_real=False):
    assert not RECEIPT.exists() and shutil.disk_usage('/dev/shm').free>1024*1024**2
    REPORT.mkdir(exist_ok=True);models=DEST/'models';fixtures=DEST/'fixtures'
    if resume:
        # Reuse the already materialized exact model files; the initial two decoded frames were held.
        assert DEST.is_dir() and models.is_dir() and fixtures.is_dir() and not list(fixtures.iterdir())
    else:
        assert not DEST.exists();DEST.mkdir();models.mkdir();fixtures.mkdir()
    rec={'scope':'three distinct fixed shape/model CPU contracts; existing exact source split, promoted prefix only, no GPU',
         'scratch':str(DEST),'contracts':{},'fixtures':{},'gpu_accessed':False}
    for key,(name,h,w,reductions,folder,prefix,mode) in CASES.items():
        stem=f'{name}-fusion3-{h}x{w}-{prefix}';source_manifest=folder/(stem+'-'+mode+'.rifefused')
        shape,plan,files=manifest(source_manifest);assert shape==(h,w) and plan==reductions and len(files)==1+len(plan)
        whole=RIFE/(name+'.onnx');digest=sha(whole);assert digest.startswith(prefix)
        contract={'model':name,'whole':{'file':str(whole),'sha256':digest},'height':h,'width':w,'reduce':list(plan),
                  'manifest_source':str(source_manifest),'manifest_sha256':sha(source_manifest),'pieces':[]}
        for i,(filename,size,digest) in enumerate(files):
            source=folder/filename;assert source.stat().st_size==size and sha(source)==digest
            copy=models/filename
            if not resume:shutil.copy2(source,copy)
            assert sha(copy)==digest
            original=onnx.load(copy);q='fp32' if i<3 else 'fp16';run=copy
            entry={'source_name':filename,'source_sha256':digest,'source_size':size,'precision':q}
            if i<3:
                lift=s.promote(original);outshape=(1,4,h,w) if i==0 else (1,52,h//plan[i-1]//2,w//plan[i-1]//2)
                s.shape_output(lift,outshape);onnx.checker.check_model(lift);n=0
                for a,b in zip(original.graph.initializer,lift.graph.initializer,strict=True):
                    x,y=numpy_helper.to_array(a),numpy_helper.to_array(b);assert a.name==b.name and np.array_equal(x.astype(y.dtype),y)
                    if a.data_type==onnx.TensorProto.FLOAT16:assert b.data_type==onnx.TensorProto.FLOAT;n+=x.size
                run=models/(copy.stem+'.fp32.onnx')
                if resume:assert sha(run)==hashlib.sha256(lift.SerializeToString()).hexdigest()
                else:onnx.save(lift,run)
                entry['exact_promoted_initializers']=n
            entry.update(run_name=run.name,run_sha256=sha(run));contract['pieces'].append(entry)
        rec['contracts'][key]=contract
    if without_real:
        assert resume
        rec['real1080_unprepared']={'source':str(SOURCE),'source_seconds':220,'first_two_held':True,
            'reason':'first two decoded frames identical; fixed 12-frame window had no adjacent RGB average delta in [0.0015,0.10); stopped without any model evaluation or third temporal selection'}
    else:
        # Fixed source window, first adjacent pair with measurable movement but not a large cut.
        raw=subprocess.check_output(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-hwaccel','none','-threads','2','-ss','220','-i',str(SOURCE),'-map','0:v:0','-frames:v','12','-vf','scale=1920:1080:flags=bicubic','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],timeout=30)
        frames=np.frombuffer(raw,np.uint8).reshape(12,1080,1920,3)
        distances=[float(np.abs(frames[i+1].astype(np.int16)-frames[i].astype(np.int16)).mean()/255.) for i in range(11)]
        if resume:assert distances[0]==0.,'première paire tenue non reproduite'
        at=next((i for i,delta in enumerate(distances) if .0015<=delta<.10),None);assert at is not None,'aucune paire mouvement distincte dans la fenêtre déclarée'
        a=frames[at:at+2].transpose(0,3,1,2).astype(np.float32)/np.float32(255)
        real=padded_inputs(a[0],a[1],1088,1920);assert np.count_nonzero(real[:3]!=real[3:6])>0
        runfile=fixtures/'real1080.f16';real.tofile(runfile);rec['fixtures']['real1080']={'file':str(runfile),'sha256':sha(runfile),'shape':[11,1088,1920],'source':str(SOURCE),'source_seconds':220,
            'selection_contract':'first adjacent pair in fixed 12-frame window with mean RGB delta [0.0015,0.1), no model output used',
            'window_deltas':distances,'chosen_frame_indices':[at,at+1],'first_two_held':distances[0]==0.,'crop':[4,1080,1920]};del real,a,raw,frames
    # Native sample grid of archived difficult stress: periodic tiling, not smoothing/resampling.
    old=Path('/tmp/kirari-vk-real-diagnosis/rife_v4.25-stress-public-input.f32');v=np.fromfile(old,'<f4').reshape(11,384,640)
    rgb=np.tile(v[:6],(1,3,3))[:,:1080,:1920];stress=padded_inputs(rgb[:3],rgb[3:6],1088,1920)
    runfile=fixtures/'stress1080.f16';stress.tofile(runfile);rec['fixtures']['stress1080']={'file':str(runfile),'sha256':sha(runfile),'shape':[11,1088,1920],
        'source':str(old),'source_sha256':sha(old),'construction':'tile RGB 3x3, crop to native 1080x1920; repeat hard edges; black centered top4/bottom4, recalculated v1 FP16 grid','crop':[4,1080,1920]};del stress,rgb,v
    for scene in ('stress','anime','calibration'):
        path=s.DUMPS/('rife_v4.22_lite-'+scene+('-public-input.f32' if scene=='stress' else '-input.f32'))
        data=np.fromfile(path,'<f4').reshape(11,384,640);assert np.array_equal(data,data.astype('<f2').astype('<f4'))
        file=fixtures/(scene+'360.f16');data.astype('<f2').tofile(file)
        rec['fixtures'][scene+'360']={'file':str(file),'sha256':sha(file),'shape':[11,384,640],'source':str(path),'source_sha256':sha(path),'crop':[0 if scene=='stress' else 12,384 if scene=='stress' else 360,640]}
    rec['scratch_bytes']=sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file());assert rec['scratch_bytes']<512*1024**2
    RECEIPT.write_text(json.dumps(rec,indent=2)+'\n');print('CPU preparation PASS',rec['scratch_bytes'],flush=True)


def session(model,threads=2):
    opt=ort.SessionOptions();opt.intra_op_num_threads=threads;opt.inter_op_num_threads=1;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False;opt.log_severity_level=3
    return ort.InferenceSession(model.SerializeToString(),opt,providers=['CPUExecutionProvider'])


def prepare_nia():
    assert RECEIPT.is_file() and not NIA_RECEIPT.exists()
    rec=json.loads((NIA/'inputs.json').read_text());assert rec['shape']==[1,3,1080,1920] and rec['dtype']=='<f2'
    assert [x['pts'] for x in rec['frames']]==[751,792,834]
    src=Path(rec['source']);assert src.is_file() and sha(src)==rec['source_sha256']
    frames=[]
    for row in rec['frames']:
        p=NIA/row['file'];assert p.stat().st_size==3*1080*1920*2 and sha(p)==row['sha256']
        frames.append(np.fromfile(p,'<f2').reshape(3,1080,1920))
    a,b,c=frames;assert np.count_nonzero(a!=c)>0
    padded=padded_inputs(a,c,1088,1920);assert np.array_equal(padded[:3,4:1084],a) and np.array_equal(padded[3:6,4:1084],c)
    dest=DEST/'fixtures/nia1080.f16';assert not dest.exists();padded.tofile(dest)
    result={'scope':'predeclared Nia triplet18 A,C→midpoint; B withheld for diagnostic only; CPU/no GPU',
            'file':str(dest),'sha256':sha(dest),'shape':[11,1088,1920],'crop':[4,1080,1920],
            'triplet_receipt_sha256':sha(NIA/'inputs.json'),'source':rec['source'],'source_sha256':rec['source_sha256'],
            'frame_pts':{x['file']:x['pts'] for x in rec['frames']},'frame_sha256':{x['file']:x['sha256'] for x in rec['frames']},
            'B_file':str(NIA/'B.f16'),'B_sha256':rec['frames'][1]['sha256'],'time':.5}
    NIA_RECEIPT.write_text(json.dumps(result,indent=2)+'\n');print('CPU Nia exact pair PASS',result['sha256'])


def oracle(case,fixture):
    receipt=json.loads(RECEIPT.read_text());c=receipt['contracts'][case];f=json.loads(NIA_RECEIPT.read_text()) if fixture=='nia1080' else receipt['fixtures'][fixture];h,w=c['height'],c['width'];assert f['shape']==[11,h,w]
    out=REPORT/f'oracle-{case}-{fixture}-v1.json';assert not out.exists()
    # Limit memory outside via process ulimit/timeout; never keep both whole and split sessions live.
    assert sha(f['file'])==f['sha256'] and sha(c['whole']['file'])==c['whole']['sha256']
    for p in c['pieces']:assert sha(DEST/'models'/p['source_name'])==p['source_sha256'] and sha(DEST/'models'/p['run_name'])==p['run_sha256']
    data=np.fromfile(f['file'],'<f2').astype(np.float32).reshape(11,h,w);assert np.isfinite(data).all()
    s.H,s.W=h,w;s.GY,s.GX=np.mgrid[:h,:w].astype(np.float32);r=tuple(c['reduce']);started=time.monotonic()
    whole=s.promote(onnx.load(c['whole']['file']));ws=session(whole);ref=s.run(ws,data[None])[0];del ws,whole;gc.collect()
    print(case,fixture,'whole complete',round(time.monotonic()-started,2),flush=True)
    past=[];e=None
    for j,p in enumerate(c['pieces']):
        model=s.promote(onnx.load(DEST/'models'/p['run_name']));shape=(1,4,h,w) if j==0 else (1,52,h//r[j-1]//2,w//r[j-1]//2);s.shape_output(model,shape);sess=session(model)
        if j==0:e=np.concatenate([s.run(sess,data[3*k:3*k+3][None])[0] for k in range(2)])
        else:
            k=j-1;q=s.rounder(k>=2);x=s.glue(data,e,past,r,k,q,data);y=q(s.run(sess,x[None])[0]);past.append(y)
        del sess,model;gc.collect()
        print(case,fixture,p['run_name'],'complete',round(time.monotonic()-started,2),flush=True)
    im,flow,mask=s.finish(data,x,past[-1],s.rounder(True),data);top,ch,cw=f['crop']
    metrics={'whole':s.metric(im,ref),'crop':s.metric(im[:,top:top+ch,:cw],ref[:,top:top+ch,:cw])}
    res={'scope':'only CPU split mixed precision proxy; new model/shape, same threshold; not GPU evidence','case':case,'fixture':fixture,
         'prepare_receipt_sha256':sha(RECEIPT),'metrics':metrics,'admitted_55db':all(m['finite'] and (m['rmse']==0 or (m['db_unit'] is not None and m['db_unit']>=55.)) for m in metrics.values()),
         'flow_range':[float(flow.min()),float(flow.max())],'mask_range':[float(mask.min()),float(mask.max())],'elapsed_cpu_seconds':time.monotonic()-started}
    if fixture=='nia1080':
        assert sha(f['B_file'])==f['B_sha256'];b=np.fromfile(f['B_file'],'<f2').astype(np.float32).reshape(3,1080,1920)
        res['nia_fixture_receipt_sha256']=sha(NIA_RECEIPT)
        res['diagnostic_vs_withheld_B']={'scope':'not a substitute for whole FP32 equivalence gate','mixed':s.metric(im[:,top:top+ch,:cw],b),'whole':s.metric(ref[:,top:top+ch,:cw],b)}
    out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print(json.dumps(res),flush=True);return 0 if res['admitted_55db'] else 3


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--prepare',action='store_true');m.add_argument('--prepare-nia',action='store_true');m.add_argument('--oracle',action='store_true')
    p.add_argument('--case',choices=CASES);p.add_argument('--fixture',choices=('stress1080','real1080','nia1080','stress360','anime360','calibration360'));p.add_argument('--resume-held-first-pair',action='store_true');p.add_argument('--no-real-after-held-window',action='store_true');a=p.parse_args()
    if a.prepare:prepare(a.resume_held_first_pair,a.no_real_after_held_window)
    elif a.prepare_nia:prepare_nia()
    else:assert a.case and a.fixture;sys.exit(oracle(a.case,a.fixture))
