#!/usr/bin/env python3
"""One fixed moving Nia Liston triplet; reuse the exact historical midpoint harness without changing it."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import run_midpoint as h

HERE=Path(__file__).resolve().parent
SOURCE=Path('/home/ta2b/Downloads/Nia.Liston.The.Merciless.Maiden.S01E07.1080p.AMZN.WEB-DL.JPN.AAC2.0.H.264.MSubs-ToonsHub.mkv')
SOURCE_SHA='d55286ac6edd54be0ca008401a9ad5801da6f32c941da4f481c4efbd4e0ba338'
SCRATCH=Path('/dev/shm/kirari-gmfss-midpoint-nia-input-v1')
RECEIPT=HERE/'midpoint-nia-input-v1.json'
PREFLIGHT=HERE/'midpoint-nia-preflight-v1.json'
MOTION=HERE.parents[1]/'nvof-decor-20261128/lateral/motion.tsv'
CASE='real37'
FIRST=37  # index du dump luma 145 images, pas index dans l'épisode
PTS=[1266557,1266599,1266640]
FUSION_PLAN_SHA='03ef8385e64178f1129a19a2591089306fc8d539cde055f18c40d1e8fbf6804d'
cpu=h.cpu
sha=cpu.sha


def prepare():
    assert not SCRATCH.exists() and not RECEIPT.exists() and sha(SOURCE)==SOURCE_SHA
    # Première triplette après l'ancre historique 1266.557 s, retenue avant toute lecture RGB du banc.
    with MOTION.open() as f: rows={int(r['pair']):r for r in csv.DictReader(f,delimiter='\t')}
    motion=[rows[i] for i in (FIRST,FIRST+1)]
    for row in motion:
        assert 2.8<float(row['fence_dx'])<3.2 and 1.5<float(row['score_dx'])<1.95
        assert float(row['fence_dx'])-float(row['score_dx'])>0.9 and abs(float(row['fence_dy']))<0.05
    probe=['ffprobe','-v','error','-select_streams','v:0','-read_intervals','1266%1270','-show_frames','-show_streams',
           '-show_entries','frame=pts,best_effort_timestamp:stream=width,height,time_base,color_space,color_range,color_transfer,color_primaries','-of','json',str(SOURCE)]
    info=json.loads(subprocess.check_output(probe,timeout=30));stream,=info['streams']
    assert (stream['width'],stream['height'],stream['time_base'],stream['color_space'],stream['color_range'])==(1920,1080,'1/1000','bt709','tv')
    found=[r for r in info['frames'] if PTS[0]<=int(r['pts'])<=PTS[-1]]
    assert [int(r['pts']) for r in found]==PTS and [int(r['best_effort_timestamp']) for r in found]==PTS
    # FFmpeg CPU : même conversion RGB planaire float que gmfss_same_route_inputs.py, mais sélection PTS après seek borné.
    ffmpeg=['ffmpeg','-hide_banner','-v','info','-nostdin','-threads','1','-filter_threads','1','-ss','1266','-copyts','-i',str(SOURCE),
            '-map','0:v:0','-an','-sn','-dn','-vf',f'select=between(pts\\,{PTS[0]}\\,{PTS[-1]}),showinfo','-fps_mode','passthrough',
            '-frames:v','3','-pix_fmt','gbrpf32le','-f','rawvideo','pipe:1']
    p=subprocess.run(ffmpeg,capture_output=True,timeout=45,check=True)
    log=p.stderr.decode(errors='replace')
    decoded_pts=[int(x) for x in re.findall(r'\bn:\s*\d+\s+pts:\s*(\d+)',log)]
    assert decoded_pts==PTS,decoded_pts
    raw=np.frombuffer(p.stdout,dtype='<f4');assert raw.size==3*3*1080*1920 and np.isfinite(raw).all()
    images=np.ascontiguousarray(raw.reshape(3,3,1080,1920)[:,[2,0,1]],dtype='<f2')
    assert np.isfinite(images).all() and images.min()>=0 and images.max()<=1
    SCRATCH.mkdir(mode=0o700);frames=[]
    for name,value,pts in zip('ABC',images,PTS,strict=True):
        path=SCRATCH/f'{name}.f16';value.tofile(path)
        frames.append({'file':path.name,'sha256':sha(path),'pts':pts,'min':float(value.min()),'max':float(value.max())})
    assert len({x['sha256'] for x in frames})==3
    # Le critère du mouvement vient du reçu luma antérieur ; B n'est jamais une entrée de génération.
    actual=images.astype(np.float32)
    changes=[float((np.max(np.abs(actual[i]-actual[j]),axis=0)>=.05).mean()) for i,j in ((0,1),(1,2),(0,2))]
    assert min(changes)>0.01,changes
    receipt={'scope':'CPU decode only; raw source RGB, no resize/grade/overlay/model; B withheld',
             'source':str(SOURCE),'source_sha256':SOURCE_SHA,'first':FIRST,'index_reference':'historic dump f000 at 1265.014s',
             'stream':stream,'shape':list(cpu.SRC),'dtype':'<f2','frames':frames,'probe':probe,'decode':ffmpeg,
             'decoded_pts':decoded_pts,'adjacent_motion_fraction_ge_005':dict(zip(('A-B','B-C','A-C'),changes)),
             'selection':{'anchor_pts':PTS[0],'rule':'first consecutive triple at historical anchor in continuous f13-f120, coherent adjacent resolved horizontal shifts',
                         'motion_sha256':sha(MOTION),'motion_rows':motion,'t_exact':'42/83','not_a_new_cut_search':True},
             'ffmpeg':subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0]}
    cpu.save(SCRATCH/'inputs.json',receipt);cpu.save(RECEIPT,receipt)


def triplet(directory,expected_first=None):
    directory=Path(directory)
    assert directory==SCRATCH and sha(directory/'inputs.json')==sha(RECEIPT)
    meta=json.loads(RECEIPT.read_text());frames=meta['frames']
    assert meta['source_sha256']==SOURCE_SHA and meta['first']==FIRST and expected_first in (None,FIRST)
    assert tuple(meta['shape'])==cpu.SRC and meta['dtype']=='<f2' and meta['stream']['time_base']=='1/1000'
    assert [x['pts'] for x in frames]==PTS and [x['file'] for x in frames]==[f'{c}.f16' for c in 'ABC']
    assert len({x['sha256'] for x in frames})==3
    for row in frames:
        f=directory/row['file'];assert sha(f)==row['sha256']
        a=cpu.load(f,cpu.SRC,'<f2');assert 0<=float(a.min())<float(a.max())<=1
    return {'source':meta['source'],'source_sha256':SOURCE_SHA,'first':FIRST,'pts':PTS,'time_base':'1/1000',
            't':42/83,'frames':frames,'sha256':sha(RECEIPT)}


def configure():
    # Only fixture identity and subprocess CPU entry switch; every existing capture, oracle and metric is unchanged.
    cpu.triplet=triplet
    h.IMAGES={CASE:SCRATCH};h.PTS={CASE:PTS}
    h.FRAMES={CASE:[r['sha256'] for r in json.loads(RECEIPT.read_text())['frames']]}
    original=h.invoke
    def invoke(out,label,cmd,**kw):
        if len(cmd)>=2 and Path(cmd[1])==HERE/'midpoint_cpu.py':
            cmd=[cmd[0],Path(__file__).resolve(),'cpu-helper',*cmd[2:]]
        return original(out,label,cmd,**kw)
    h.invoke=invoke


def preflight():
    assert not PREFLIGHT.exists() and sha(SOURCE)==SOURCE_SHA
    meta=h.fixtures();h.split.attest(h.PROBE,h.PROBE_SHA);h.split.attest(h.SPLAT,h.SPLAT_SHA)
    h.split.attest(h.MODULE115,h.base.MODULE_SHA);h.split.attest(h.prior.MODULE,h.prior.FIXED[h.prior.MODULE])
    h.split.attest(h.prior.PAIR,h.prior.FIXED[h.prior.PAIR]);runtime=h.split.runtime_identity()
    legacy=json.loads((h.prior.LEGACY/'stage-proof.json').read_text());h.split.attest(h.prior.CAPTURE_RPATH,legacy['vendor']['libnvinfer.so.11']['sha256'])
    current=Path((h.reviewed.PRIOR/'ram-profile.txt').read_text().strip())/'profil/.cache/kirari'
    expected=json.loads((h.reviewed.PRIOR/'warm.result.json').read_text())['cache_after']
    identity=json.loads(json.dumps(h.base.cache_identity(current/'engines')));assert identity==expected
    assert any(row[1]==FUSION_PLAN_SHA for row in expected.values()),expected
    old_plans=h.prior.read_shas(h.split.CAMPAIGN/'gmfss-reuse-abba-20261129/plans.sha256')
    for p,digest in old_plans.items():
        if p!=h.prior.REFERENCE:h.split.attest(p,digest)
    h.split.attest(cpu.PAIR,cpu.PAIR_SHA);h.split.attest(cpu.FUSION,cpu.FUSION_SHA)
    assert list(meta)==[CASE]
    cpu.save(PREFLIGHT,{'scope':'CPU preflight only; no engine build or GPU', 'triplets':meta,
             'probe':h.PROBE_SHA,'ref_splat':h.SPLAT_SHA,'module113':h.prior.FIXED[h.prior.MODULE],
             'module115':h.base.MODULE_SHA,'plans113':{p.name:v for p,v in old_plans.items() if p!=h.prior.REFERENCE},
             'plans115':identity,'runtime':{str(p):v for p,v in runtime.items()},'same_fusion':FUSION_PLAN_SHA,
             'pair_oracle_model':cpu.PAIR_SHA,'fusion_oracle_model':cpu.FUSION_SHA})


def resume_cpu_oracle(out):
    """One mechanical restart of the refused CPU file write, never a GPU recapture."""
    case_log=out/CASE;ram=Path((out/'ram.txt').read_text().strip());case=ram/CASE
    assert ram.parent==Path('/dev/shm') and ram.name.startswith('kirari-gmfss-midpoint-')
    assert json.loads((out/'gpu.result.json').read_text())['plans_unchanged']
    assert (case_log/'ref-splat.exit').read_text().strip()=='2' and (case_log/'ref-splat.log').read_text().strip()=='écriture oracle'
    assert not (case_log/'cpu-oracle-reprise-v2.json').exists() and not (case_log/'comparison').exists()
    assert not (case/'oracle-pair-fusion').exists() and shutil.disk_usage(ram).free>=3*2**30
    old=json.loads((case_log/'pair-oracle.json').read_text())
    expected={k:v['sha256'] for k,v in old['outputs'].items()}
    h.split.attest(h.SPLAT,h.SPLAT_SHA);h.fixtures()
    env=dict(os.environ)
    env['PYTHONPATH']=os.pathsep.join(['/home/ta2b/.cache/uv/archive-v0/'+x for x in
        ('fGsD5C5jyYi8kFme','l_3Pi4cCA7cfr3jC','21e5rICDFvujBkeT','aCUETtV4OWgqFov3')])
    scratch=Path(tempfile.mkdtemp(dir=case,prefix='cpu-full-oracle-reprise-v2-'))
    result={'scope':'one CPU mechanical restart after file write refusal, not a new fixture', 'scratch':str(scratch),
            'historical_write_error':'écriture oracle; original writer does not expose errno; strace unavailable',
            'samples':[],'pair_identical':False,'status':'started'}
    # External CPU sampler, not a thread in the parent that uses preexec_fn.
    sampler_code='import json,shutil,sys,time\nwhile True:\n print(json.dumps({"seconds_monotonic":time.monotonic(),"tmpfs_free_bytes":shutil.disk_usage(sys.argv[1]).free}),flush=True);time.sleep(.25)'
    capacity_log=case_log/'capacity-v2.jsonl'
    capacity_stream=capacity_log.open('xb')
    monitor=subprocess.Popen([sys.executable,'-B','-c',sampler_code,str(ram)],stdout=capacity_stream)
    try:
        h.invoke(case_log,'ort-pair-v2',[sys.executable,HERE/'midpoint_cpu.py','pair',SCRATCH,scratch/'pair-oracle'],deadline=180,env=env)
        new=json.loads((scratch/'pair-oracle/oracle.json').read_text())
        actual={k:v['sha256'] for k,v in new['outputs'].items()}
        result['pair_identical']=actual==expected and new['onnxruntime']==old['onnxruntime'] and new['model_sha256']==old['model_sha256']
        assert result['pair_identical'],'oracle pair différent de la première exécution'
        cpu.save(case_log/'pair-oracle-v2.json',new)
        h.invoke(case_log,'ref-splat-v2',[h.SPLAT,scratch/'pair-oracle',scratch/'splats-oracle',repr(42/83)],deadline=180,env=env)
        h.invoke(case_log,'ort-full-fusion-v2',[sys.executable,HERE/'midpoint_cpu.py','fusion',scratch/'splats-oracle',
                     case/'oracle-pair-fusion','--dtype','<f4'],deadline=90,env=env)
        shutil.copyfile(case/'oracle-pair-fusion/oracle.json',case_log/'oracle-pair-fusion.json')
        paths={role:case/role/('out.f16' if role.endswith('-gpu') else 'out.f32') for role in
               ('113-gpu','115-gpu','113-fusion-oracle','115-fusion-oracle','oracle-pair-fusion')}
        cpu.compare(SCRATCH,paths,case_log/'comparison')
        result['status']='completed'
    except (RuntimeError,OSError,AssertionError) as exc:
        result['status']='stopped';result['reason']=str(exc);result['errno']=getattr(exc,'errno',None)
        result['partial_files']={str(p.relative_to(scratch)):p.stat().st_size for p in scratch.rglob('*') if p.is_file()}
    finally:
        monitor.terminate();monitor.wait(timeout=5);capacity_stream.close()
        result['samples']=[json.loads(s) for s in capacity_log.read_text().splitlines() if s]
        result['min_tmpfs_free_bytes']=min((x['tmpfs_free_bytes'] for x in result['samples']),default=None)
        cpu.save(case_log/'cpu-oracle-reprise-v2.json',result)
        # Le scratch de cette tentative seulement peut être retiré une fois preuve + oracle final présents.
        if result['status']=='completed': shutil.rmtree(scratch)
    if result['status']!='completed': raise RuntimeError(result['reason'])


def main():
    if len(sys.argv)>1 and sys.argv[1]=='cpu-helper':
        cpu.triplet=triplet;sys.argv.pop(1);cpu.main();return
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--gpu-local-authorized',action='store_true');mode.add_argument('--cpu',action='store_true')
    mode.add_argument('--resume-cpu-oracle',action='store_true')
    p.add_argument('--allow-graphics-load',action='store_true');p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.prepare:prepare();return
    configure()
    if a.preflight:preflight();return
    assert PREFLIGHT.is_file() and a.out and a.out.resolve().name=='gmfss-midpoint-nia-v1'
    if a.gpu_local_authorized:h.gpu(a.out.resolve(),a.allow_graphics_load)
    elif a.resume_cpu_oracle:resume_cpu_oracle(a.out.resolve())
    else:h.cpu_phase(a.out.resolve())


if __name__=='__main__':main()
