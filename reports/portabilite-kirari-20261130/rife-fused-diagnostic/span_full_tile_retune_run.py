#!/usr/bin/env python3
"""One quality gate, then resident ABBA and real reader ABBA for exact local full tile retune."""
import argparse
import csv
import fcntl
import gc
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import grid_variant_build as g
import span_full_tile_retune_prepare as b
import mixed_motion_b2_span_run as span
import mixed_motion_cpu as mc
import mixed_reader_qualify as common
import stage_oracle as s
from mixed_wide_compare import inventory


def preflight(phase):
    rec=json.loads(b.REC.read_text());base=json.loads(b.span.REC.read_text());quality=json.loads(b.BASE_QUALITY.read_text());out=b.REPORT/phase;common.check(not out.exists(),'phase déjà tentée, pas de reroll')
    for k in ('binary','local_plan','public_plan','candidate_plan'):common.check(g.sha(rec[k])==rec[k+'_sha256'],'identité '+k)
    common.check(g.sha(b.BASE_QUALITY)==rec['base_quality_sha256'] and g.sha(b.span.REC)==rec['span_prepare_sha256'],'preuve base modifiée')
    common.check(all(g.sha(b.span.ROOT/'captures'/n)==v for n,v in quality['raw_sha256'].items()),'captures base modifiées')
    for k in ('app','module','source_span','fixed_span_input','fixed_span_oracle','lifted_span_oracle'):common.check(g.sha(base[k])==base[k+'_sha256'],'identité '+k)
    for v,p in rec['profiles'].items():
        common.check(inventory(Path(p['cache']))==p['cache_initial'],'profil privé cache modifié '+v)
        common.check(all(g.sha(Path(p['models'])/n)==h for n,h in base['models_sha256'].items()),'dérivés modifiés')
        common.check(all(g.sha(Path(x['path'])/'play.toml')==x['sha256'] for x in p['settings'].values()),'réglages différents')
    if phase=='quality':
        common.check(not list((b.ROOT/'captures').iterdir()),'dumps candidat préexistants');used=sum(p.stat().st_size for p in b.ROOT.rglob('*') if p.is_file());common.check(used+rec['capture_bytes_expected']+64*1024**2<=rec['cap_bytes'] and shutil.disk_usage(b.ROOT).free>rec['capture_bytes_expected']+64*1024**2,'cap scratch qualité')
    else:
        q=json.loads((b.REPORT/'quality/result.json').read_text());common.check(q['completed'] and all(g.sha(b.ROOT/'captures'/n)==h for n,h in q['raw_sha256'].items()),'qualité candidat rouge/modifiée')
        if phase=='reader-abba':common.check(json.loads((b.REPORT/'service-abba/summary.json').read_text())['completed'],'service non qualifié')
    return rec,base,quality,out


def execute(binary,tag,log,timeout):
    env=os.environ.copy();env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    argv=['timeout',str(timeout),binary,tag];common.dump(log.parent/'command.json',{'argv':argv})
    with log.open('wb') as f:r=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
    common.check(r.returncode==0,'test GPU exit '+str(r.returncode));text=log.read_text();m=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',text);common.check(m and '734b8f770247bd1e82eb5a94bb031e31' in text,'assertions/UUID absents');return int(m[1]),text


def quality_cpu(base,prior,out,result):
    cap=b.ROOT/'captures';names=('span-fixed.f16','span-A.f16','span-C.f16','warp-span.f16','ring-span.rgba16')
    common.check(set(p.name for p in cap.iterdir())==set(names) and sum((cap/n).stat().st_size for n in names)==base['capture_bytes_expected'],'dumps incomplets')
    result['raw_sha256']={n:g.sha(cap/n) for n in names};result['byte_exact_to_independently_qualified_local']=all(result['raw_sha256'][n]==prior['raw_sha256'][n] for n in names)
    def load(n):return np.fromfile(cap/(n+'.f16'),'<f2').astype(np.float32).reshape(span.OUT_SHAPE)
    fixed=load('span-fixed');oracle=np.fromfile(base['fixed_span_oracle'],'<f4').reshape(span.OUT_SHAPE);score=span.span_metrics(fixed,oracle);result['fixed_span_metrics']=score;result['fixed_span_gate']=span.span_gate(score,json.loads(b.span.BASE_QUALITY.read_text())['metrics_stock']);common.check(result['fixed_span_gate'],'garde SPAN historique rouge');del fixed,oracle;gc.collect()
    if result['byte_exact_to_independently_qualified_local']:
        # Stronger than a permissive numerical gate: exact bytes on both complete Nia source outputs,
        # actual combined GPU RGB and direct ring, already judged with an independent FP32 whole oracle.
        result['nia_span_endpoints']=prior['nia_span_endpoints'];result['combined_rgb']=prior['combined_rgb'];result['combined_rgb_gate55']=prior['combined_rgb_gate55'];result['warp_teacher']=prior['warp_teacher'];result['ring_exact']=prior['ring_exact'];result['full_oracle_proof']='exact all five dumps, inherits independent FP32 Nia whole result from '+str(b.BASE_QUALITY)
    else:
        c,f=mc.contract('425-1080','nia1080');data=np.fromfile(f['file'],'<f2').astype(np.float32).reshape(11,1088,1920)
        aa,cc,warp=load('span-A'),load('span-C'),load('warp-span');flow=np.fromfile(b.span.stage.DEST/'425-1080/nia1080/flow.f16','<f2').astype(np.float32).reshape(4,1088,1920);mask=np.fromfile(b.span.stage.DEST/'425-1080/nia1080/mask.f16','<f2').astype(np.float32).reshape(1,1088,1920)
        teacher=span.physical_span_warp(aa,cc,flow,mask,True);result['warp_teacher']=s.metric(warp,teacher);common.check(np.array_equal(warp,teacher),'teacher warp non exact');del teacher
        ring=np.full((2160,3840,4),65535,dtype='<u2');ring[:,:,:3]=(np.clip(warp,0.,1.).transpose(1,2,0)*np.float32(65535)+np.float32(.5)).astype('<u2');common.check(np.array_equal(ring,np.fromfile(cap/'ring-span.rgba16','<u2').reshape(ring.shape)),'ring direct non exact');del ring;result['ring_exact']=True;gc.collect()
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        sess=ort.InferenceSession(base['lifted_span_oracle'],sess_options=opts,providers=['CPUExecutionProvider']);common.check(sess.get_providers()==['CPUExecutionProvider'],'oracle non CPU')
        def run(x):return sess.run(None,{sess.get_inputs()[0].name:np.ascontiguousarray(x[None])})[0][0]
        ar=run(data[:3,4:1084]);cr=run(data[3:6,4:1084]);del sess;gc.collect();result['nia_span_endpoints']={'A':span.span_metrics(aa,ar),'C':span.span_metrics(cc,cr),'A_oracle_sha256':span.digest_array(ar),'C_oracle_sha256':span.digest_array(cr)};del aa,cc,flow,mask;gc.collect()
        _,fr,mr,_=mc.whole_outputs(c,data);ref=span.physical_span_warp(ar,cr,fr,mr,False);result['combined_rgb']=s.metric(warp,ref);result['combined_rgb_gate55']=mc.psnr55(result['combined_rgb']);result['combined_oracle_sha256']=span.digest_array(ref)
    common.check(result['combined_rgb_gate55'] and result['ring_exact'],'combined RGB/consumer guard red');result['completed']=True


def service(rec,base,out):
    rows=[]
    for variant,cell in b.SCHEDULE:
        folder=out/cell;folder.mkdir();common.graphics_preflight(folder);common.snapshot(folder/'gpu-before.csv');result={'variant':variant,'phase':cell,'completed':False}
        try:
            assertions,_=execute(rec['binary'],'[.span_retune_service_'+cell+']',folder/'capture.log',90);p=b.ROOT/'service'/cell/'times.csv';samples=[float(r['service_ms']) for r in csv.DictReader(p.open())];common.check(len(samples)==10 and all(np.isfinite(samples)) and min(samples)>0,'temps non conformes')
            result.update(completed=True,assertions=assertions,samples_ms=samples,p50_ms=float(np.percentile(samples,50)),p95_ms=float(np.percentile(samples,95)),p99_ms=float(np.percentile(samples,99)),samples_sha256=g.sha(p))
        except Exception as e:result['reason']=str(e)
        finally:common.snapshot(folder/'gpu-after.csv');common.dump(folder/'result.json',result)
        rows.append(result);print(json.dumps(result),flush=True)
        if not result['completed']:break
    good=len(rows)==4 and all(r['completed'] for r in rows);summary={'completed':good,'rows':rows,'scope':'3 warmup,10 measured enqueue+GPU finish, resident weights/input/output, no copy within timed window, ABBA same GPU'}
    if good:summary['median_two_runs']={v:{k:statistics.median(r[k] for r in rows if r['variant']==v) for k in ('p50_ms','p95_ms','p99_ms')} for v in ('base','candidate')}
    common.dump(out/'summary.json',summary);return 0 if good else 3


def reader_one(rec,base,variant,cell,folder):
    cfg=rec['profiles'][variant];cache=Path(cfg['cache']);before=inventory(cache);common.check(before==cfg['cache_initial'],'cache avant différent');settings=Path(cfg['settings'][cell]['path']);stats=folder/'frames.tsv';log=folder/'reader.log';env=common.player_environment(Path(cfg['folder']))
    for k in list(env):
        if k.startswith('KIRARI_AB_') or k in ('LD_PRELOAD','LD_AUDIT'):env.pop(k,None)
    env.update(KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE='1',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    argv=[base['app'],'play',base['clip']['file'],'--debug','--mute','--no-resume','--present=wayland','--window=1920x1080','--work-height=0','--rife=2','--motion=rife',f'--rife-model={base["model"]["file"]}',f'--model={base["source_span"]}','--no-scene-map','--no-span-reuse','--no-span-tiles','--sdr',f'--data-dir={settings}',f'--stats={stats}'];common.dump(folder/'command.json',{'argv':argv,'timeout_s':180});common.player_run(argv,log,180,env);text=log.read_text(errors='replace')
    required=(span.MARK,'RIFE fusionné : six moteurs et noyaux de colle, flot et masque','SPAN ×2','1920x1080 → 3840x2160','moteur SPAN '+base['expected_new_span_key'],'images intermédiaires écrites directement dans le slot du ring')
    common.check(all(x in text for x in required) and all(x not in text for x in ('RIFE fusionné indisponible','RIFE motion B2 privé refusé','construit en ','artefact réécrit')),'route/repli/rebuild inattendu')
    after=inventory(cache);common.dump(folder/'cache-after.json',after);common.check(before==after,'cache après différent')
    pairs=re.findall(r'RIFE[^\n]*?: (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',text);common.check(pairs,'compteurs paire absents');count,interp,cuts,held=(sum(int(r[i]) for r in pairs) for i in range(4))
    with stats.open(newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    fresh=[r for r in rows if r['fresh']=='1'];common.check(fresh and max(int(r['pts_us']) for r in fresh)>=int((base['clip']['duration']-.5)*1e6),'EOF réel non attesté');visible=common.visible_stats(stats,rows);common.check(visible and visible['images_neuves']>0,'Wayland non confirmé')
    timings={}
    for k,label in (('span','moteur 3×1080×1920'),('rife','moteur RIFE fusionné 1920×1088'),('warp','warp et mélange')):
        m=re.search(r'profil GPU : '+re.escape(label)+r' · (\d+) mesures, total [^,]+, médiane ([0-9.]+) ms, p95 ([0-9.]+) ms',text)
        if k=='span':common.check(m,'profil SPAN absent')
        if m:timings[k]={'samples':int(m[1]),'p50_ms':float(m[2]),'p95_ms':float(m[3])}
    fin=re.search(r'fin : (\d+) images neuves, (\d+) présentations, (\d+) sautées, (\d+) manquées',text);common.check(fin,'compteurs fin absents')
    return dict(completed=True,cache_unchanged=True,source_pairs=count,interpolated=interp,cuts=cuts,held=held,cadence_coverage_green=(count>0 and interp>0 and cuts>0),fresh=len(fresh),confirmed_fresh=visible['images_neuves'],confirmed_fresh_hz=visible['images_neuves_s'],visible_p50_ms=visible['visible_p50_ms'],visible_p95_ms=visible['visible_p95_ms'],visible_p99_ms=visible['visible_p99_ms'],dropped=int(fin[3]),missing=int(fin[4]),gpu_timings=timings,eof_last_pts_us=max(int(r['pts_us']) for r in fresh))


def reader_abba(rec,base,out):
    rows=[]
    for variant,cell in b.SCHEDULE:
        folder=out/cell;folder.mkdir();common.graphics_preflight(folder);common.snapshot(folder/'gpu-before.csv');result={'variant':variant,'phase':cell,'completed':False}
        try:result.update(reader_one(rec,base,variant,cell,folder))
        except Exception as e:result['reason']=str(e)
        finally:common.snapshot(folder/'gpu-after.csv');common.dump(folder/'result.json',result)
        rows.append(result);print(json.dumps(result),flush=True)
        if not result['completed']:break
    good=len(rows)==4 and all(r['completed'] for r in rows);summary={'completed':good,'rows':rows,'scope':'true reader ABBA same 8.008s source/recipe, first identity/rebuild error stops; red cadence/coverage deliberately measured as outcome, not treated as mechanical failure'}
    if good:
        fields=('fresh','confirmed_fresh','confirmed_fresh_hz','missing','dropped','visible_p95_ms','visible_p99_ms','interpolated','cuts');summary['median_two_runs']={v:{k:statistics.median(r[k] for r in rows if r['variant']==v) for k in fields}|{'span_p50_ms':statistics.median(r['gpu_timings']['span']['p50_ms'] for r in rows if r['variant']==v)} for v in ('base','candidate')}
    common.dump(out/'summary.json',summary);return 0 if good else 3


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=('quality','service-abba','reader-abba'),required=True);p.add_argument('--local-authorized',action='store_true');a=p.parse_args();rec,base,prior,out=preflight(a.phase)
    if not a.local_authorized:print('CPU preflight PASS',a.phase);return 0
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(common.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();common.dump(out/'identity.json',{'prepare_sha256':g.sha(b.REC),'phase':a.phase,'schedule':b.SCHEDULE if a.phase!='quality' else None})
        if a.phase=='service-abba':return service(rec,base,out)
        if a.phase=='reader-abba':return reader_abba(rec,base,out)
        result={'phase':'quality','completed':False,'prepare_sha256':g.sha(b.REC)};common.graphics_preflight(out);common.snapshot(out/'gpu-before.csv')
        try:
            assertions,text=execute(rec['binary'],'[.span_retune_quality]',out/'capture.log',180);result['assertions']=assertions
            m=re.search(r'^strict gate floor=([0-9.eE+-]+) candidate=([0-9.eE+-]+) fallback= against_float=1$',text,re.M);common.check(m and float(m[2])>=float(m[1]),'garde interne stricte rouge');result['strict_gate']={'floor':float(m[1]),'db':float(m[2]),'against_float':True,'fallback':False}
        except Exception as e:result['reason']=str(e)
        finally:common.snapshot(out/'gpu-after.csv');common.dump(out/'gpu-terminal.json',result)
    if not result.get('reason'):
        try:quality_cpu(base,prior,out,result)
        except Exception as e:result['reason']=str(e)
    common.dump(out/'result.json',result);print(json.dumps({k:result.get(k) for k in ('completed','reason','strict_gate','byte_exact_to_independently_qualified_local','fixed_span_metrics','combined_rgb')}));return 0 if result['completed'] else 3


if __name__=='__main__':sys.exit(main())
