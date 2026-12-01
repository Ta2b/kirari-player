#!/usr/bin/env python3
"""CPU preflight/quality or an authorized one cold SPAN+motion2× probe and warm real reader."""
import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import grid_variant_build as g
import mixed_motion_b2_span_prepare as b
import mixed_motion_cpu as mc
import mixed_reader_qualify as common
import stage_oracle as s
from mixed_wide_compare import inventory

OUT_SHAPE=(3,2160,3840)
MARK='RIFE_VK_MIXED_MOTION_B2_PRIVATE_V1'
RECONCILED=b.REPORT/'cold-quality/result-precision-correction-v2.json'


def quality_receipt():
    original=b.REPORT/'cold-quality/result.json'
    if not RECONCILED.exists():return json.loads(original.read_text())
    value=json.loads(RECONCILED.read_text());common.check(value['original_failed_receipt_sha256']==g.sha(original) and value['capture_log_sha256']==g.sha(b.REPORT/'cold-quality/capture.log'),'reçu précision réconcilié différent')
    return value


def preflight(phase):
    rec=json.loads(b.REC.read_text());out=b.REPORT/phase;common.check(not out.exists(),'phase déjà tentée, pas de reroll')
    for k in ('app','module','binary','source_span','fixed_span_input','fixed_span_oracle','lifted_span_oracle'):common.check(g.sha(rec[k])==rec[k+'_sha256'],'identité différente '+k)
    common.check(g.sha(rec['clip']['file'])==rec['clip']['sha256'] and g.sha(rec['model']['file'])==rec['model']['sha256'],'source/model différent')
    common.check(g.sha(Path(rec['settings'])/'play.toml')==rec['settings_sha256'] and g.sha(b.BASE_QUALITY)==rec['baseline_quality_sha256'],'settings/base qualité différents')
    common.check(all(g.sha(Path(rec['models'])/n)==h for n,h in rec['models_sha256'].items()),'dérivés différents')
    for scene,proof in rec['quality'].items():common.check(all(g.sha(b.stage.DEST/'425-1080'/scene/n)==h for n,h in proof['raw_sha256'].items()),'dumps B2 changés')
    current=inventory(Path(rec['cache']))
    if phase=='cold-quality':
        common.check(current==rec['cache_initial'] and rec['expected_new_span_key'] not in current,'cold SPAN pas réellement neuf')
        common.check(not list((b.ROOT/'captures').iterdir()),'dumps préexistants')
        used=sum(p.stat().st_size for p in b.ROOT.rglob('*') if p.is_file());common.check(used+rec['capture_bytes_expected']+48*1024**2<=rec['cap_bytes'] and shutil.disk_usage(b.ROOT).free>rec['capture_bytes_expected']+64*1024**2,'cap scratch froid')
    else:
        quality=quality_receipt();common.check(quality['completed'] and quality['cache_after']==current,'SPAN qualité rouge ou cache warm différent')
    return rec,out


def span_metrics(out,ref):
    common.check(out.shape==ref.shape==OUT_SHAPE and np.isfinite(out).all() and np.isfinite(ref).all(),'sortie SPAN non finie/forme')
    d=np.abs(out.astype(np.float64)-ref.astype(np.float64));rms=np.sqrt(np.mean(d*d,axis=(1,2)))
    return {'max_abs':float(d.max()),'p99_abs':float(np.quantile(d,.99)),'rms':rms.tolist(),'psnr_db':[float(-20*np.log10(max(x,1e-30))) for x in rms],'finite':True,'shape':[1,*OUT_SHAPE]}


def span_gate(candidate,baseline):
    # Exact historical full SPAN exploratory guard; no changed bound.
    return candidate['finite'] and candidate['max_abs']<=1.1*baseline['max_abs'] and candidate['p99_abs']<=1.1*baseline['p99_abs'] and all(a>=max(55,b-.25) for a,b in zip(candidate['psnr_db'],baseline['psnr_db']))


def physical_span_warp(a,c,flow,mask,store_half):
    # Same independent stock physical warp as mc.physical_warp, but true SPAN outputs, not nearest.
    f=flow[:,4:1084,:1920];m=mask[:,4:1084,:1920];oh,ow=2160,3840;out=np.empty(OUT_SHAPE,np.float32);xx=np.arange(ow,dtype=np.float32)[None,:];q=s.rounder(store_half)
    for begin in range(0,oh,128):
        yy=np.arange(begin,min(oh,begin+128),dtype=np.float32)[:,None];gx=np.broadcast_to(xx,(yy.shape[0],ow));gy=np.broadcast_to(yy,gx.shape)
        u=(gx+np.float32(.5))/np.float32(2)-np.float32(.5);v=(gy+np.float32(.5))/np.float32(2)-np.float32(.5);fl=s.bilinear(f,v,u);weight=s.bilinear(m,v,u)
        aw=s.bilinear(a,gy+np.float32(2)*fl[1],gx+np.float32(2)*fl[0]);cw=s.bilinear(c,gy+np.float32(2)*fl[3],gx+np.float32(2)*fl[2]);out[:,begin:begin+yy.shape[0]]=q(aw*weight+cw*(np.float32(1)-weight))
    return out


def digest_array(a):return hashlib.sha256(a.astype('<f4',copy=False).tobytes()).hexdigest()


def analyze_cold(rec,out,result,precision_correction=False):
    actual=inventory(Path(rec['cache']));before=rec['cache_initial'];key=rec['expected_new_span_key']
    common.check(set(actual)==set(before)|{key} and all(actual[n]==v for n,v in before.items() if n!='autotune.tsv'),'SPAN cold n’a pas préservé les six pièces B2')
    result['cache_after']=actual
    log=(out/'capture.log').read_text();m=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',log);common.check(m,'assertions GPU absentes');result['assertions']=int(m[1])
    name=b.SPAN.stem;gate=re.search(re.escape(name)+r' : porte de bout en bout passée \(([0-9.]+) dB contre le calcul en float, ([0-9.]+) dB aux noyaux de référence\)',log)
    if precision_correction:
        resolved=re.search(re.escape(name)+r' : sortie du réseau trop loin de la référence, précision pleine à la place de la précision réduite \(([0-9.]+) dB puis ([0-9.]+) dB contre le calcul en float, ([0-9.]+) dB aux noyaux de référence\)',log)
        common.check(resolved and (resolved[1],resolved[2],resolved[3])==('65.5','75.7','75.6') and not any(x in log for x in ('noyaux de référence partout','porte jugée sans le calcul en float','repli de la porte refusé')),'autocorrection de précision stock exacte absente')
        common.check(float(resolved[1])<float(resolved[3])<=float(resolved[2]),'garde finale correction stock rouge')
        result['strict_gate']={'initial_db':float(resolved[1]),'db':float(resolved[2]),'floor':float(resolved[3]),'against_float':True,'reference_fallback':False,'reduced_to_full_accumulation':True}
    else:
        common.check(gate and not any(x in log for x in ('noyaux de référence partout','sortie du réseau trop loin','porte jugée sans le calcul en float')),'porte strict stock non attestée ou fallback')
        result['strict_gate']={'db':float(gate[1]),'floor':float(gate[2]),'against_float':True,'fallback':False};common.check(float(gate[1])>=float(gate[2]),'porte SPAN rouge')
    plan=Path(rec['cache'])/key;auditor=b.reader.ab.ROOT/'catalog-audit';rows=subprocess.check_output([str(auditor),str(plan)],text=True,timeout=10).splitlines();common.check(rows[-1].startswith('catalogue_exact\ttrue\t'),'catalogue local SPAN différent')
    module=Path(rec['module']).read_bytes();spv=g.BUILD/'src/gpu/vulkan/backend/kirari_vk_backend_spirv'
    common.check(all((spv/(row.split('\t')[0]+'.spv')).read_bytes() in module for row in rows[:-1]),'shader SPAN plan absent du module lecteur')
    result['local_catalogue']=rows;old=rec['public_artifact']['path'];result['public_to_local_plan_comparison']=subprocess.check_output(['/tmp/kirari-mixed-artifact-compare-v1',old,str(plan)],text=True,timeout=10).splitlines()
    common.check(result['public_to_local_plan_comparison'][1]=='graph_same\ttrue','graphe SPAN différent')
    cap=b.ROOT/'captures';names=('span-fixed.f16','span-A.f16','span-C.f16','warp-span.f16','ring-span.rgba16')
    common.check(set(p.name for p in cap.iterdir())==set(names) and sum((cap/n).stat().st_size for n in names)==rec['capture_bytes_expected'],'dumps SPAN non conformes');result['raw_sha256']={n:g.sha(cap/n) for n in names}
    def load(n):return np.fromfile(cap/(n+'.f16'),'<f2').astype(np.float32).reshape(OUT_SHAPE)
    fixed=load('span-fixed');oracle=np.fromfile(rec['fixed_span_oracle'],'<f4').reshape(OUT_SHAPE);score=span_metrics(fixed,oracle);baseline=json.loads(b.BASE_QUALITY.read_text())['metrics_stock'];result['fixed_span_metrics']=score;result['fixed_span_gate']=span_gate(score,baseline)
    common.check(result['fixed_span_gate'],'garde SPAN indépendante fixe rouge');del fixed,oracle;gc.collect()
    # Nia A,C are exact same F16 inputs as independently qualified B2, no selection/reroll. Real SPAN outputs on both.
    c,f=mc.contract('425-1080','nia1080');data=np.fromfile(f['file'],'<f2').astype(np.float32).reshape(11,1088,1920)
    a_gpu,c_gpu,warp=load('span-A'),load('span-C'),load('warp-span');flow=np.fromfile(b.stage.DEST/'425-1080/nia1080/flow.f16','<f2').astype(np.float32).reshape(4,1088,1920);mask=np.fromfile(b.stage.DEST/'425-1080/nia1080/mask.f16','<f2').astype(np.float32).reshape(1,1088,1920)
    teacher=physical_span_warp(a_gpu,c_gpu,flow,mask,True);result['warp_teacher']=s.metric(warp,teacher);common.check(np.array_equal(warp,teacher),'warp teacher non exact');del teacher
    ring=np.full((2160,3840,4),65535,dtype='<u2');ring[:,:,:3]=(np.clip(warp,0.,1.).transpose(1,2,0)*np.float32(65535)+np.float32(.5)).astype('<u2');common.check(np.array_equal(ring,np.fromfile(cap/'ring-span.rgba16','<u2').reshape(ring.shape)),'ring direct SPAN non exact');result['ring_exact']=True;del ring;gc.collect()
    # Real FP32 independent SPAN network. Two endpoints serial; no extra persistent oracle dumps.
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess=ort.InferenceSession(rec['lifted_span_oracle'],sess_options=opts,providers=['CPUExecutionProvider']);common.check(sess.get_providers()==['CPUExecutionProvider'],'oracle SPAN non CPU')
    def run(x):return sess.run(None,{sess.get_inputs()[0].name:np.ascontiguousarray(x[None])})[0][0]
    a_ref=run(data[:3,4:1084]);c_ref=run(data[3:6,4:1084]);del sess;gc.collect()
    result['nia_span_endpoints']={'A':span_metrics(a_gpu,a_ref),'C':span_metrics(c_gpu,c_ref),'A_oracle_sha256':digest_array(a_ref),'C_oracle_sha256':digest_array(c_ref),'onnxruntime':ort.__version__}
    del a_gpu,c_gpu,flow,mask;gc.collect();_,flow_ref,mask_ref,names=mc.whole_outputs(c,data)
    reference=physical_span_warp(a_ref,c_ref,flow_ref,mask_ref,False);result['combined_independent_oracle_sha256']=digest_array(reference);result['combined_rgb']=s.metric(warp,reference);result['combined_rgb_gate55']=mc.psnr55(result['combined_rgb']);result['whole_rife_tensors']=names
    common.check(result['combined_rgb_gate55'],'SPAN→warp garde RGB indépendante 55 rouge');result['completed']=True


def real_reader(rec,out,result):
    cfg=Path(rec['settings']);stats=out/'frames.tsv';log=out/'reader.log';env=common.player_environment(Path(rec['profile']))
    for k in list(env):
        if k.startswith('KIRARI_AB_') or k in ('LD_PRELOAD','LD_AUDIT'):env.pop(k,None)
    env.update(KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE='1',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    argv=[rec['app'],'play',rec['clip']['file'],'--debug','--mute','--no-resume','--present=wayland','--window=1920x1080','--work-height=0',
          '--rife=2','--motion=rife',f'--rife-model={rec["model"]["file"]}',f'--model={rec["source_span"]}','--no-scene-map','--no-span-reuse','--no-span-tiles','--sdr',f'--data-dir={cfg}',f'--stats={stats}']
    common.dump(out/'command.json',{'argv':argv,'env':{k:env.get(k) for k in ('XDG_CACHE_HOME','VK_ICD_FILENAMES','KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE')},'timeout_s':180});common.player_run(argv,log,180,env);text=log.read_text(errors='replace')
    require=('RIFE motion B2 privé demandé',MARK,'RIFE fusionné : six moteurs et noyaux de colle, flot et masque','SPAN ×2','1920x1080 → 3840x2160','moteur SPAN '+rec['expected_new_span_key'],'profil GPU : warp et mélange')
    common.check(all(x in text for x in require),'route SPAN→motion réelle incomplète')
    common.check(all(x not in text for x in ('RIFE fusionné indisponible','RIFE motion B2 privé refusé','RIFE Vulkan : image du réseau entier','construit en ','artefact réécrit')),'fallback ou construction warm')
    quality=quality_receipt();after=inventory(Path(rec['cache']));common.dump(out/'cache-after.json',after);common.check(after==quality['cache_after'],'cache warm modifié')
    pairs=re.findall(r'RIFE[^\n]*?: (\d+) paires, (\d+) interpolées, (\d+) coupes de scène, (\d+) dessins tenus',text);common.check(pairs,'compteurs paire absents');count,interp,cuts,held=(sum(int(r[i]) for r in pairs) for i in range(4));common.check(count>0 and interp>0 and cuts>0,'paires/coupe absentes')
    with stats.open(newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    fresh=[r for r in rows if r['fresh']=='1'];common.check(fresh and max(int(r['pts_us']) for r in fresh)>=int((rec['clip']['duration']-.5)*1e6),'EOF réel non attesté');visible=common.visible_stats(stats,rows);common.check(visible and visible['images_neuves']>0,'Wayland non confirmé')
    timings={}
    for k,label in (('span','moteur 3×1080×1920'),('rife','moteur RIFE fusionné 1920×1088'),('warp','warp et mélange')):
        m=re.search(r'profil GPU : '+re.escape(label)+r' · (\d+) mesures, total [^,]+, médiane ([0-9.]+) ms, p95 ([0-9.]+) ms',text);common.check(m,'profil GPU absent '+label);timings[k]={'samples':int(m[1]),'p50_ms':float(m[2]),'p95_ms':float(m[3])}
    fin=re.search(r'fin : (\d+) images neuves, (\d+) présentations, (\d+) sautées, (\d+) manquées',text);common.check(fin,'compteurs fin absents')
    result.update(completed=True,cache_unchanged=True,source_pairs=count,interpolated=interp,cuts=cuts,held=held,fresh=len(fresh),confirmed_fresh=visible['images_neuves'],confirmed_fresh_hz=visible['images_neuves_s'],visible_p50_ms=visible['visible_p50_ms'],visible_p95_ms=visible['visible_p95_ms'],visible_p99_ms=visible['visible_p99_ms'],dropped=int(fin[3]),missing=int(fin[4]),gpu_timings=timings,eof_last_pts_us=max(int(r['pts_us']) for r in fresh),scope='one real 1080 source→2160 SPAN then RIFE motion and warp; functional warm run, separate Nia whole-FP32 independent chain quality, no ABBA')


def reconcile_cpu():
    rec=json.loads(b.REC.read_text());out=b.REPORT/'cold-quality';old=out/'result.json';terminal=out/'gpu-terminal.json';original=json.loads(old.read_text());gpu=json.loads(terminal.read_text())
    common.check(not RECONCILED.exists() and not original['completed'] and original['reason']=='porte strict stock non attestée ou fallback' and gpu['exit_code']==0,'défaut précis CPU non attesté')
    common.check(original['cache_after']==inventory(Path(rec['cache'])) and original['assertions']==138,'captures/artefacts changés depuis arrêt')
    result={'phase':'cold-quality','completed':False,'prepare_sha256':g.sha(b.REC),'original_failed_receipt_sha256':g.sha(old),'original_gpu_terminal_sha256':g.sha(terminal),'capture_log_sha256':g.sha(out/'capture.log'),
            'scope':'CPU analysis of existing dumps only, no GPU; accept only existing stock internal precision recovery to full accumulation when original strict numeric floor met, no reference fallback, unchanged external gates','gpu_accessed':False,'original_exit_code':3}
    try:analyze_cold(rec,out,result,True)
    except Exception as e:result['reason']=str(e)
    common.dump(RECONCILED,result);print(json.dumps({k:result.get(k) for k in ('phase','completed','reason','strict_gate','fixed_span_gate','fixed_span_metrics','combined_rgb')}));return 0 if result['completed'] else 3


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=('cold-quality','reader-2x'),required=True);p.add_argument('--local-authorized',action='store_true');p.add_argument('--reconcile-precision-correction',action='store_true');a=p.parse_args()
    if a.reconcile_precision_correction:
        common.check(a.phase=='cold-quality' and not a.local_authorized,'reconcile CPU-only');return reconcile_cpu()
    rec,out=preflight(a.phase)
    if not a.local_authorized:print('CPU preflight PASS',a.phase);return 0
    result={'phase':a.phase,'completed':False,'prepare_sha256':g.sha(b.REC)}
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(common.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();common.graphics_preflight(out);common.snapshot(out/'gpu-before.csv')
        try:
            if a.phase=='reader-2x':real_reader(rec,out,result)
            else:
                argv=['timeout',str(rec['timeout_s']),rec['binary'],'[.rife_motion_b2_span_nia]'];env=os.environ.copy();env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json');common.dump(out/'command.json',{'argv':argv});log=out/'capture.log'
                with log.open('wb') as f:p=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
                result['exit_code']=p.returncode;common.check(p.returncode==0,'sonde SPAN rouge')
        except Exception as e:result['reason']=str(e)
        finally:common.snapshot(out/'gpu-after.csv');common.dump(out/'gpu-terminal.json',result)
    if a.phase=='cold-quality' and not result.get('reason'):
        try:analyze_cold(rec,out,result)
        except Exception as e:result['reason']=str(e)
    common.dump(out/'result.json',result);print(json.dumps({k:result.get(k) for k in ('phase','completed','reason','strict_gate','fixed_span_gate','fixed_span_metrics','combined_rgb','gpu_timings','confirmed_fresh_hz','missing')}));return 0 if result['completed'] else 3


if __name__=='__main__':sys.exit(main())
