"""CPU-only exact attribution of half RGB via direct IFNet vs the level-1 RGB splat.

Same authenticated full-control captures/oracles. No new GPU inference or production code.
"""
import gc
import os
import sys
from pathlib import Path
import numpy as np
import probe as p

out=Path(sys.argv[1]).resolve();p.check(out.parent==p.HERE and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU private')
manifest,_=p.preflight();p.check(p.verify_capture(out,manifest)['historical_raw_sha_matches']==27,'capture not authenticated')
prior=p.load(out/'rgb-summary.json');prev=p.load(out/'translation-continuous-attribution.json')
p.check(prior['complete'] and prev['complete'] and not (out/'half-consumers.json').exists(),'fresh attribution')
mask,m3,mid=p.mask,p.m3,p.mid
name='mire-translation';case=p.CPU/name;cap=out/name;proof=manifest['cases'][name]['outputs']
x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE).astype(np.float32)
s=mask.session(mask.fp32.promoted_bytes(str(mid.PAIR)));pair=mask.run_named(s,{'frames':x});del s,x;gc.collect()
oracle={k:np.fromfile(case/proof[k]['file'],'<f4').reshape(v) for k,v in m3.OUTPUTS.items()}
full={k:np.fromfile(p.raw_path(cap,k),'<f2').reshape(v).astype(np.float32) for k,v in m3.OUTPUTS.items()}
tail=mask.session(str(mask.TAIL_PATH));metric0=mask.run_named(tail,{mask.METRIC:oracle[mask.METRIC]});metric1=mask.run_named(tail,{mask.METRIC:full[mask.METRIC]});del tail
flow0={k:oracle[r] for k,r in mask.FLOW.items()};flow1={k:full[r] for k,r in mask.FLOW.items()}
p.check(all(np.array_equal(pair[k][:,:2],flow0[k]) and np.array_equal(pair[k][:,2:3],metric0[mask.TAIL[k]]) for k in flow0) and all(np.array_equal(pair[k],oracle[k]) for k in ('half0','half1')),'whole-pair oracle')
pair1=dict(pair,half0=full['half0'],half1=full['half1'])
p.check(all(np.array_equal(full[k],oracle[k].astype('<f2').astype(np.float32)) for k in ('half0','half1')),'half rounding controls')
lib,fn=mask.splat_bridge()
reference=p.fusion_inputs(pair,flow0,metric0,fn,.5);half=p.fusion_inputs(pair1,flow0,metric0,fn,.5)
# The only changed splat payload should be level-1 image planes (not features).
warped=[f'warped{s}_{l}' for s in (0,1) for l in (1,2,3)]
p.check(all(np.array_equal(reference[k][:,3:],half[k][:,3:]) if k.endswith('_1') else np.array_equal(reference[k],half[k]) for k in warped),'half intervention modifies feature splats')
direct={k:(half[k] if k in ('half0','half1') else reference[k]) for k in reference}
splatted={k:(reference[k] if k in ('half0','half1') else half[k]) for k in reference}
fusion=mask.fp32.promote(mask.onnx.load(mid.FUSION));whole=mask.session(fusion.SerializeToString())
def wrun(feeds):
    value=mask.run_named(whole,feeds)['out'];p.check(value.shape==mid.OUT,'RGB output shape');return value
ref=wrun(reference);p.check(mask.arr_sha(ref)==prior['results'][name]['timepoints']['0.5']['oracle_sha'],'RGB oracle SHA replay')
actual=wrun(half);p.check(mask.arr_sha(actual)==prev['results']['half-rgb-only']['rgb_sha'],'half-only SHA replay');del actual
direct_rgb=wrun(direct);splatted_rgb=wrun(splatted)
restored=p.fusion_inputs(pair,flow1,metric1,fn,.5);restored_rgb=wrun(restored);del restored,whole,direct,splatted;gc.collect()
result={'complete':True,'gpu':False,'scope':'teacher-forced half-rounding branch interventions, complete FP32 independent fusion, no M3 gate change','oracle_rgb_sha':mask.arr_sha(ref),
        'direct_half_only':mask.rgb_metrics(ref,direct_rgb),'splatted_half_only':mask.rgb_metrics(ref,splatted_rgb),
        'full_actual_9_ports_except_half_restored':mask.rgb_metrics(ref,restored_rgb),
        'splat_lvl1_rgb_diff':{k:mask.diff(reference[k][:,:3],half[k][:,:3]) for k in warped if k.endswith('_1')}}
# Independently measure the IFNet cut and its output to GridNet. No whole fusion
# input or weight changes; the previous whole-graph results remain primary in case
# ORT changes reduction schedule when cutting the graph.
MID='/ifnet/Add_16_output_0';MID_SHAPE=(1,3,576,960)
if not any(v.name==MID for v in fusion.graph.value_info):fusion.graph.value_info.append(mask.onnx.helper.make_tensor_value_info(MID,mask.onnx.TensorProto.FLOAT,MID_SHAPE))
extractor=mask.onnx.utils.Extractor(fusion)
ifnet=extractor.extract_model(['half0','half1','time'],[MID]);grid=extractor.extract_model([MID,*warped],['out'])
for graph in (ifnet,grid):mask.onnx.checker.check_model(graph)
si=mask.session(ifnet.SerializeToString());inputs=('half0','half1','time')
i0=mask.run_named(si,{k:reference[k] for k in inputs})[MID];i1=mask.run_named(si,{k:half[k] for k in inputs})[MID];del si
p.check(i0.shape==i1.shape==MID_SHAPE,'IFNet shape');result['ifnet_output_fp32_diff']=mask.diff(i0,i1)
sg=mask.session(grid.SerializeToString())
def grun(i,w):return mask.run_named(sg,{MID:i,**{k:w[k] for k in warped}})['out']
g0=grun(i0,reference);g1=grun(i1,reference);g2=grun(i0,half)
result['cut_controls']={'baseline_vs_whole':mask.diff(ref,g0),'direct_half_vs_whole':mask.diff(direct_rgb,g1),'splat_half_vs_whole':mask.diff(splatted_rgb,g2)}
result['cut_bit_exact']=all(v['bit_exact'] for v in result['cut_controls'].values())
result['cut_grid_effects']={'ifnet_only':mask.rgb_metrics(g0,g1),'warped_rgb_only':mask.rgb_metrics(g0,g2)}
p.dump(out/'half-consumers.json',result)
print('IFNet direct',result['direct_half_only']['psnr_global_db'],'splat',result['splatted_half_only']['psnr_global_db'],'restored',result['full_actual_9_ports_except_half_restored']['psnr_global_db'],'cut exact',result['cut_bit_exact'],flush=True)
