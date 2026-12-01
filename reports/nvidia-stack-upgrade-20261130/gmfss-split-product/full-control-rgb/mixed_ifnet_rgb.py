"""CPU-only GridNet continuation of the single rejected-local mixed IFNet raw.

No new GPU, no plan change and no admission. The actual six GMFlow warps are held fixed.
"""
import gc,os,sys
from pathlib import Path
import numpy as np
import probe as p
import mixed_ifnet as mixed

out=Path(sys.argv[1]).resolve();gpu=Path(sys.argv[2]).resolve();p.check(out.parent==gpu.parent==p.HERE and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU private')
manifest,_=p.preflight();p.check(p.verify_capture(out,manifest)['historical_raw_sha_matches']==27,'capture not authenticated')
prior=p.load(out/'rgb-summary.json');cons=p.load(out/'half-consumers.json');decision=p.load(gpu/'decision.json');plan=p.load(gpu/'plan.json')
p.check(not decision['complete'] and list(decision['results'])==['mire-translation'] and plan['plan_sha']==p.sha(gpu/'mixed.plan')=='f4700bbd69d1e1cc9493b970dfd5814c2fb94ae04d51be1f86e0208e16470507','mixed plan and red decision')
p.check(cons['cut_bit_exact'] and not (out/'mixed-ifnet-rgb.json').exists(),'fresh independent diagnostic')
name='mire-translation';raw=list((gpu/name).glob('*.output.*.raw'));p.check(len(raw)==1 and p.sha(raw[0])==decision['results'][name]['raw_sha'],'actual raw identity')
mask,m3,mid=p.mask,p.m3,p.mid;case=p.CPU/name;cap=out/name;proof=manifest['cases'][name]['outputs']
x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE).astype(np.float32)
s=mask.session(mask.fp32.promoted_bytes(str(mid.PAIR)));pair=mask.run_named(s,{'frames':x});del s,x;gc.collect()
oracle={k:np.fromfile(case/proof[k]['file'],'<f4').reshape(v) for k,v in m3.OUTPUTS.items()}
full={k:np.fromfile(p.raw_path(cap,k),'<f2').reshape(v).astype(np.float32) for k,v in m3.OUTPUTS.items()}
tail=mask.session(str(mask.TAIL_PATH));metric0=mask.run_named(tail,{mask.METRIC:oracle[mask.METRIC]});metric1=mask.run_named(tail,{mask.METRIC:full[mask.METRIC]});del tail
flow0={k:oracle[r] for k,r in mask.FLOW.items()};flow1={k:full[r] for k,r in mask.FLOW.items()}
p.check(all(np.array_equal(pair[k][:,:2],flow0[k]) and np.array_equal(pair[k][:,2:3],metric0[mask.TAIL[k]]) for k in flow0) and all(np.array_equal(pair[k],oracle[k]) for k in ('half0','half1')),'whole-pair oracle')
pair1=dict(pair,half0=full['half0'],half1=full['half1']);lib,fn=mask.splat_bridge()
reference=p.fusion_inputs(pair,flow0,metric0,fn,.5);actual=p.fusion_inputs(pair1,flow1,metric1,fn,.5);restored=p.fusion_inputs(pair,flow1,metric1,fn,.5)
fusion=mask.fp32.promote(mask.onnx.load(mid.FUSION));MID=mixed.MID;shape=mixed.SHAPE
if not any(v.name==MID for v in fusion.graph.value_info):fusion.graph.value_info.append(mask.onnx.helper.make_tensor_value_info(MID,mask.onnx.TensorProto.FLOAT,shape))
ext=mask.onnx.utils.Extractor(fusion);keys=('half0','half1','time');warped=[f'warped{s}_{l}' for s in (0,1) for l in (1,2,3)]
i=mask.session(ext.extract_model(list(keys),[MID]).SerializeToString());g=mask.session(ext.extract_model([MID,*warped],['out']).SerializeToString())
def mi(feeds):return mask.run_named(i,{k:feeds[k] for k in keys})[MID]
def rg(middle,feeds):return mask.run_named(g,{MID:middle,**{k:feeds[k] for k in warped}})['out']
i0=mi(reference);i1=mi(actual);middle=np.fromfile(raw[0],'<f2').reshape(shape).astype(np.float32);rounded=i0.astype('<f2').astype(np.float32)
p.check(p.mask.arr_sha(i0.astype('<f2'))==p.load(mixed.OUT/'receipt.json')['cases'][name]['oracle_rounded_sha'],'mixed independent oracle SHA')
base=rg(i0,reference);old=rg(i1,actual);p.check(mask.arr_sha(base)==prior['results'][name]['timepoints']['0.5']['oracle_sha'] and mask.arr_sha(old)==prior['results'][name]['timepoints']['0.5']['candidate_sha'],'cut replay original SHA')
ideal_restored=rg(i0,restored);expected=cons['full_actual_9_ports_except_half_restored'];p.check(mask.rgb_metrics(base,ideal_restored)==expected,'half-restored control differs')
ideal_direct=rg(i0,actual);ideal_boundary=rg(rounded,actual);mixed_rgb=rg(middle,actual)
def rows(v):return {'rgb':mask.rgb_metrics(base,v),'sha':mask.arr_sha(v)}
p.dump(out/'mixed-ifnet-rgb.json',{'complete':True,'gpu':False,'scope':'teacher-forced exact mixed IFNet raw into independent GridNet, actual GMFlow warps held fixed, not product qualification; local bitwise red unchanged','mixed_plan_sha':plan['plan_sha'],'mixed_raw_sha':p.sha(raw[0]),'oracle_rgb_sha':mask.arr_sha(base),
    'results':{'original_full_control':rows(old),'all_half_restored_ideal':rows(ideal_restored),'only_direct_half_restored_ideal':rows(ideal_direct),'only_direct_half_restored_ideal_output_half':rows(ideal_boundary),'actual_mixed_ifnet':rows(mixed_rgb)},
    'mixed_vs_ideal_same_warps':mask.rgb_metrics(ideal_boundary,mixed_rgb),'output_fp16_boundary_vs_ideal_same_warps':mask.rgb_metrics(ideal_direct,ideal_boundary)})
print('mixed RGB vs oracle',mask.rgb_metrics(base,mixed_rgb)['psnr_global_db'],'vs ideal same warps',mask.rgb_metrics(ideal_boundary,mixed_rgb)['psnr_global_db'],flush=True)
