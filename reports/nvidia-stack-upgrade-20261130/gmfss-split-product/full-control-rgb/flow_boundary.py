"""CPU-only single flow-boundary causal comparison, fixed correct direct IFNet input."""
import gc,os,sys
from pathlib import Path
import numpy as np
import probe as p

out=Path(sys.argv[1]).resolve();p.check(out.parent==p.HERE and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU private')
manifest,_=p.preflight();p.check(p.verify_capture(out,manifest)['historical_raw_sha_matches']==27,'capture not authenticated')
prior=p.load(out/'mixed-ifnet-rgb.json');p.check(prior['complete'] and not (out/'flow-boundary-causal.json').exists(),'fresh attribution')
mask,m3,mid=p.mask,p.m3,p.mid;name='mire-translation';case=p.CPU/name;cap=out/name;proof=manifest['cases'][name]['outputs']
x=np.fromfile(case/'input.f16','<f2').reshape(m3.SHAPE).astype(np.float32)
s=mask.session(mask.fp32.promoted_bytes(str(mid.PAIR)));pair=mask.run_named(s,{'frames':x});del s,x;gc.collect()
oracle={k:np.fromfile(case/proof[k]['file'],'<f4').reshape(v) for k,v in m3.OUTPUTS.items()}
full={k:np.fromfile(p.raw_path(cap,k),'<f2').reshape(v).astype(np.float32) for k,v in m3.OUTPUTS.items()}
tail=mask.session(str(mask.TAIL_PATH));metric0=mask.run_named(tail,{mask.METRIC:oracle[mask.METRIC]});metric1=mask.run_named(tail,{mask.METRIC:full[mask.METRIC]});del tail
flow0={k:oracle[r] for k,r in mask.FLOW.items()};flow1={k:full[r] for k,r in mask.FLOW.items()};rounded={k:v.astype('<f2').astype(np.float32) for k,v in flow0.items()}
p.check(all(np.array_equal(pair[k][:,:2],flow0[k]) and np.array_equal(pair[k][:,2:3],metric0[mask.TAIL[k]]) for k in flow0) and all(np.array_equal(pair[k],oracle[k]) for k in ('half0','half1')),'whole-pair oracle')
pair1=dict(pair,half0=full['half0'],half1=full['half1']);lib,fn=mask.splat_bridge()
reference=p.fusion_inputs(pair,flow0,metric0,fn,.5)
fusion=mask.fp32.promote(mask.onnx.load(mid.FUSION));MID='/ifnet/Add_16_output_0';shape=(1,3,576,960)
if not any(v.name==MID for v in fusion.graph.value_info):fusion.graph.value_info.append(mask.onnx.helper.make_tensor_value_info(MID,mask.onnx.TensorProto.FLOAT,shape))
ext=mask.onnx.utils.Extractor(fusion);keys=('half0','half1','time');warped=[f'warped{s}_{l}' for s in (0,1) for l in (1,2,3)]
i=mask.session(ext.extract_model(list(keys),[MID]).SerializeToString());g=mask.session(ext.extract_model([MID,*warped],['out']).SerializeToString())
middle=mask.run_named(i,{k:reference[k] for k in keys})[MID];del i
def grid(feeds):return mask.run_named(g,{MID:middle,**{k:feeds[k] for k in warped}})['out']
base=grid(reference);p.check(mask.arr_sha(base)==prior['oracle_rgb_sha'],'oracle SHA');del reference
def causal(flows):return grid(p.fusion_inputs(pair1,flows,metric1,fn,.5))
true=causal(flow0);rounding=causal(rounded);actual=causal(flow1)
p.check(mask.arr_sha(actual)==prior['results']['only_direct_half_restored_ideal']['sha'],'actual warp control SHA')
def result(v):return {'rgb_vs_whole_oracle':mask.rgb_metrics(base,v),'rgb_sha':mask.arr_sha(v)}
p.dump(out/'flow-boundary-causal.json',{'complete':True,'gpu':False,'scope':'one causal intervention at t=.5, fixed restored IFNet FP32 direct inputs, actual half RGB splat and actual MetricNet identical; flow boundary F32 vs rounded F16 vs captured plan; no M3 change',
       'results':{'oracle_f32_flows':result(true),'oracle_round_f16_flows':result(rounding),'actual_f16_flows':result(actual)},
       'rounding_effect_vs_true_same_context':mask.rgb_metrics(true,rounding),'actual_excess_vs_rounding_same_context':mask.rgb_metrics(rounding,actual)})
print('true',mask.rgb_metrics(base,true)['psnr_global_db'],'rounding',mask.rgb_metrics(base,rounding)['psnr_global_db'],'actual',mask.rgb_metrics(base,actual)['psnr_global_db'],flush=True)
