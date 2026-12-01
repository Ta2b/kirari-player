#!/usr/bin/env python3
"""CPU motion oracle: independent whole fields, normalized reconstruction and real pixel-warp contract."""
import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import onnx

import mixed_wide_cpu as w
import stage_oracle as s

HERE=w.HERE;REPORT=w.REPORT/'motion-private';RECEIPT=w.RECEIPT


def contract(case,fixture):
    rec=json.loads(RECEIPT.read_text());c=rec['contracts'][case];f=json.loads(w.NIA_RECEIPT.read_text()) if fixture=='nia1080' else rec['fixtures'][fixture]
    h,width=c['height'],c['width'];assert f['shape']==[11,h,width]
    assert w.sha(f['file'])==f['sha256'] and w.sha(c['whole']['file'])==c['whole']['sha256']
    for row in c['pieces']:
        assert w.sha(w.DEST/'models'/row['source_name'])==row['source_sha256'] and w.sha(w.DEST/'models'/row['run_name'])==row['run_sha256']
    return c,f


def whole_outputs(c,data):
    h,width=c['height'],c['width'];model=s.promote(onnx.load(c['whole']['file']));last=len(c['reduce'])-1
    f=next(n for n in model.graph.node if n.op_type=='Add' and f'/block{last}/Split_output_0' in n.input)
    m=next(n for n in model.graph.node if n.op_type=='Sigmoid')
    for node,shape in ((f,(1,4,h,width)),(m,(1,1,h,width))):model.graph.output.append(onnx.helper.make_tensor_value_info(node.output[0],onnx.TensorProto.FLOAT,shape))
    sess=w.session(model);names=[o.name for o in sess.get_outputs()];values=dict(zip(names,sess.run(None,{sess.get_inputs()[0].name:data[None]})))
    image,flow,mask=values['output'][0],values[f.output[0]][0],values[m.output[0]][0]
    del values,sess,model;gc.collect();return image,flow,mask,{'flow_tensor':f.output[0],'mask_tensor':m.output[0]}


def field_metrics(flow,mask,ref_flow,ref_mask):
    assert flow.shape==ref_flow.shape and mask.shape==ref_mask.shape
    delta=flow-ref_flow;endpoints=[]
    for i in (0,2):
        epe=np.sqrt(delta[i]**2+delta[i+1]**2)
        endpoints.append({'mean_px':float(epe.mean()),'rms_px':float(np.sqrt(np.mean(epe**2))),'p99_px':float(np.quantile(epe,.99)),'max_px':float(epe.max())})
    return {'flow':s.metric(flow,ref_flow),'mask':s.metric(mask,ref_mask),'flow_endpoint_error_px':endpoints,
            'flow_range':[float(flow.min()),float(flow.max())],'mask_range':[float(mask.min()),float(mask.max())],
            'finite_and_mask_in_unit':bool(np.isfinite(flow).all() and np.isfinite(mask).all() and mask.min()>=0 and mask.max()<=1)}


def normalized_image(data,flow,mask):
    q=s.rounder(True);a=s.warp(data[:3],flow[:2],q,data);b=s.warp(data[3:6],flow[2:],q,data)
    return q(q(a*mask)+q(b*q(1-mask)))


def physical_warp(data,flow,mask,top,ch,width,scale=1,store_half=False):
    """Independent stock warp_blend_at: t=.5, at_instant=true, no pan/poses, physical coordinates.

    The optional 2x uses deterministic nearest endpoints (NOT SPAN) to exercise only the consumer
    coordinate scale and motion area. The real image pixels after SPAN remain a later contract.
    """
    a=data[:3,top:top+ch,:width];b=data[3:6,top:top+ch,:width];f=flow[:,top:top+ch,:width];m=mask[:,top:top+ch,:width]
    if scale==2:
        a=np.repeat(np.repeat(a,2,axis=1),2,axis=2);b=np.repeat(np.repeat(b,2,axis=1),2,axis=2)
    oh,ow=ch*scale,width*scale;out=np.empty((3,oh,ow),np.float32)
    # Stripe the 4K consumer to bound peak working memory. Sampling remains global and clamped.
    xx=np.arange(ow,dtype=np.float32)[None,:];q=s.rounder(store_half)
    for begin in range(0,oh,128):
        yy=np.arange(begin,min(oh,begin+128),dtype=np.float32)[:,None]
        gx=np.broadcast_to(xx,(yy.shape[0],ow));gy=np.broadcast_to(yy,gx.shape)
        u=(gx+np.float32(.5))/np.float32(scale)-np.float32(.5);v=(gy+np.float32(.5))/np.float32(scale)-np.float32(.5)
        flow_at=s.bilinear(f,v,u);weight=s.bilinear(m,v,u)
        aw=s.bilinear(a,gy+np.float32(scale)*flow_at[1],gx+np.float32(scale)*flow_at[0]);bw=s.bilinear(b,gy+np.float32(scale)*flow_at[3],gx+np.float32(scale)*flow_at[2])
        out[:,begin:begin+yy.shape[0]]=q(aw*weight+bw*(np.float32(1)-weight))
    return out


def psnr55(m):return m['finite'] and (m['rmse']==0 or (m['db_unit'] is not None and m['db_unit']>=55.))


def oracle(case,fixture,b2_fp32=False):
    assert not b2_fp32 or (case=='425-1080' and fixture=='stress1080')
    REPORT.mkdir(exist_ok=True);out=REPORT/f'cpu-{case}-{fixture}{"-b2-fp32" if b2_fp32 else ""}-v1.json';assert not out.exists()
    c,f=contract(case,fixture);h,width=c['height'],c['width'];top,ch,cw=f['crop'];data=np.fromfile(f['file'],'<f2').astype(np.float32).reshape(11,h,width)
    s.H,s.W=h,width;s.GY,s.GX=np.mgrid[:h,:width].astype(np.float32);r=tuple(c['reduce'])
    image_ref,flow_ref,mask_ref,names=whole_outputs(c,data);print(case,fixture,'whole fields ready',flush=True)
    past=[];e=None
    for j,row in enumerate(c['pieces']):
        mod=s.promote(onnx.load(w.DEST/'models'/row['run_name']));shape=(1,4,h,width) if j==0 else (1,52,h//r[j-1]//2,width//r[j-1]//2);s.shape_output(mod,shape);sess=w.session(mod)
        if j==0:e=np.concatenate([s.run(sess,data[3*k:3*k+3][None])[0] for k in range(2)])
        else:
            k=j-1;q=s.rounder(k>=(3 if b2_fp32 else 2));x=s.glue(data,e,past,r,k,q,data);y=q(s.run(sess,x[None])[0]);past.append(y)
        del sess,mod;gc.collect()
    im,flow,mask=s.finish(data,x,past[-1],s.rounder(True),data);im2=normalized_image(data,flow,mask);assert np.array_equal(im,im2)
    fields=field_metrics(flow,mask,flow_ref,mask_ref)
    norm={'whole':s.metric(im,image_ref),'crop':s.metric(im[:,top:top+ch],image_ref[:,top:top+ch])}
    consumers={}
    for scale in (1,2):
        reference=physical_warp(data,flow_ref,mask_ref,top,ch,cw,scale,False)
        mixed=physical_warp(data,flow,mask,top,ch,cw,scale,True)
        consumers[str(scale)]={'rgb_vs_whole_fields':s.metric(mixed,reference)}
        if scale==1:
            consumers[str(scale)]['physical_vs_onnx_whole_geometry']=s.metric(reference,image_ref[:,top:top+ch])
            if fixture=='nia1080':
                assert w.sha(f['B_file'])==f['B_sha256'];b=np.fromfile(f['B_file'],'<f2').astype(np.float32).reshape(3,ch,cw)
                consumers[str(scale)]['diagnostic_vs_B']={'mixed':s.metric(mixed,b),'whole_fields':s.metric(reference,b)};del b
        del reference,mixed;gc.collect();print('physical consumer',scale,consumers[str(scale)]['rgb_vs_whole_fields']['db_unit'],flush=True)
    result={'scope':'CPU exact whole flow/mask, mixed split proxy; separate normalized and physical warp contracts; no GPU or performance',
            'case':case,'fixture':fixture,'prefix_fp32_blocks':3 if b2_fp32 else 2,'whole_tensors':names,'source_manifest_sha256':c['manifest_sha256'],'fixture_sha256':f['sha256'],
            'fields_vs_whole':fields,'normalized_rgb_vs_onnx_whole':norm,'physical_consumers':consumers,
            'admitted_rgb55_proxy':fields['finite_and_mask_in_unit'] and all(psnr55(m) for m in norm.values()) and all(psnr55(row['rgb_vs_whole_fields']) for row in consumers.values()),
            'note':'Role flow px/mask metrics descriptive vs whole; shader-level gate55 must be teacher forced on actual X/Y. Warp physical vs ONNX normalized is a diagnostic of intentional geometry, not an equivalent oracle.'}
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'case':case,'fixture':fixture,'admitted_rgb55_proxy':result['admitted_rgb55_proxy'],'flow':fields['flow'],'mask':fields['mask'],'normal':norm,'physical':consumers}),flush=True)
    return 0 if result['admitted_rgb55_proxy'] else 3


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=('425-1080','422lite-1080'),required=True);p.add_argument('--fixture',choices=('stress1080','nia1080'),required=True);p.add_argument('--b2-fp32-once',action='store_true');a=p.parse_args();sys.exit(oracle(a.case,a.fixture,a.b2_fp32_once))
