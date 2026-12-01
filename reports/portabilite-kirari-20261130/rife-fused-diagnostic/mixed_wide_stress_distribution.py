#!/usr/bin/env python3
"""CPU-only spatial error distribution on an existing wide strict stress capture; no new guard."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx

import mixed_wide_cpu as w
import mixed_wide_stage_build as b
import stage_oracle as s


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=('425-1080','422lite-1080'),required=True);a=p.parse_args()
    root=b.DEST/a.case/'stress1080';report=b.REPORT;capture=report/f'gpu-{a.case}-stress1080-v1.json';out=report/f'stress-{a.case}-distribution-v1.json'
    assert not out.exists();receipt=json.loads(capture.read_text());prep=json.loads(w.RECEIPT.read_text());c=prep['contracts'][a.case];f=prep['fixtures']['stress1080']
    assert receipt['status']=='completed' and w.sha(f['file'])==f['sha256'] and w.sha(c['whole']['file'])==c['whole']['sha256']
    for n,h in receipt['raw_sha256'].items():assert w.sha(root/n)==h
    h,width=c['height'],c['width'];top,ch,cw=f['crop'];data=np.fromfile(root/'input.f16','<f2').astype(np.float32).reshape(11,h,width)
    got=np.fromfile(root/'output.f16','<f2').astype(np.float32).reshape(3,h,width)
    model=s.promote(onnx.load(c['whole']['file']));sess=w.session(model);ref=s.run(sess,data[None])[0]
    err=np.abs(got-ref);assert np.isfinite(err).all()
    def describe(x):
        by_pixel=np.max(x,axis=0)
        return {'elements':x.size,'pixels':by_pixel.size,'elements_p99':float(np.quantile(x,.99)),
                'elements_p99_9':float(np.quantile(x,.999)),'pixels_max_p99':float(np.quantile(by_pixel,.99)),
                'pixels_max_p99_9':float(np.quantile(by_pixel,.999)),
                'elements_gt_0_05':int((x>.05).sum()),'elements_gt_0_1':int((x>.10).sum()),
                'pixels_gt_0_05':int((by_pixel>.05).sum()),'pixels_gt_0_1':int((by_pixel>.10).sum())}
    k,y,x=np.unravel_index(np.argmax(err),err.shape);pixel=np.max(err,axis=0)
    assert abs(float(err[k,y,x])-receipt['output_to_whole']['max_abs'])<1e-8
    y0,y1=max(0,y-4),min(h,y+5);x0,x1=max(0,x-4),min(width,x+5)
    crop_y=y-top;tile_y=crop_y%384 if 0<=crop_y<ch else None;tile_x=x%640
    row=np.arange(h)-top;col=np.arange(width);within=(row>=0)&(row<ch)
    seam_y=within & (np.minimum(np.mod(row,384),384-np.mod(row,384))<=2)
    seam_x=np.minimum(np.mod(col,640),640-np.mod(col,640))<=2
    seams=seam_y[:,None]|seam_x[None,:]
    off=(pixel>.10)
    result={'scope':'descriptive CPU spatial distribution, no new guard or GPU replay','case':a.case,'capture_receipt_sha256':w.sha(capture),
            'whole_distribution':describe(err),'crop_distribution':describe(err[:,top:top+ch]),
            'tile_boundary_pixels_gt_0_1':int((off&seams).sum()),'pixels_gt_0_1_total':int(off.sum()),
            'worst':{'channel':['R','G','B'][k],'padded_yx':[int(y),int(x)],'crop_yx':[int(crop_y),int(x)],
                     'source_tile_yx':[int(tile_y) if tile_y is not None else None,int(tile_x)],'abs_error':float(err[k,y,x]),
                     'gpu_rgb':got[:,y,x].tolist(),'whole_rgb':ref[:,y,x].tolist(),'endpoint_A_rgb':data[:3,y,x].tolist(),'endpoint_C_rgb':data[3:6,y,x].tolist(),
                     'source_endpoint_max_abs_delta':float(np.max(np.abs(data[:3,y,x]-data[3:6,y,x]))),
                     'near_tile_boundary_2px':bool(seams[y,x]),'near_black_padding':bool(y<top+2 or y>=top+ch-2),
                     'patch_9x9_pixel_max_error':pixel[y0:y1,x0:x1].tolist(),
                     'patch_gt_0_05_pixels':int((pixel[y0:y1,x0:x1]>.05).sum()),'patch_gt_0_1_pixels':int((pixel[y0:y1,x0:x1]>.10).sum())}}
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result[k] for k in ('case','whole_distribution','crop_distribution','tile_boundary_pixels_gt_0_1','pixels_gt_0_1_total')}));print(json.dumps({k:v for k,v in result['worst'].items() if k!='patch_9x9_pixel_max_error'}))


if __name__=='__main__':main()
