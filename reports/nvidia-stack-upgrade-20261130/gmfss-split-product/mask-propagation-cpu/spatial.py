"""CPU-only location/correlation of already computed mask-only RGB interventions."""
import json
from pathlib import Path
import sys
import numpy as np

from probe import HERE,CPU,METRIC,mid,m3,sha,check,dump


def load(rec,dtype,shape):
    p=Path(rec['path']);check(sha(p)==rec['sha256'],'raw changed');return np.fromfile(p,dtype).reshape(shape)


def main():
    pre=json.loads((HERE/'preflight.json').read_text());result=json.loads((HERE/'result-v1/summary.json').read_text());check(result['complete'],'incomplete')
    out={}
    for case,data in result['results'].items():
        ref=load(data['oracle'],'<f4',mid.OUT)[0,:,36:1116];maskref=np.fromfile(CPU/case/pre['cases'][case]['outputs'][METRIC]['file'],'<f4').reshape(m3.OUTPUTS[METRIC])[:,12:14]
        masks={};pixels={};rows={}
        for label,v in data['variants'].items():
            capture=pre['capture'][case][label];mask=load(capture['file'],capture['dtype'],m3.OUTPUTS[METRIC])[:,12:14];masks[label]=mask!=maskref
            if 'rgb_output' in v:
                actual=load(v['rgb_output'],'<f4',mid.OUT)[0,:,36:1116];delta=np.abs(ref-actual);ch,y,x=np.unravel_index(int(delta.argmax()),delta.shape);pixel=delta.max(axis=0)
                rows[label]={'max_location_rgb_ch_y_x':[int(ch),int(y),int(x)],'reference':float(ref[ch,y,x]),'candidate':float(actual[ch,y,x]),
                             'error':float(delta[ch,y,x]),'fraction_pixels_gt_1_255':float(np.mean(pixel>1/255)),
                             'fraction_pixels_gt_01':float(np.mean(pixel>.01))}
                pixels[label]=pixel>1/255
            else:rows[label]={'identity':True};pixels[label]=np.zeros(ref.shape[1:],dtype=bool)
        overlap={}
        for i,a in enumerate(masks):
            for b in list(masks)[i+1:]:
                inter=masks[a]&masks[b];union=masks[a]|masks[b];p_i=pixels[a]&pixels[b];p_u=pixels[a]|pixels[b]
                overlap[a+'|'+b]={'mask_intersection_channels':[int(np.count_nonzero(inter[:,c])) for c in (0,1)],
                    'mask_union_channels':[int(np.count_nonzero(union[:,c])) for c in (0,1)],'rgb_gt_1_255_intersection':int(np.count_nonzero(p_i)),
                    'rgb_gt_1_255_union':int(np.count_nonzero(p_u))}
        out[case]={'rows':rows,'overlap':overlap}
    dump(HERE/'result-v1/spatial.json',{'gpu':False,'scope':'existing raw outputs only, no new infer','cases':out})
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
