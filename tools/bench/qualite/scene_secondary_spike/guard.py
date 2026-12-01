"""Garde luma du plan secondaire réellement planifié, à t=.5 (avant SPAN, pas une preuve RGB)."""
import argparse
import json
from pathlib import Path
import numpy as np

def bilinear(p, x, y):
    x=np.clip(x,0,p.shape[1]-1);y=np.clip(y,0,p.shape[0]-1)
    ix=x.astype(int);iy=y.astype(int);jx=np.minimum(ix+1,p.shape[1]-1);jy=np.minimum(iy+1,p.shape[0]-1)
    fx=x-ix;fy=y-iy
    return (1-fy)*((1-fx)*p[iy,ix]+fx*p[iy,jx])+fy*((1-fx)*p[jy,ix]+fx*p[jy,jx])

def cubic(p,x,y):
    x=np.clip(x,0,p.shape[1]-1);y=np.clip(y,0,p.shape[0]-1);ix=x.astype(int);iy=y.astype(int)
    def weights(t):
        return [-.5*t+t*t-.5*t*t*t,1-2.5*t*t+1.5*t*t*t,.5*t+2*t*t-1.5*t*t*t,-.5*t*t+.5*t*t*t]
    wx,wy=weights(x-ix),weights(y-iy)
    out=np.zeros(x.shape);lo=np.full(x.shape,np.inf);hi=-lo
    for j in range(4):
        row=np.zeros(x.shape)
        for i in range(4):
            v=p[np.clip(iy-1+j,0,p.shape[0]-1),np.clip(ix-1+i,0,p.shape[1]-1)]
            row+=v*wx[i]
            if i in [1,2] and j in [1,2]:lo=np.minimum(lo,v);hi=np.maximum(hi,v)
        out+=row*wy[j]
    return np.clip(out,lo,hi)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--rgb', type=Path, help='Décodage rgb24 de la même séquence, une image par luma')
    args=parser.parse_args()
    rows=np.atleast_1d(np.genfromtxt(args.clip/'ref.tsv',names=True,delimiter='\t'))
    tasks=(args.clip/'tasks-local.tsv').read_text().splitlines();out=[]
    rgb=None
    if args.rgb:
        w,h,*_=tasks[0].split('\t');rgb=np.memmap(args.rgb,np.uint8,mode='r',shape=(len(tasks)+1,int(h),int(w),3))
    for r in rows:
        if not r['secondary_tiles']:continue
        pair=int(r['pair']);w,h,pa,pb,*_=tasks[pair].split('\t');w,h=int(w),int(h)
        cols,rs=(w+15)//16,(h+15)//16;n=cols*rs
        raw=np.fromfile(args.clip/'masks'/f'{pair:03}.mask',np.uint8)
        mask=raw[2*n:3*n].reshape(rs,cols).astype(float)
        y,x=np.mgrid[:h,:w];weight=np.clip(2*bilinear(mask,(x+.5)/16-.5,(y+.5)/16-.5)-1,0,1)
        choose=weight>0;x=x[choose].astype(float);y=y[choose].astype(float);weight=weight[choose]
        a=np.fromfile(pa,np.uint8).reshape(h,w).astype(float);b=np.fromfile(pb,np.uint8).reshape(h,w).astype(float)
        c=np.array([r[f'm{k}']for k in range(6)]);scale=.5*max(w,h)
        linear=np.array([[1+c[1]/scale,c[2]/scale],[c[4]/scale,1+c[5]/scale]])
        offset=np.array([c[0],c[3]])-(linear-np.eye(2))@np.array([w*.5,h*.5])
        inv=np.linalg.inv(np.eye(2)+.5*(linear-np.eye(2)))
        aa=inv@(np.stack([x+.5,y+.5])-.5*offset[:,None]);bb=linear@aa+offset[:,None]
        ax,ay=aa-.5;bx,by=bb-.5
        va=(ax>=0)&(ay>=0)&(ax<=w-1)&(ay<=h-1);vb=(bx>=0)&(by>=0)&(bx<=w-1)&(by<=h-1)
        both=va&vb;any_source=va|vb
        error=abs(cubic(a,ax,ay)-cubic(b,bx,by));reject=np.clip((error-4)/8,0,1);reject[~both]=0
        valid_weight=weight*any_source;total=valid_weight.sum()
        core=both&(weight>=.5)
        rgb_metrics={}
        if rgb is not None:
            delta=np.stack([cubic(rgb[pair,:,:,channel],ax,ay)-cubic(rgb[pair+1,:,:,channel],bx,by) for channel in range(3)])
            rgb_error=np.max(abs(delta),axis=0)
            rgb_luma=abs(delta[0]*.2126+delta[1]*.7152+delta[2]*.0722)
            rgb_reject=np.clip((rgb_error-4)/8,0,1);rgb_reject[~both]=0
            risk=both&(error<=4)&(rgb_luma<=4)&(rgb_error>=12)
            indices=np.flatnonzero(risk)[:8]
            rgb_metrics={'rgb_guard_refused':float(np.sum(valid_weight*rgb_reject)/total),
                         'isoluma_risk_weight':float(np.sum(valid_weight*risk)/total),
                         'isoluma_samples':[{'x':int(x[i]),'y':int(y[i]),'weight':float(weight[i]),
                                            'dy':float(error[i]),'drgb':float(rgb_error[i])} for i in indices],
                         'rgb_d95':float(np.percentile(rgb_error[core],95)) if core.any() else None}
        out.append(dict(pair=pair,**rgb_metrics,mask_weight=float(total),retained_weight=float(np.sum(valid_weight*(1-reject))),
                        guard_refused=float(np.sum(valid_weight*reject)/total),one_source=float(np.sum(valid_weight*(va^vb))/total),
                        d50=float(np.median(error[core])) if core.any()else None,
                        d95=float(np.percentile(error[core],95)) if core.any()else None))
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(args.clip.name,len(out),'paires',flush=True)
if __name__=='__main__':main()
