"""RIFE 4.25 vs transport cohérent à une vraie image cachée, SPAN d'abord.

RIFE a estimé le mouvement en 1920x1080 (graphe FP32 entier), et le RGB des
deux warps est celui du même SPAN FP32. On vérifie le warp natif contre la
sortie image indépendante du graphe. Pas de GPU ni de claim temps réel.
"""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('validation',HERE/'validation-coherente.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
rec=v.rec;ROOT=v.ROOT;BT709=rec.BT709


def flow_at(f,u,w):return np.array([rec.bilinear(f[k],u,w) for k in range(4)])


def mask_at(mask,u,w):return rec.bilinear(mask,u,w)


def warp_poses(flow,mask,previous,u,w,t=.5):
    t0=t;tp=np.full_like(u,t)
    f=flow_at(flow,u,w)
    for _ in range(2):
        s=flow_at(flow,u-(1-tp)*f[0]-tp*f[2],w-(1-tp)*f[1]-tp*f[3]);dx=s[2]-s[0];dy=s[3]-s[1]
        before=np.zeros_like(tp)
        if previous is not None:
            ax=u-tp*dx;ay=w-tp*dy;qx=ax;qy=ay
            for _ in range(2):
                p=flow_at(previous,qx,qy);qx=ax-p[2];qy=ay-p[3]
            p=flow_at(previous,qx,qy);before=np.hypot(p[2]-p[0],p[3]-p[1])
        now=np.hypot(dx,dy);r=(before+.01)/(before+now+.02)
        tp=np.clip(np.where(t0<.5,2*t0*r,1-2*(1-t0)*r),.001,.999)
    u2=u-(1-tp)*f[0]-tp*f[2];w2=w-(1-tp)*f[1]-tp*f[3];s=flow_at(flow,u2,w2);dx=s[2]-s[0];dy=s[3]-s[1]
    mm=np.clip(mask_at(mask,u2,w2),1e-4,1-1e-4);z=np.log(mm/(1-mm))+2.591*np.log((1-tp)/tp);weight=1/(1+np.exp(-z))
    return np.array([-tp*dx,-tp*dy,(1-tp)*dx,(1-tp)*dy]),weight,tp


def blend(a,b,x,y,flow,weight,scale):
    va=rec.sample(a,(x+scale*flow[0],y+scale*flow[1]));vb=rec.sample(b,(x+scale*flow[2],y+scale*flow[3]))
    return va*weight[:,:,None]+vb*(1-weight)[:,:,None]


def native_parity(a,b,x,y,flow,mask,oracle):
    wa=np.stack([rec.bilinear(a[:,:,k],x+flow[0],y+flow[1]) for k in range(3)],axis=-1)
    wb=np.stack([rec.bilinear(b[:,:,k],x+flow[2],y+flow[3]) for k in range(3)],axis=-1)
    got=wa*mask[:,:,None]+wb*(1-mask)[:,:,None];delta=got-oracle
    return dict(mae=float(abs(delta).mean()),max=float(abs(delta).max()),rms=float(np.sqrt(np.mean(delta*delta))))


def main():
    data=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t');ms=[v.affine([r[f'm{k}'] for k in range(6)]) for r in data]
    validation2='--validation2' in sys.argv;validation='--validation' in sys.argv or validation2
    starts=[90,92,94,96,98,100] if validation2 else [70,72,74,76,78,80] if validation else [33,35,37,39,41]
    frames={i:np.load(ROOT/f'f{i}-span.npy')*255 for i in range(starts[0],starts[-1]+3)}
    raw=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3));offset=(0,1408)
    y,x=np.mgrid[1710:2010,180:630];u=(x+.5)/2-.5;w=(y+.5)/2-.5-704;lx,ly=x,y-1408;P=np.stack([x.ravel()+.5,y.ravel()+.5])
    out=[];patches=[];previous=np.load(ROOT/f'rife-{starts[0]-2}-{starts[0]}.npz')['flow'] if validation else None
    for start in starts:
        end=start+2;i=start+1;values=np.load(ROOT/f'rife-{start}-{end}.npz');flow=values['flow'];mask=values['mask'];truth=frames[i][ly,lx]
        # Vérification convention onnx dans un rectangle natif éloigné des bords du crop.
        cy,cx=np.mgrid[850-704:1000-704,90:315]
        aa=np.asarray(raw[start,704:1080,:512],float)/255;bb=np.asarray(raw[end,704:1080,:512],float)/255
        parity=native_parity(aa,bb,cx,cy,flow[:,cy,cx],mask[cy,cx],values['image'][cy,cx])
        f=flow_at(flow,u,w);m=mask_at(mask,u,w);plain=blend(frames[start],frames[end],lx,ly,f,m,2)
        fp,mp,tp=warp_poses(flow,mask,previous,u,w);poses=blend(frames[start],frames[end],lx,ly,fp,mp,2)
        qa=v.coords(v.inv(ms[i-1]),P,x.shape,offset);qb=v.coords(ms[i],P,x.shape,offset);ga,gb=rec.sample(frames[start],qa),rec.sample(frames[end],qb)
        geom=(ga+gb)*.5;geom_mask=ga*m[:,:,None]+gb*(1-m[:,:,None])
        routes={'RIFE':plain,'RIFE_poses':poses,'G':geom,'G_masque_RIFE':geom_mask}
        recs={k:v.metrics(value,truth) for k,value in routes.items()}
        out.append(dict(frame=i,parity=parity,pose_tp_median=float(np.median(tp)),motion_dx_median=float(np.median(f[2]-f[0])),metrics=recs))
        for row in range(1710//64+1,2010//64):
            for col in range(180//64+1,630//64):
                rr=slice(row*64-1710,(row+1)*64-1710);cc=slice(col*64-180,(col+1)*64-180);q=truth[rr,cc]
                patches.append(dict(frame=i,row=row,col=col,**{k:v.metrics(value[rr,cc],q) for k,value in routes.items()}))
        previous=flow
    summary={k:v.summary([s['metrics'][k] for s in out]) for k in out[0]['metrics']}
    verdict={'patches':len(patches),'G_better_both':sum(p['G']['mean_RGB']<min(p['RIFE']['mean_RGB'],p['RIFE_poses']['mean_RGB']) for p in patches),
       'G_half_both':sum(p['G']['mean_RGB']<=.5*min(p['RIFE']['mean_RGB'],p['RIFE_poses']['mean_RGB']) for p in patches),
       'G_abs_4_12':sum(p['G']['pass_RGB'] for p in patches)}
    def gate(p):
        return p['G']['mean_RGB']<=.5*min(p['RIFE']['mean_RGB'],p['RIFE_poses']['mean_RGB']) and p['G']['p95_RGB']<=min(p['RIFE']['p95_RGB'],p['RIFE_poses']['p95_RGB'])
    groups={}
    for p in patches:groups.setdefault((p['row'],p['col']),[]).append(gate(p))
    verdict.update({'relative_gate_pairs':sum(gate(p) for p in patches),'positions_last3':sum(all(x[-3:]) for x in groups.values()),
                    'positions_all':sum(all(x) for x in groups.values()),'positions_total':len(groups)})
    result={'summary':summary,'verdict':verdict,'frames':out,'patches':patches}
    (ROOT/('rife-holdout-validation2.json' if validation2 else 'rife-holdout-validation.json' if validation else 'rife-holdout.json')).write_text(json.dumps(result,indent=2)+'\n')
    for k,s in summary.items():print(k,'mean',s['mean_RGB']['median'],'p95',s['p95_RGB']['median'],'corr',s['corr_Y']['median'],'pass',s['pass_RGB']['max'])
    print('verdict',verdict)
    for s in out:print('frame',s['frame'],'parity',s['parity'],'pose tp',s['pose_tp_median'],'flow dx',s['motion_dx_median'],[(k,round(a['mean_RGB'],2)) for k,a in s['metrics'].items()])


if __name__=='__main__':main()
