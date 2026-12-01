"""Oracle CPU vertical F(2,3) C64 : classes périodiques exhaustives, formes 13×17 et 540×960."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

job=Path(__file__).resolve().parent;root=job.parents[4]
SOURCE=root/'build/chantier-nvidia/upgrade-11.5-20261130/cert-exact-stage/stage/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
SOURCE_SHA='b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c'
NODE='/block_3/c1_r/eval_conv/Conv'
G=np.array([[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]],dtype=np.float64)
shapes={'odd':(17,13),'real':(960,540)}
C=64


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')


def inputs(kind):
    rng=np.random.Generator(np.random.PCG64(20261130))
    if kind=='dyadic':
        x=(rng.integers(-2,3,(14,17,C))/8).astype('<f2')
        w=(rng.integers(-1,2,(C,3,3,C))/32).astype('<f2')
        b=(rng.integers(-7,8,C)/128).astype('<f4')
        identity={'kind':'synthetic integer dyadic','source_sha256':None}
    else:
        import onnx
        from onnx import numpy_helper
        assert sha(SOURCE)==SOURCE_SHA
        model=onnx.load(SOURCE);node=next(n for n in model.graph.node if n.name==NODE)
        init={i.name:numpy_helper.to_array(i) for i in model.graph.initializer}
        raw=init[node.input[1]];bias=init[node.input[2]]
        assert raw.shape==(C,C,3,3) and raw.dtype==np.float16 and bias.shape==(C,)
        assert digest(raw)=='9a6ab10e1dd321bf2b2cbfe375ce7ee2a9d96a90501478c8dcb0e87be5ec0efd'
        assert digest(bias)=='5adb796c6867c7b2728c344155bff45f320ec8223c89cff4c0eb8854274eae73'
        x=rng.uniform(-1,1,(14,17,C)).astype('<f2');w=np.ascontiguousarray(raw.transpose(0,2,3,1));b=bias.astype('<f4')
        identity={'kind':'stock B3 C1 weights + synthetic periodic half activations','source_sha256':SOURCE_SHA,'node':NODE,
                  'stock_weight_sha256':digest(raw),'stock_bias_sha256':digest(bias)}
    return x,w,b,identity


def key_map(keys):
    uniq=list(dict.fromkeys(keys));return uniq,np.array([uniq.index(k) for k in keys],dtype=np.int64)


def patches(tile,w,h):
    # Clé exacte des quatre rangées d'une PAIRE (phase fixe) et des trois colonnes (padding zéro).
    ph,pw,_=tile.shape
    rr,rmap=key_map([tuple((2*p+i-1)%ph if 0<=2*p+i-1<h else -1 for i in range(4)) for p in range((h+1)//2)])
    xx,xmap=key_map([tuple((x+i-1)%pw if 0<=x+i-1<w else -1 for i in range(3)) for x in range(w)])
    d=np.zeros((len(rr),len(xx),4,3,C),dtype='<f2')
    for a,r in enumerate(rr):
        for b,c in enumerate(xx):
            for yy,y in enumerate(r):
                for xx_,x in enumerate(c):
                    if y>=0 and x>=0:d[a,b,yy,xx_]=tile[y,x]
    count=np.zeros((len(rr),2),dtype=np.int64)
    for y in range(h):count[rmap[y//2],y%2]+=1
    counts=count[:,:,None,None]*np.bincount(xmap,minlength=len(xx))[None,None,:,None]
    assert int(counts.sum())==h*w
    return d,rmap,xmap,counts


def conv(d,w,dtype):
    d=d.astype(dtype);w=w.astype(dtype);out=np.zeros((d.shape[0],2,d.shape[1],C),dtype=dtype)
    for dy in (0,1):
        for ky in range(3):
            for kx in range(3):out[:,dy]+=d[:,:,dy+ky,kx]@w[:,ky,kx].T
    return out


def pack_u(w):
    # G vertical calculé en FP64 à partir des poids FP16 d'origine, puis arrondit une fois à FP16.
    u=np.einsum('py,oyxi->xpio',G,w.astype(np.float64))
    # [kx,point,ci,co], vérification indépendante des quatre formules.
    manual=np.stack((w[:,0].astype(np.float64),.5*(w[:,0].astype(np.float64)+w[:,1]+w[:,2]),
                     .5*(w[:,0].astype(np.float64)-w[:,1]+w[:,2]),w[:,2].astype(np.float64)),axis=0)
    assert np.array_equal(u,manual.transpose(2,0,3,1))
    return np.ascontiguousarray(u.astype('<f2')),u


def input_transform(d,dtype,half):
    a=d.astype(dtype)
    v=np.stack((a[:,:,0]-a[:,:,2],a[:,:,1]+a[:,:,2],a[:,:,2]-a[:,:,1],a[:,:,1]-a[:,:,3]),axis=3)
    # [rclass,xclass,kx,point,ci]
    return v.astype('<f2').astype(dtype) if half else v


def product(v,u,dtype):
    v=v.astype(dtype);u=u.astype(dtype);m=np.zeros((v.shape[0],v.shape[1],4,C),dtype=dtype)
    # Même ordre entre paquets KC16/kx que le shader, indépendamment de l'ordre des MMA du pilote.
    for c in range(0,C,16):
        for kx in range(3):
            for p in range(4):m[:,:,p]+=v[:,:,kx,p,c:c+16]@u[kx,p,c:c+16,:]
    return m


def combine(m):
    return np.stack(((m[:,:,0]+m[:,:,1])+m[:,:,2],(m[:,:,1]-m[:,:,2])-m[:,:,3]),axis=1)


def epi(z,b):return np.clip(np.maximum(z+b.astype(z.dtype),0),0,65504)


def weighted(d,counts):
    vals=np.abs(d.astype(np.float64)).ravel();wt=np.broadcast_to(counts,d.shape).ravel();ok=wt>0;vals,wt=vals[ok],wt[ok]
    sort=np.argsort(vals);vals=vals[sort];wt=wt[sort];cum=np.cumsum(wt);n=int(cum[-1]);rms=float(np.sqrt(np.sum(vals*vals*wt)/n))
    return {'n':n,'max_abs':float(vals[-1]),'rms':rms,'p99_abs':float(vals[np.searchsorted(cum,math.ceil(.99*n))]),
            'nonzero':int(np.sum(wt[vals!=0]))}


def expand(a,rmap,xmap,h):
    y=np.arange(h);return np.ascontiguousarray(a[rmap[y//2,None],y[:,None]%2,xmap[None,:]])


def compute(w,h,kind):
    tile,weights,bias,id=inputs(kind);d,rmap,xmap,count=patches(tile,w,h);uh,u=pack_u(weights)
    direct64=epi(conv(d,weights,np.float64),bias)
    v=input_transform(d,np.float64,False);ideal=epi(combine(product(v,u,np.float64)),bias)
    # Tout en exact dyadique FP64 sur ces valeurs. Tolérance symbolique uniquement pour ordre BLAS.
    assert np.max(np.abs(ideal-direct64))<=1e-11
    direct32=epi(conv(d,weights,np.float32),bias);vh=input_transform(d,np.float32,True)
    vertical32=epi(combine(product(vh,uh,np.float32)),bias)
    vertical64_round=epi(combine(product(vh.astype(np.float64),uh,np.float64)),bias)
    direct16=direct32.astype('<f2');vertical16=vertical32.astype('<f2')
    if kind=='dyadic':
        assert np.array_equal(direct64,direct32) and np.array_equal(direct32,vertical32)
        assert np.array_equal(direct16.view('<u2'),vertical16.view('<u2'))
    # Borne de diagnostic de conformité FP32 à ordre variable sur produits exacts de deux half.
    # gamma_n majorant l'accumulation et marge de deux ULP de stockage; pas une porte vidéo.
    absdirect=conv(np.abs(d.astype(np.float64)),np.abs(weights.astype(np.float64)),np.float64)
    mabs=product(np.abs(vh.astype(np.float64)),np.abs(uh.astype(np.float64)),np.float64)
    absvert=np.stack((mabs[:,:,0]+mabs[:,:,1]+mabs[:,:,2],mabs[:,:,1]+mabs[:,:,2]+mabs[:,:,3]),axis=1)
    def bound(ref,terms,n):
        g=n*2**-24/(1-n*2**-24);ulp=np.nextafter(ref,np.float16(np.inf)).astype(np.float64)-ref.astype(np.float64)
        return 2*g*(terms+np.abs(bias)+np.abs(ref.astype(np.float64)))+2*ulp
    bounds={'direct':bound(direct16,absdirect,576+8),'vertical':bound(vertical16,absvert,192+8)}
    # Audit de positions physiques (pas de classe) et produit scalaire haute précision indépendant.
    ph,pw,_=tile.shape
    for y,x in {(0,0),(0,w-1),(h-1,0),(h-1,w-1),(h//2,w//2),(min(1,h-1),min(7,w-1))}:
        for co in (0,15,16,31,32,63):
            terms=[float(tile[(y+ky-1)%ph,(x+kx-1)%pw,ci])*float(weights[co,ky,kx,ci])
                   for ky in range(3) for kx in range(3) if 0<=y+ky-1<h and 0<=x+kx-1<w for ci in range(C)]
            q=min(65504,max(0,math.fsum(terms)+float(bias[co])))
            assert abs(q-direct64[rmap[y//2],y%2,xmap[x],co])<=1e-11
    metrics={'shape':[h,w,C],'kind':kind,'identity':id,'class_counts':[int(d.shape[0]),int(d.shape[1])],
             'identity_fp64':weighted(ideal-direct64,count),'direct_fp32_vs_fp64':weighted(direct32-direct64,count),
             'rounded_transform_fp64_vs_direct_fp64':weighted(vertical64_round-direct64,count),
             'vertical_fp32_vs_rounded_transform_fp64':weighted(vertical32-vertical64_round,count),
             'vertical_fp16_vs_direct_fp16':weighted(vertical16.astype(np.float32)-direct16.astype(np.float32),count),
             'transformed_weights_sha256':digest(uh),'gate':('bit exact both' if kind=='dyadic' else 'numeric conformance envelope; not video quality'),
             'exact_cpu_contract':kind=='dyadic','bounds_max':{k:float(v.max()) for k,v in bounds.items()}}
    return tile,weights,bias,uh,rmap,xmap,direct16,vertical16,bounds,metrics


def fixture(folder,w,h,kind):
    tile,weights,bias,uh,rmap,xmap,direct,vertical,_,metrics=compute(w,h,kind);folder.mkdir()
    tile[np.arange(h)[:,None]%tile.shape[0],np.arange(w)[None,:]%tile.shape[1]].astype('<f2').tofile(folder/'x.f16')
    np.ascontiguousarray(weights.transpose(1,2,3,0)).tofile(folder/'packed-direct.f16');uh.tofile(folder/'packed-vertical.f16');bias.tofile(folder/'bias.f32')
    expand(direct,rmap,xmap,h).tofile(folder/'direct.ref.f16');expand(vertical,rmap,xmap,h).tofile(folder/'vertical.ref.f16')
    metrics['sha256']={p.name:sha(p) for p in folder.iterdir()};dump(folder/'manifest.json',metrics);return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--out',type=Path)
    p.add_argument('--shape',choices=shapes,default='odd');p.add_argument('--kind',choices=('dyadic','actual'),default='dyadic');a=p.parse_args()
    if a.self_test:
        records=[]
        for name,(w,h) in shapes.items():
            for kind in ('dyadic','actual'):
                *_,m=compute(w,h,kind);records.append(m);print(name,kind,m['identity_fp64']['max_abs'],m['vertical_fp16_vs_direct_fp16'],flush=True)
        if a.out:dump(a.out,{'scope':'CPU, classes couvrant tous pixels, aucun GPU', 'records':records})
    else:
        if not a.out:p.error('--out requis')
        fixture(a.out,*shapes[a.shape],a.kind)
