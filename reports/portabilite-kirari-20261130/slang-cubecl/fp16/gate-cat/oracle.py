"""Référence C3+porte (+ concat du dernier bloc), CPU-only, HWC64 et classes de pixels exactes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

job=Path(__file__).resolve().parent;root=job.parents[4]
SOURCE=root/'build/chantier-nvidia/upgrade-11.5-20261130/cert-exact-stage/stage/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'
SOURCE_SHA='b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c'
C=64;shapes={'odd':(17,13),'real':(960,540)}


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')


def weights(kind):
    rng=np.random.Generator(np.random.PCG64(0x5350414e));identity={'kind':'synthetic dyadic'}
    if kind in ('dyadic','control'):
        w3=(rng.integers(-1,2,(C,3,3,C))/32).astype('<f2');wg=(rng.integers(-1,2,(C,C))/64).astype('<f2');wc=(rng.integers(-1,2,(C,4*C))/64).astype('<f2')
        b3=(rng.integers(-7,8,C)/128).astype('<f4');bg=(rng.integers(-7,8,C)/16).astype('<f4');bc=(rng.integers(-7,8,C)/128).astype('<f4')
        if kind=='control':
            # tanh(FP32) = ±1 ou 0, sortie complètement dyadique même pour cat.
            bg[:]=np.where(np.arange(C)%2,16.,-16.);wg[::3]=0;bg[::3]=0
            identity={'kind':'synthetic exact control (±1/0 tanh)'}
    else:
        import onnx
        from onnx import numpy_helper
        assert sha(SOURCE)==SOURCE_SHA;model=onnx.load(SOURCE);nodes={n.name:n for n in model.graph.node};init={i.name:numpy_helper.to_array(i) for i in model.graph.initializer}
        names=['/block_8/c3_r/eval_conv/Conv','/block_8/att_conv/Conv','/conv_cat/Conv']
        a=[(init[nodes[n].input[1]],init[nodes[n].input[2]]) for n in names]
        assert [x[0].shape for x in a]==[(C,C,3,3),(C,C,1,1),(C,4*C,1,1)] and all(x[0].dtype==np.float16 for x in a)
        concat=list(nodes['/Concat_3'].input)
        assert concat==['/conv_1/conv_1.1/eval_conv/Conv_output_0','/block_8/Mul_output_0','/block_1/Mul_output_0','/block_8/act1/Relu_output_0']
        assert list(nodes['/block_8/Add'].input)==['/block_7/Mul_output_0','/block_8/c3_r/eval_conv/Conv_output_0']
        assert nodes[names[0]].input[0]=='/block_8/act1_1/Relu_output_0' and nodes[names[1]].input[0]==nodes[names[0]].output[0]
        w3=np.ascontiguousarray(a[0][0].transpose(0,2,3,1));wg=np.ascontiguousarray(a[1][0][:,:,0,0]);wc=np.ascontiguousarray(a[2][0][:,:,0,0])
        b3,bg,bc=[x[1].astype('<f4') for x in a]
        identity={'kind':'stock B8 weights + synthetic activations','source_sha256':SOURCE_SHA,'nodes':names,'concat_order':concat,
                  'skip':'/block_7/Mul_output_0','raw_sha256':[{ 'weight':digest(x),'bias':digest(y)} for x,y in a]}
    return w3,wg,wc,b3,bg,bc,identity


def tiles(kind):
    rng=np.random.Generator(np.random.PCG64(0x260B0008));shape=(14,17,C)
    if kind in ('dyadic','control'):
        return {'x':(rng.integers(0,3,shape)/8).astype('<f2'),'skip':(rng.integers(-4,5,shape)/16).astype('<f2'),
                'stem':(rng.integers(-4,5,shape)/16).astype('<f2'),'first':(rng.integers(-4,5,shape)/16).astype('<f2'),
                'relu1':(rng.integers(0,5,shape)/16).astype('<f2')}
    return {name:rng.uniform(0 if name in ('x','relu1') else -1,1,shape).astype('<f2') for name in ('x','skip','stem','first','relu1')}


def keymap(keys):
    distinct=list(dict.fromkeys(keys));return distinct,np.array([distinct.index(k) for k in keys],dtype=np.int64)


def classes(t,w,h):
    ph,pw,_=t['x'].shape
    yy,ymap=keymap([tuple((y+i-1)%ph if 0<=y+i-1<h else -1 for i in range(3)) for y in range(h)])
    xx,xmap=keymap([tuple((x+i-1)%pw if 0<=x+i-1<w else -1 for i in range(3)) for x in range(w)])
    patch=np.zeros((len(yy),len(xx),3,3,C),dtype='<f2');other={name:np.empty((len(yy),len(xx),C),dtype='<f2') for name in t if name!='x'}
    for a,ys in enumerate(yy):
        for b,xs in enumerate(xx):
            for ky,y in enumerate(ys):
                for kx,x in enumerate(xs):
                    if x>=0 and y>=0:patch[a,b,ky,kx]=t['x'][y,x]
            for name in other:other[name][a,b]=t[name][ys[1],xs[1]]
    counts=np.bincount(ymap,minlength=len(yy))[:,None,None]*np.bincount(xmap,minlength=len(xx))[None,:,None]
    assert counts.sum()==w*h
    return patch,other,ymap,xmap,counts


def c3_chunked(p,w,dtype):
    p=p.astype(dtype);w=w.astype(dtype);a=np.zeros((*p.shape[:2],C),dtype=dtype)
    for ci in range(0,C,16):
        for ky in range(3):
            for kx in range(3):a+=p[:,:,ky,kx,ci:ci+16]@w[:,ky,kx,ci:ci+16].T
    return a


def dot_chunked(v,w,dtype):
    v=v.astype(dtype);w=w.astype(dtype);a=np.zeros((*v.shape[:2],w.shape[0]),dtype=dtype)
    for ci in range(0,w.shape[1],16):a+=v[:,:,ci:ci+16]@w[:,ci:ci+16].T
    return a


def h16(z):return np.clip(z,-65504,65504).astype('<f2')
def tanh(z):return np.tanh(np.clip(z,-15,15))


def weight_stats(d,counts):
    v=np.abs(d.astype(np.float64)).ravel();n=np.broadcast_to(counts,d.shape).ravel();i=np.argsort(v);v,n=v[i],n[i];u=np.cumsum(n);total=int(u[-1]);rms=float(np.sqrt(np.sum(v*v*n)/total))
    return {'n':total,'max_abs':float(v[-1]),'rms':rms,'p99_abs':float(v[np.searchsorted(u,math.ceil(.99*total))]),'nonzero':int(np.sum(n[v!=0]))}


def compute(w,h,kind):
    t=tiles(kind);w3,wg,wc,b3,bg,bc,id=weights(kind);d,a,ymap,xmap,counts=classes(t,w,h)
    # Référence indépendante : Conv en un produit dense K=576, puis matérialisation effective C3 FP16.
    vf64=d.astype(np.float64).reshape(*d.shape[:2],-1)@w3.astype(np.float64).reshape(C,-1).T+b3.astype(np.float64)
    vh64=h16(vf64);att64=vh64.astype(np.float64)@wg.astype(np.float64).T+bg.astype(np.float64)
    gate64=h16((vh64.astype(np.float64)+a['skip'].astype(np.float64))*tanh(att64))
    cat64=h16(np.concatenate([a['stem'],gate64,a['first'],a['relu1']],axis=2).astype(np.float64)@wc.astype(np.float64).T+bc.astype(np.float64))
    # Contrat porté, GPU FP32 par CI16, mêmes frontières FP16; pas un modèle d'instruction du pilote.
    vf=c3_chunked(d,w3,np.float32)+b3;assert np.max(np.abs(vf))<65504;vh=h16(vf);att=dot_chunked(vh,wg,np.float32)+bg
    control=tanh(att);gate=h16((vh.astype(np.float32)+a['skip'].astype(np.float32))*control)
    native=h16((vf+a['skip'].astype(np.float32))*control)  # même A in-range, seul résidu diffère.
    cat_in=np.concatenate([a['stem'],gate,a['first'],a['relu1']],axis=2);cat=h16(dot_chunked(cat_in,wc,np.float32)+bc)
    wrong_cat=h16(dot_chunked(np.concatenate([gate,a['stem'],a['first'],a['relu1']],axis=2),wc,np.float32)+bc)
    wrong_skip=h16(vh.astype(np.float32)*control)
    assert np.any(wrong_cat!=cat) and np.any(wrong_skip!=gate)
    assert np.array_equal(h16(dot_chunked(cat_in,wc,np.float32)+bc),cat)
    if kind in ('dyadic','control'):
        assert np.array_equal(vf64,vf) and np.array_equal(vh64,vh) and np.array_equal(vh.astype(np.float32),vf)
        assert np.array_equal(gate,native)
        # Les transcos ne sont pas supposés exacts : la porte GPU dyadique compare au split stock et rapporte CPU.
        if kind=='control':
            signs=np.where(np.arange(C)%3==0,0,np.where(np.arange(C)%2,1,-1)).astype(np.float32)
            assert np.array_equal(control,np.broadcast_to(signs,control.shape))
            assert np.array_equal(gate,h16((vh.astype(np.float32)+a['skip'].astype(np.float32))*signs))
            assert np.array_equal(gate,gate64) and np.array_equal(cat,cat64)
    else:assert np.any(gate!=native)
    # Audit scalaire indépendant de C3 et de l'ordre des 4 sources de cat (positions physiques).
    ph,pw,_=t['x'].shape
    for y,x in {(0,0),(0,w-1),(h-1,0),(h-1,w-1),(h//2,w//2)}:
        yy,xx=ymap[y],xmap[x]
        for co in (0,15,16,31,32,63):
            r=math.fsum(float(t['x'][(y+ky-1)%ph,(x+kx-1)%pw,ci])*float(w3[co,ky,kx,ci]) for ky in range(3) for kx in range(3)
                        if 0<=y+ky-1<h and 0<=x+kx-1<w for ci in range(C))+float(b3[co]);assert abs(r-vf64[yy,xx,co])<1e-11
            z=math.fsum(float(cat_in[yy,xx,ci])*float(wc[co,ci]) for ci in range(4*C))+float(bc[co]);
            q=np.float16(np.clip(z,-65504,65504));assert q==h16(cat_in.astype(np.float64)@wc.astype(np.float64).T+bc.astype(np.float64))[yy,xx,co]
    assert np.isfinite(gate).all() and np.isfinite(cat).all()
    result={'shape':[h,w,C],'identity':id,'kind':kind,'classes':[len(counts),counts.shape[1]],
            'stock_gate_fp32_vs_dense_fp64_store':weight_stats(gate.astype(np.float32)-gate64.astype(np.float32),counts),
            'stock_cat_fp32_vs_dense_fp64_store':weight_stats(cat.astype(np.float32)-cat64.astype(np.float32),counts),
            'native_like_V32_vs_stock_V16':weight_stats(native.astype(np.float32)-gate.astype(np.float32),counts),
            'wrong_cat_order_vs_correct':weight_stats(wrong_cat.astype(np.float32)-cat.astype(np.float32),counts),
            'missing_skip_vs_correct':weight_stats(wrong_skip.astype(np.float32)-gate.astype(np.float32),counts),
            'exact_control_signs':kind=='control',
            'x_sha256':digest(t['x'])}
    return t,(w3,wg,wc,b3,bg,bc),ymap,xmap,gate,native,cat,result


def expand(a,yy,xx):return np.ascontiguousarray(a[yy[:,None],xx[None,:]])


def fixture(folder,w,h,kind):
    tiles,weight,yy,xx,gate,native,cat,result=compute(w,h,kind);folder.mkdir()
    for name,t in tiles.items():np.ascontiguousarray(t[np.arange(h)[:,None]%t.shape[0],np.arange(w)[None,:]%t.shape[1]]).tofile(folder/f'{name}.f16')
    w3,wg,wc,b3,bg,bc=weight;w3p=np.ascontiguousarray(w3.transpose(1,2,3,0));wgp=np.ascontiguousarray(wg.T);wcp=np.ascontiguousarray(wc.T)
    for n,v in [('w3.f16',w3p),('wg.f16',wgp),('wc.f16',wcp),('b3.f32',b3),('bg.f32',bg),('bc.f32',bc)]:v.tofile(folder/n)
    np.concatenate([w3p.ravel(),wgp.ravel(),wcp.ravel()]).tofile(folder/'packed.f16');np.concatenate([b3,bg,bc]).tofile(folder/'bias.f32')
    for n,a in [('gate',gate),('native-like',native),('cat',cat)]:expand(a,yy,xx).tofile(folder/f'{n}.ref.f16')
    result['sha256']={p.name:sha(p) for p in folder.iterdir()};dump(folder/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--out',type=Path)
    p.add_argument('--kind',choices=('control','dyadic','actual'),default='dyadic');p.add_argument('--shape',choices=shapes,default='odd');a=p.parse_args()
    if a.self_test:
        records=[]
        for s,(w,h) in shapes.items():
            for k in ('control','dyadic','actual'):
                *_,m=compute(w,h,k);records.append(m);print(s,k,'native_like',m['native_like_V32_vs_stock_V16'],'gate_cpu',m['stock_gate_fp32_vs_dense_fp64_store'],flush=True)
        if a.out:dump(a.out,{'scope':'CPU only, all physical pixels via classes','records':records})
    else:
        if not a.out:p.error('--out requis')
        fixture(a.out,*shapes[a.shape],a.kind)
