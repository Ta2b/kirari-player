"""Oracle indépendant pool/pyramide TFix ; CPU uniquement. Niveau direct, pas récursif."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

job = Path(__file__).resolve().parent
poison = np.uint16(0x7e00)
coeff = np.array([1,4,6,4,1], dtype=np.int64)


def layout(w,h,half):
    # L'hôte est la spécification de production, aucune seconde formule GLSL des offsets.
    vals = [int(v) for v in subprocess.check_output([job/'probe','--layout',str(w),str(h),'half' if half else 'full'],text=True).split()]
    shape, size, pairs = vals[:8],vals[8],vals[9]
    _,_,im,tr,*rest=shape
    cursor=0
    align=lambda n: (n+127)//128*128
    expected=[0]
    if half:cursor+=align(3*w*h)
    expected.append(cursor);cursor+=align(4*w*h)
    pp=0
    for s in (8,4,2):
        expected.append(cursor);n=7*((w+s-1)//s)*((h+s-1)//s);cursor+=align(n);pp+=(n+1)//2
    assert expected==[im,tr,*rest[:3]] and cursor==size and pairs==pp
    return np.array(shape,dtype='<u4'),size


def numerators(c,h,w,seed):
    # Petits dyadiques, bords et signes distincts RGB/traits. Tout le flou FP32 est exact.
    z,y,x=np.indices((c,h,w),dtype=np.int32)
    return (((3*x+5*y+7*z+seed)%23)-11).astype(np.int64)


def blur_integer(v):
    # Forme analytique : convolution 2D entière avec produit de deux binomiaux,
    # indépendante de la succession de lignes du shader. Pas de quantification intermédiaire.
    _,h,w=v.shape
    z=np.pad(v,((0,0),(2,2),(2,2)))
    accum=np.zeros_like(v,dtype=np.int64)
    for j in range(5):
        for i in range(5): accum+=coeff[j]*coeff[i]*z[:,j:j+h,i:i+w]
    return accum


def resize(v,h,w,dtype):
    # Graphe mathématique demi-pixel et clamp du Resize, non clamp du flou.
    def axis(n,m):
        q=np.clip((np.arange(m,dtype=dtype)+dtype(.5))*(dtype(n)/dtype(m))-dtype(.5),0,n-1)
        a=q.astype(np.int64);b=np.minimum(a+1,n-1)
        return a,b,(q-a.astype(dtype))
    y0,y1,wy=axis(v.shape[1],h);x0,x1,wx=axis(v.shape[2],w)
    a=v[:,y0[:,None],x0];b=v[:,y0[:,None],x1];c=v[:,y1[:,None],x0];d=v[:,y1[:,None],x1]
    return ((a*(dtype(1)-wx)+b*wx)*(dtype(1)-wy[:,None])+(c*(dtype(1)-wx)+d*wx)*wy[:,None])


def sample_scalar(v,c,y,x,h,w):
    # Second calcul CPU indépendant : somme séparable et interpolation explicite FP32.
    F=np.float32
    def axis(p,n,m):
        q=F(np.clip(F(F(p+.5)*F(F(n)/F(m)))-F(.5),0,n-1));lo=int(q)
        return lo,min(lo+1,n-1),F(q-F(lo))
    def blur(yy,xx):
        total=F(0)
        for j in range(5):
            row=F(0)
            for i in range(5):
                sy,sx=yy+j-2,xx+i-2
                a=F(v[c,sy,sx])/F(128) if 0<=sy<v.shape[1] and 0<=sx<v.shape[2] else F(0)
                row=F(row+F(F(coeff[i])/F(16)*a))
            total=F(total+F(F(coeff[j])/F(16)*row))
        return total
    a,b,wy=axis(y,v.shape[1],h);i,j,wx=axis(x,v.shape[2],w)
    u=F(F(blur(a,i)*F(F(1)-wx))+F(blur(a,j)*wx));z=F(F(blur(b,i)*F(F(1)-wx))+F(blur(b,j)*wx))
    return np.float16(F(F(u*F(F(1)-wy))+F(z*wy)))


def arrays(w,h,half):
    shape,size=layout(w,h,half); _,_,im,tr,p0,p1,p2,_=map(int,shape)
    traits=numerators(4,h,w,4)
    rgb=numerators(3,h*(2 if half else 1),w*(2 if half else 1),1)
    packed=np.full(size,poison,dtype='<u2')
    raw=np.concatenate([(rgb/32).astype('<f2').ravel(),(traits/32).astype('<f2').ravel()])
    # Échelle de l'image entière 1/128, incluant exactement le pool 2x2 et son stockage f16.
    if half:
        image=rgb.reshape(3,h,2,w,2).sum(axis=(2,4))
        pool=(image/128).astype('<f2')
        assert np.array_equal(pool.astype(np.float64)*128,image)
        packed[im:im+3*h*w]=pool.view('<u2').ravel()
    else:image=4*rgb
    packed[tr:tr+4*h*w]=(traits/32).astype('<f2').view('<u2').ravel()
    values=np.concatenate([image,4*traits]);blur=blur_integer(values);double_differences=0
    for s,off in zip((8,4,2),(p0,p1,p2)):
        lh,lw=(h+s-1)//s,(w+s-1)//s
        # Filtre exact sur ces valeurs ; Resize FP32, arrondi RNE une seule fois en FP16.
        exact=resize(blur.astype(np.float64)/32768,lh,lw,np.float64).astype('<f2')
        typed=resize(blur.astype(np.float32)/np.float32(32768),lh,lw,np.float32).astype('<f2')
        double_differences+=int(np.sum(typed.view('<u2')!=exact.view('<u2')))
        for c in (0,2,3,6):
            for y,x in {(0,0),(lh//2,lw//2),(lh-1,lw-1),(0,lw-1),(lh-1,0)}:
                assert typed[c,y,x].view('<u2')==sample_scalar(values,c,y,x,lh,lw).view('<u2')
        packed[off:off+typed.size]=typed.view('<u2').ravel()
    return shape,raw,packed,double_differences


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(out,w,h,half):
    shape,x,y,delta=arrays(w,h,half);out.mkdir()
    for name,v in [('shape.u32',shape),('input.f16',x),('packed.ref.f16',y)]:v.tofile(out/name)
    manifest={'w':w,'h':h,'half':half,'packed_codes':int(y.size),'poison_padding_codes':int(np.sum(y==poison)),
              'math_fp64_vs_contract_fp32_differing_codes':delta,
              'sha256':{p.name:digest(p) for p in out.iterdir()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path)
    p.add_argument('--w',type=int,default=22);p.add_argument('--h',type=int,default=18)
    p.add_argument('--full',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        for w,h in [(16,16),(22,18),(34,26),(960,540)]:
            for half in [True,False]:
                shape,x,y,delta=arrays(w,h,half)
                assert np.isfinite(x).all()
                print('CPU',w,h,'half' if half else 'full','codes',y.size,'padding',int(np.sum(y==poison)),
                      'FP64_vs_FP32',delta,flush=True)
    else:
        if not a.out: p.error('--out requis')
        write(a.out,a.w,a.h,not a.full)
