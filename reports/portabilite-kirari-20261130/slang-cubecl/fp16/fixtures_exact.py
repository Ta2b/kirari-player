#!/usr/bin/env python3
"""Fixtures dyadiques d'exactitude coopmat : même somme exacte en f32 et f16 à ces amplitudes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def generate(root,width,height,channels):
    if channels not in (16,48,64) or min(width,height)<1 or width*height>4096:
        raise ValueError("petite fixture exacte seulement")
    root.mkdir(parents=True,exist_ok=False)
    rng=np.random.Generator(np.random.PCG64(0x9214F00D))
    # Produits entiers |x*w|≤2, facteur 1/256. Même le pire chemin partiel de K=576
    # reste en |numérateur|≤1152 < 2048 : chaque somme partielle est exactement f16,
    # indépendamment de l'ordre, sans saturation/subnormal. Biais ajouté ensuite en f32.
    x=rng.integers(-2,3,(height,width,channels),dtype=np.int64)
    w=rng.integers(-1,2,(channels,3,3,channels),dtype=np.int64) # OHWI
    b=rng.integers(-7,8,(channels,),dtype=np.int64)
    (x/8).astype("<f2").tofile(root/"x.f16")
    (w/32).astype("<f2").tofile(root/"weights.f16")
    (b/128).astype("<f4").tofile(root/"bias.f32")
    padded=np.pad(x,((1,1),(1,1),(0,0)))
    sums=np.zeros_like(x)
    for ky in range(3):
        for kx in range(3):
            sums += padded[ky:ky+height,kx:kx+width] @ w[:,ky,kx,:].T
    assert np.max(np.abs(sums))<=2*9*channels
    # Oracle indépendant exact des sommes : calcul en entier, puis division dyadique.
    z=(sums+2*b)/256
    span=np.maximum(z,0).astype("<f2")
    span.tofile(root/"span.ref.f16")
    rounded=z.astype("<f2")
    rife=np.where(rounded<0, rounded.astype(np.float32)*np.float32(.2),rounded).astype("<f2")
    rife.tofile(root/"rife.ref.f16")
    files={p.name:sha(p) for p in sorted(root.iterdir())}
    meta={"shape_hwc":[height,width,channels],"weights":"OHWI", "gate":"bit identical f16 codes",
          "partial_integer_abs_bound":2*9*channels,"product_scale":"1/256","sha256":files}
    (root/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta


def verify(root,out,kind):
    meta=json.loads((root/"manifest.json").read_text())
    for name,ref in meta["sha256"].items():
        if sha(root/name)!=ref: raise ValueError(f"fixture modifiée: {name}")
    a=np.fromfile(out,dtype="<u2")
    b=np.fromfile(root/f"{kind}.ref.f16",dtype="<u2")
    if a.shape!=b.shape: raise ValueError("taille sortie incorrecte")
    bad=int(np.count_nonzero(a!=b))
    return {"pass":bad==0,"bad_codes":bad,"count":len(a),"output_sha256":sha(out)}


def audit(root):
    meta=json.loads((root/"manifest.json").read_text())
    h,w,c=meta["shape_hwc"]
    for n,digest in meta["sha256"].items(): assert sha(root/n)==digest
    x=np.fromfile(root/"x.f16",dtype="<f2").reshape(h,w,c)
    weights=np.fromfile(root/"weights.f16",dtype="<f2").reshape(c,3,3,c)
    b=np.fromfile(root/"bias.f32",dtype="<f4")
    refs={k:np.fromfile(root/f"{k}.ref.f16",dtype="<u2").reshape(h,w,c) for k in ("span","rife")}
    n=0
    for y,xx in {(0,0),(h-1,w-1),(h//2,w//2)}:
        for co in (0,c//2,c-1):
            terms=[float(x[y+ky-1,xx+kx-1,ci])*float(weights[co,ky,kx,ci])
                   for ky in range(3) for kx in range(3) for ci in range(c)
                   if 0<=y+ky-1<h and 0<=xx+kx-1<w]
            z=math.fsum([*terms,float(b[co])])
            span=np.float16(max(0.,z));rife=np.float16(z)
            if rife<0:rife=np.float16(np.float32(rife)*np.float32(.2))
            assert span.view(np.uint16)==refs["span"][y,xx,co]
            assert rife.view(np.uint16)==refs["rife"][y,xx,co]
            n+=2
    return {"pass":True,"scalar_oracle_crosschecked_codes":n}


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    gen=sub.add_parser("generate");gen.add_argument("root",type=Path);gen.add_argument("width",type=int);gen.add_argument("height",type=int);gen.add_argument("channels",type=int)
    chk=sub.add_parser("verify");chk.add_argument("root",type=Path);chk.add_argument("output",type=Path);chk.add_argument("kind",choices=("rife","span"))
    ad=sub.add_parser("audit");ad.add_argument("root",type=Path)
    args=p.parse_args()
    if args.mode=="generate":result=generate(args.root,args.width,args.height,args.channels)
    elif args.mode=="verify":result=verify(args.root,args.output,args.kind)
    else:result=audit(args.root)
    print(json.dumps(result,indent=2))
    if args.mode=="verify" and not result["pass"]: raise SystemExit(1)


if __name__=="__main__":main()
