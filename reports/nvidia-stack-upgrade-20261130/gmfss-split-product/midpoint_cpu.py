#!/usr/bin/env python3
"""Oracle pair/fusion FP32 indépendant et métriques RGB du milieu A,C→B (CPU uniquement)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"tools/bench/qualite"))
PAIR=Path("/tmp/kirari-gmfss-reuse-abba.KKBK3Q/modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62.onnx")
FUSION=Path("/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx")
PAIR_SHA="3a97c5c7739732c7aff4d5813a15cb9d2c75fe49079865d9df88134330cbf479"
FUSION_SHA="76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e"
SRC=(1,3,1080,1920)
OUT=(1,3,1152,1920)
FUSION_SHAPES={"half0":(1,3,576,960),"half1":(1,3,576,960),"time":(1,1,1,1),
               **{f"warped{s}_{i}":(1,c,576>>(i-1),960>>(i-1)) for s in range(2) for i,c in enumerate((67,128,192),1)}}
PAIR_SHAPES={"half0":FUSION_SHAPES["half0"],"half1":FUSION_SHAPES["half1"],
             **{f"{name}{s}_{i}":(1,c,576>>(i-1),960>>(i-1)) for s in range(2) for i,c in enumerate((64,128,192),1)
                for name,c in (("feature" if i==1 else "source",c),("motion",3))}}


def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,obj):
    with path.open("x") as f: json.dump(obj,f,indent=2,allow_nan=False);f.write("\n")


def load(path,shape,dtype):
    assert path.stat().st_size==np.prod(shape)*np.dtype(dtype).itemsize,path
    data=np.fromfile(path,dtype=dtype).reshape(shape)
    assert np.isfinite(data).all(),path
    return data


def triplet(directory,expected_first=None):
    meta=json.loads((directory/"inputs.json").read_text());frames=meta["frames"]
    assert meta["source_sha256"]=="00fc7e6ebbc4c45394b5d57b6937295fa51e68b44b087a75aae2e0be71bd050a"
    assert tuple(meta["shape"])==SRC and meta["dtype"]=="<f2"
    if expected_first is not None: assert meta["first"]==expected_first
    times=[x["pts"] for x in frames]
    assert len(times)==3 and times[0]<times[1]<times[2]
    assert [x["file"] for x in frames]==[f"{c}.f16" for c in "ABC"]
    assert len({x["sha256"] for x in frames})==3
    for row in frames:
        f=directory/row["file"]
        assert sha(f)==row["sha256"]
        a=load(f,SRC,"<f2")
        assert 0<=float(a.min())<float(a.max())<=1
    return {"source":meta["source"],"first":meta["first"],"pts":times,"time_base":meta["stream"]["time_base"],
            "t":(times[1]-times[0])/(times[2]-times[0]),"frames":frames,"sha256":sha(directory/"inputs.json")}


def infer(model,expected_sha,feeds,out,shapes,threads):
    import onnx
    import onnxruntime as ort
    from fp32 import promote
    assert sha(model)==expected_sha
    model_fp32=promote(onnx.load(model));onnx.checker.check_model(model_fp32)
    opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
    opts.enable_cpu_mem_arena=False
    ses=ort.InferenceSession(model_fp32.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    assert ses.get_providers()==["CPUExecutionProvider"]
    names=[x.name for x in ses.get_outputs()]
    assert set(names)==set(shapes)
    start=time.monotonic();values=ses.run(names,feeds);elapsed=time.monotonic()-start
    out.mkdir()
    result={}
    for name,value in zip(names,values,strict=True):
        assert value.dtype==np.float32 and value.shape==shapes[name] and np.isfinite(value).all(),name
        path=out/(name+".f32");value.tofile(path)
        result[name]={"shape":list(value.shape),"sha256":sha(path),"min":float(value.min()),"max":float(value.max())}
    save(out/"oracle.json",{"model_sha256":expected_sha,"outputs":result,"providers":ses.get_providers(),
                           "onnx":onnx.__version__,"onnxruntime":ort.__version__,"seconds":elapsed})


def pair(images,out,threads):
    meta=triplet(images)
    a,c=(load(images/(name+".f16"),SRC,"<f2").astype(np.float32) for name in "AC")
    frames=np.pad(np.concatenate((a,c),axis=1),((0,0),(0,0),(36,36),(0,0)),mode="edge")
    assert frames.shape==(1,6,1152,1920)
    infer(PAIR,PAIR_SHA,{"frames":frames},out,PAIR_SHAPES,threads)
    save(out/"source.json",meta)


def fusion(inputs,out,dtype,threads):
    suffix=".f16" if dtype=="<f2" else ".f32"
    feeds={k:load(inputs/(k+suffix),s,dtype).astype(np.float32) for k,s in FUSION_SHAPES.items()}
    assert 0<float(feeds["time"].item())<1
    infer(FUSION,FUSION_SHA,feeds,out,{"out":OUT},threads)
    save(out/"input.json",{k:{"sha256":sha(inputs/(k+suffix)),"shape":list(s)} for k,s in FUSION_SHAPES.items()})


def metric(reference,image,motion,edge):
    err=np.abs(reference-image).astype(np.float32)
    mse=np.mean(err.astype(np.float64)**2,axis=(1,2));peak=float(err.max())
    channels=[None if v==0 else float(-10*np.log10(v)) for v in mse]
    row={"psnr_rgb_db":channels,"max_abs":peak,"p99_abs":float(np.quantile(err,.99)),
         "motion_mae":float(np.mean(err[:,motion])) if motion.any() else None,
         "edge_mae":float(np.mean(err[:,edge])) if edge.any() else None}
    # SSIM local à fenêtres 8×8 non recouvrantes, RGB, crop complet 1080p (multiple de 8).
    def tiles(img):
        return img.astype(np.float64).reshape(3,135,8,240,8).transpose(0,1,3,2,4).reshape(-1,64)
    x,y=tiles(reference),tiles(image);mx,my=x.mean(1),y.mean(1)
    vx,vy=np.mean((x-mx[:,None])**2,1),np.mean((y-my[:,None])**2,1)
    cov=np.mean((x-mx[:,None])*(y-my[:,None]),1)
    row["ssim_local_8x8_rgb"] = float(np.mean(((2*mx*my+.01**2)*(2*cov+.03**2))/((mx**2+my**2+.01**2)*(vx+vy+.03**2))))
    return row


def compare(images,paths,out):
    from PIL import Image
    meta=triplet(images)
    src={k:load(images/(k+".f16"),SRC,"<f2")[0].astype(np.float32) for k in "ABC"}
    b=src["B"]
    motion=np.max(np.abs(src["A"]-src["C"]),axis=0)>=.05
    luma=(b*np.array([.2126,.7152,.0722],np.float32)[:,None,None]).sum(0)
    edge=np.zeros_like(luma,dtype=bool)
    edge[:,1:] |= np.abs(np.diff(luma,axis=1))>=.05
    edge[1:,:] |= np.abs(np.diff(luma,axis=0))>=.05
    loaded={k:load(path,OUT,"<f2" if path.suffix==".f16" else "<f4")[0,:,36:1116].astype(np.float32) for k,path in paths.items()}
    for k,img in loaded.items(): assert img.min()>=0 and img.max()<=1,k
    rows={k:metric(b,img,motion,edge) for k,img in loaded.items()}
    against_oracle={}
    if "oracle-pair-fusion" in loaded:
        against_oracle={k:metric(loaded["oracle-pair-fusion"],v,motion,edge) for k,v in loaded.items() if k!="oracle-pair-fusion"}
    per_route={f"{route}-gpu-vs-fusion-oracle":metric(loaded[f"{route}-fusion-oracle"],loaded[f"{route}-gpu"],motion,edge)
               for route in ("113","115") if f"{route}-fusion-oracle" in loaded and f"{route}-gpu" in loaded}
    diff=metric(loaded["113-gpu"],loaded["115-gpu"],motion,edge) if {"113-gpu","115-gpu"}<=set(loaded) else None
    out.mkdir()
    for name,img in {**src,**loaded}.items():
        Image.fromarray(np.rint(img.transpose(1,2,0)*255).astype(np.uint8)).save(out/(name+".png"))
    save(out/"metrics.json",{"scope":"B descriptif, pas oracle physique; aucun seuil M3 modifié", "source":meta,
         "motion_fraction":float(motion.mean()),"edge_fraction":float(edge.mean()),"vs_b":rows,"vs_full_fp32":against_oracle,
         "fusion_only":per_route,"113_vs_115":diff,"output_hashes":{k:sha(v) for k,v in paths.items()}})


def pair_diff(old,new,out):
    rows={}
    for name,shape in PAIR_SHAPES.items():
        a,b=(load(path/(name+".f16"),shape,"<f2").astype(np.float32) for path in (old,new))
        error=np.abs(a-b)
        row={"bit_identical":bool(np.array_equal(a,b)),"max_abs":float(error.max()),
             "p99_abs":float(np.quantile(error,.99)),"mae":float(error.mean())}
        if name.startswith("motion"):
            row["role_channels"]={k:{"max_abs":float(e.max()),"p99_abs":float(np.quantile(e,.99)),"mae":float(e.mean())}
                                  for k,e in zip(("flow_x_pixels","flow_y_pixels","metric_z"),error[0],strict=True)}
        rows[name]=row
    save(out,{"scope":"comparaison native11.3 vs native11.5, pas un oracle ni une validation M3","roles":rows})


def peak_visual(images,old,new,oracle,out):
    from PIL import Image,ImageDraw
    b=load(images/"B.f16",SRC,"<f2")[0].astype(np.float32)
    values={k:load(path,OUT,dtype)[0,:,36:1116].astype(np.float32) for k,path,dtype in
            (("11.3",old,"<f2"),("11.5",new,"<f2"),("FP32",oracle,"<f4"))}
    ref=values["FP32"]
    errors={k:np.max(np.abs(v-ref),axis=0) for k,v in values.items() if k!="FP32"}
    rows={}
    out.mkdir()
    for route,err in errors.items():
        y,x=map(int,np.unravel_index(int(err.argmax()),err.shape))
        rows[route]={"peak_xy":[x,y],"max_abs":float(err[y,x]),
                     "pixel_counts":{str(t):int((err>=t).sum()) for t in (1/255,2/255,.01,.02,.05)}}
        # Crops de 96² pixels, même rectangle pour toutes les images, agrandissement nearest sans modifier les valeurs.
        xx,yy=max(0,min(1920-96,x-48)),max(0,min(1080-96,y-48))
        sheet=Image.new("RGB",(4*288,288+22),(20,20,20));draw=ImageDraw.Draw(sheet)
        for i,(name,img) in enumerate({"B source":b,**values}.items()):
            data=np.rint(img[:,yy:yy+96,xx:xx+96].transpose(1,2,0)*255).astype(np.uint8)
            panel=Image.fromarray(data).resize((288,288),Image.Resampling.NEAREST)
            sheet.paste(panel,(i*288,22));draw.text((i*288+6,4),name,fill=(255,255,255))
        sheet.save(out/("peak-"+route+".png"))
        heat=np.rint(np.minimum(err/.05,1.)*255).astype(np.uint8)
        Image.fromarray(heat).save(out/("heat-"+route+".png"))
    save(out/"peaks.json",{"scope":"erreur max RGB par pixel contre oracle complet, pas garde M3", "routes":rows})


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("pair","fusion"):
        s=sub.add_parser(mode);s.add_argument("input",type=Path);s.add_argument("out",type=Path);s.add_argument("--threads",type=int,default=3)
        if mode=="fusion":s.add_argument("--dtype",choices=("<f2","<f4"),required=True)
    s=sub.add_parser("compare");s.add_argument("images",type=Path);s.add_argument("out",type=Path);s.add_argument("files",nargs="+")
    s=sub.add_parser("pair-diff");s.add_argument("old",type=Path);s.add_argument("new",type=Path);s.add_argument("out",type=Path)
    s=sub.add_parser("peak-visual");s.add_argument("images",type=Path);s.add_argument("old",type=Path);s.add_argument("new",type=Path);s.add_argument("oracle",type=Path);s.add_argument("out",type=Path)
    a=p.parse_args()
    if a.mode=="pair":pair(a.input,a.out,a.threads)
    elif a.mode=="fusion":fusion(a.input,a.out,a.dtype,a.threads)
    elif a.mode=="compare":compare(a.images,{line.split("=",1)[0]:Path(line.split("=",1)[1]) for line in a.files},a.out)
    elif a.mode=="pair-diff":pair_diff(a.old,a.new,a.out)
    else:peak_visual(a.images,a.old,a.new,a.oracle,a.out)

if __name__=="__main__":main()
