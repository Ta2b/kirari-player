"""Oracle SPAN FP32 CPU d'un crop aux deux PTS d'une vraie capture, sans GPU."""
from pathlib import Path
import sys
import time
import numpy as np
import onnxruntime as ort

sys.path.insert(0,str(Path.cwd()/'tools/bench/qualite'))
from fp32 import promoted_bytes

MODEL=Path('build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx')
ROOT=Path('/tmp/nia-decor/deux-locaux/span-grillage')
ROOT.mkdir(parents=True,exist_ok=True)
rgb=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
session=ort.InferenceSession(promoted_bytes(MODEL),sess_options=opt,providers=['CPUExecutionProvider'])
print('providers',session.get_providers(),flush=True)


def run(frame,x0=0,x1=512,y0=704,y1=1080):
    a=np.asarray(rgb[frame,y0:y1,x0:x1],np.float32)/255
    data=np.transpose(a,(2,0,1))[None].copy()
    s=time.monotonic();o=session.run(None,{session.get_inputs()[0].name:data})[0];elapsed=time.monotonic()-s
    o=np.transpose(o[0],(1,2,0));print(frame,(x0,x1,y0,y1),o.shape,elapsed,float(o.min()),float(o.max()),flush=True)
    assert o.shape==(2*(y1-y0),2*(x1-x0),3) and np.isfinite(o).all()
    return o


wide='--wide' in sys.argv;frames=[int(value) for value in sys.argv[1:] if value.isdigit()] or [37,38]
for frame in frames:
    path=ROOT/(f'f{frame}-span-wide.npy' if wide else f'f{frame}-span.npy')
    if not path.exists() or len(sys.argv)==1:np.save(path,run(frame,x1=1920 if wide else 512))
if len(sys.argv)==1:
    small=np.load(ROOT/'f37-span.npy');large=run(37,0,640,640,1080)
    # Intérieur x80:400 y840:1040 de la source : loin des bords artificiels du crop, origine des deux alignée.
    a=small[2*(840-704):2*(1040-704),160:800]
    b=large[2*(840-640):2*(1040-640),160:800]
    print('halo max',float(abs(a-b).max()),'rms',float(np.sqrt(np.mean((a-b)**2))),flush=True)
