"""RIFE 4.25 FP32 CPU, image entière, avec sorties flot/masque pour oracle caché.

Entrées espacées de deux images pour que la source du milieu soit indépendante.
On garde la sortie image du graphe pour vérifier la convention du warp natif.
"""
from pathlib import Path
from decimal import Decimal
from fractions import Fraction
import re
import sys
import time
import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0,str(Path.cwd()/'tools/bench/qualite'))
from fp32 import promote

ROOT=Path('/tmp/nia-decor/deux-locaux/span-grillage');ROOT.mkdir(parents=True,exist_ok=True)
MODEL=Path('build/lecteur-zml/src/app/models/rife/rife_v4.25.onnx')
model=promote(onnx.load(MODEL));g=model.graph
flow_name='/Add_7_output_0';mask_name='/Sigmoid_output_0'
assert [n.op_type for n in g.node if flow_name in n.input]==['Reshape']
g.output.extend([onnx.helper.make_tensor_value_info(flow_name,onnx.TensorProto.FLOAT,[1,4,'h','w']),
                 onnx.helper.make_tensor_value_info(mask_name,onnx.TensorProto.FLOAT,[1,1,'h','w'])])
opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
session=ort.InferenceSession(model.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider'])
print('providers',session.get_providers(),flush=True)
rgb=np.memmap('/tmp/nia-decor/masque-fin/nia1920.rgb',np.uint8,mode='r',shape=(145,1080,1920,3))
H,W=1080,1920;PH,PW=1088,1920;TOP=4

def input_of(a,b,t=.5):
    out=np.zeros((1,11,PH,PW),np.float32)
    out[0,0:3,TOP:TOP+H,:]=np.asarray(rgb[a],np.float32).transpose(2,0,1)/255
    out[0,3:6,TOP:TOP+H,:]=np.asarray(rgb[b],np.float32).transpose(2,0,1)/255
    out[:,6]=t;out[:,7]=np.linspace(-1,1,PW,dtype=np.float32)[None,:];out[:,8]=np.linspace(-1,1,PH,dtype=np.float32)[:,None]
    out[:,9]=2/(PW-1);out[:,10]=2/(PH-1)
    return out

starts=[int(x) for x in sys.argv[1:] if x.isdigit()] or [33,35,37,39,41]
adjacent='--adjacent' in sys.argv;wide='--wide' in sys.argv;direct='--direct' in sys.argv;t=5/7 if direct else .5
exact='--exact-pts' in sys.argv
if exact:
    if adjacent or direct:raise ValueError('--exact-pts prédit une vraie source cachée, pas une fraction adjacente')
    pts={int(i):int(Decimal(p)*1_000_000) for i,p in re.findall(r'n:\s*(\d+)\s+pts:[^ ]+\s+pts_time:([0-9.]+)',
        Path('build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/decode.log').read_text())}
for a in starts:
    b=a+(1 if adjacent else 2);suffix=('-wide' if wide else '')+('-direct' if direct else '')
    if exact:
        fraction=Fraction(pts[a+1]-pts[a],pts[b]-pts[a]);t=float(fraction)
        if not 0<t<1:raise ValueError('PTS cachés non ordonnés')
        suffix+=f'-pts-{fraction.numerator}-{fraction.denominator}'
    path=ROOT/f'rife-{a}-{b}{suffix}.npz'
    if path.exists():continue
    start=time.monotonic();output,flow,mask=session.run(None,{session.get_inputs()[0].name:input_of(a,b,t)})
    assert output.shape==(1,3,PH,PW) and flow.shape==(1,4,PH,PW) and mask.shape==(1,1,PH,PW)
    assert np.isfinite(flow).all() and np.isfinite(mask).all()
    # Le crop de SPAN a pour origine 0,704, aligné avec la même fenêtre réelle RIFE.
    sl=(slice(None),slice(None),slice(TOP+704,TOP+1080),slice(0,1920 if wide else 512))
    metadata={'left_id':a,'right_id':b,'t_num':fraction.numerator,'t_den':fraction.denominator,
              'pts_us':[pts[a],pts[a+1],pts[b]]} if exact else {}
    np.savez(path, image=output[sl][0].transpose(1,2,0),flow=flow[sl][0],mask=mask[sl][0,0],**metadata)
    print(a,b,'elapsed',time.monotonic()-start,'flow extrema',float(flow.min()),float(flow.max()),flush=True)
