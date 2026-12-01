"""Independent ORT CPU FP32 oracle for the fresh IFNet plan (same model and inputs)."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import onnxruntime as ort

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench/qualite'))
import fp32
sys.path.insert(0, str(root / 'tools/bench/span_native'))
from qualify_trt import command, digest

out = Path('/tmp/gmfss-ifnet-oracle-20261129-v3')
out.mkdir()
producer = Path('/tmp/kirari-gmfss-contract-20261129/runs/gmfss-fixture-producer/profil/.cache/kirari')
old = Path('/tmp/kirari-prewarm-v6-gmfss-warm-20261129/profil/.cache/kirari/engines')
plan = 'aji-v3-bea66ef426e24207fd455f76e64fa71106a5208b505e3b366d6a793c2da6c967.engine'
model = next((producer / 'modeles').glob('*ifnet.onnx'))
trtexec = '/tmp/kirari-rife-verdict-v3.9Xrwaa/build/src/app/trtexec'
options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(fp32.promoted_bytes(str(model)), options, providers=['CPUExecutionProvider'])
assert {item.name for item in session.get_inputs()} == {'half0','half1','time'}
rng = np.random.default_rng(20261129)
shape = (1, 3, 576, 960)
yy,xx=np.mgrid[:576,:960].astype(np.float32)
smooth=np.stack([.5+.25*np.sin(xx/33+c)+.25*np.cos(yy/27+c) for c in (0.,1.,2.)])[None]
synthetic = {'half0':smooth.astype('<f2'),'half1':np.roll(smooth,12,axis=3).astype('<f2')}
source = Path('/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv')
frame_data = subprocess.check_output(['ffmpeg','-v','error','-ss','222','-i',str(source),
                                     '-frames:v','6','-vf','scale=960:540','-pix_fmt','rgb24','-f','rawvideo','-'])
frames = np.frombuffer(frame_data,dtype=np.uint8).reshape(6,540,960,3)
real = {f'half{i}':np.pad(frames[5*i].transpose(2,0,1)[None].astype(np.float32)/255,
                        ((0,0),(0,0),(0,36),(0,0)),mode='edge').astype('<f2') for i in range(2)}
assert all(v.max()>v.min() for v in real.values()) and np.any(real['half0']!=real['half1'])

def metric(a, ref):
    delta = a.astype(np.float64)-ref.astype(np.float64)
    if not np.isfinite(delta).all():
        return {'nonfinite':int(np.count_nonzero(~np.isfinite(delta))), 'psnr_db':-1}
    absd=np.abs(delta); mse=float(np.mean(delta*delta))
    return {'nonfinite':0,'psnr_db':-10*np.log10(mse) if mse else 999.,
            'max_abs':float(absd.max()),'p99_abs':float(np.quantile(absd,.99))}

rows=[]
for label, feed in [('synthetic',synthetic),('real',real)]:
    feed['time']=np.full((1,1,1,1),.5,dtype='<f2')
    case=out/label; case.mkdir()
    files={}
    for name,value in feed.items():
        path=case/f'{name}.f16'; value.tofile(path); files[name]=path
    ref=session.run(None,{k:v.astype(np.float32) for k,v in feed.items()})[0]
    assert ref.shape==shape and np.isfinite(ref).all()
    ref.astype('<f4').tofile(case/'oracle.f32')
    outputs={}
    for route, path in [('baseline',old/plan),('candidate',producer/'engines'/plan)]:
        folder=case/route; folder.mkdir()
        command([trtexec,f'--loadEngine={path}', '--loadInputs='+','.join(f'{k}:{v}' for k,v in files.items()),
                 '--warmUp=0','--duration=0','--iterations=1','--dumpRawBindingsToFile'], folder, 'infer')
        for name,path in files.items():
            raw,=folder.glob(f'{name}.input.*.raw')
            assert digest(raw)==digest(path)
        result,=folder.glob('*.output.*.raw')
        outputs[route]=np.fromfile(result,dtype='<f2').reshape(shape)
    a,b=metric(outputs['baseline'],ref),metric(outputs['candidate'],ref)
    delta=metric(outputs['candidate'],outputs['baseline'])
    accepted=(not a['nonfinite'] and not b['nonfinite'] and min(a['psnr_db'],b['psnr_db'])>=45 and
              b['psnr_db']>=a['psnr_db']-.2 and b['max_abs']<=a['max_abs']+.002 and
              b['p99_abs']<=a['p99_abs']+.001)
    rows.append({'input':label,'baseline':a,'candidate':b,'candidate_vs_baseline':delta,'accepted':bool(accepted)})
    (out/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(label,a,b,delta,accepted,flush=True)
assert all(row['accepted'] for row in rows)
