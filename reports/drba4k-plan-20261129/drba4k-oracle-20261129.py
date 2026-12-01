"""Plan entier DistilDRBA s05 4K : triplet réel, référence ORT CPU FP32 et liaisons FP16 exactes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
work = Path('/tmp/kirari-drba4k-prewarm-20261129')
case = work / 'real-oracle'
source = root / 'build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv'
model = work / 'model.onnx'
sys.path.insert(0, str(root / 'tools/bench/qualite'))
import fp32
sys.path.insert(0, str(root / 'tools/bench/span_native'))
from qualify_trt_linear import metrics

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def prepare():
    import onnxruntime as ort
    case.mkdir()
    cmd = ['ffmpeg', '-v', 'error', '-i', str(source), '-map', '0:v:0',
           '-vf', 'select=between(n\\,13\\,15),scale=3840:2160:flags=bicubic,format=rgb48le',
           '-fps_mode', 'passthrough', '-frames:v', '3', '-f', 'rawvideo', '-']
    raw = subprocess.check_output(cmd,timeout=120)
    frames = np.frombuffer(raw, dtype='<u2').reshape(3, 2160, 3840, 3)
    frames = (frames.astype(np.float32) / 65535.).astype('<f2').transpose(0, 3, 1, 2)
    frames = np.pad(frames, ((0,0),(0,0),(0,16),(0,0)), mode='reflect')
    assert frames.shape == (3, 3, 2176, 3840)
    paths = {}
    for name, a, b in [('pair01',0,1), ('pair12',1,2)]:
        pair = np.empty((1,7,2176,3840), dtype='<f2')
        pair[0,:3], pair[0,3:6], pair[0,6] = frames[a], frames[b], .5
        path = case / f'{name}.f16'; pair.tofile(path); paths[name] = path
    del raw, frames, pair
    pts = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(source)]))['frames'][13:16]
    manifest = {'source_sha256':sha(source),'model_sha256':sha(model), 'ffmpeg':cmd,
                'source_frames':pts,'shape':[1,7,2176,3840], 'rgb':'FP16 0..1, bicubic 3840×2160 + reflect bottom 16',
                'time':.5,'inputs':{n:sha(p) for n,p in paths.items()},'ort':ort.__version__}
    (case/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(fp32.promoted_bytes(str(model)), opts, providers=['CPUExecutionProvider'])
    print('Oracle ORT CPU FP32 lancé', flush=True)
    feed = {n:np.fromfile(p,dtype='<f2').reshape(1,7,2176,3840).astype(np.float32) for n,p in paths.items()}
    out, = session.run(None, feed)
    assert out.shape == (1,3,2176,3840) and out.dtype == np.float32 and np.isfinite(out).all()
    out.tofile(case/'oracle.f32')
    manifest['oracle_sha256'] = sha(case/'oracle.f32')
    (case/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Oracle terminé',manifest['oracle_sha256'],flush=True)

def infer(label, plan):
    d = case / label; d.mkdir()
    trtexec = Path('/tmp/kirari-rife-verdict-v3.9Xrwaa/build/src/gpu/cuda/backend/trtexec')
    input_paths = [case/'pair01.f16', case/'pair12.f16']
    cmd = [str(trtexec),f'--loadEngine={plan}',f'--loadInputs=pair01:{input_paths[0]},pair12:{input_paths[1]}',
           '--warmUp=0','--duration=0','--iterations=1','--dumpRawBindingsToFile']
    (d/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    with (d/'infer.log').open('w') as f:
        subprocess.run(cmd,cwd=d,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
    inputs = sorted(d.glob('*.input.*.raw'))
    assert len(inputs)==2 and sorted(map(sha,inputs))==sorted(map(sha,input_paths))
    for p in inputs: p.unlink()
    output, = d.glob('*.output.*.raw')
    actual = np.fromfile(output,dtype='<f2').reshape(1,3,2176,3840)
    oracle = np.fromfile(case/'oracle.f32',dtype='<f4').reshape(actual.shape)
    result = {'label':label,'plan_sha256':sha(plan),'output_sha256':sha(output),
              **metrics(actual,oracle,((0,1),(1,2),(2,3)))}
    (d/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if sys.argv[1]=='prepare': prepare()
elif sys.argv[1]=='infer': infer(sys.argv[2],Path(sys.argv[3]))
