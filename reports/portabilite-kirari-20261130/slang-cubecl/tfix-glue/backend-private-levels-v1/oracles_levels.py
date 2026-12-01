"""Oracles whole FP32 S2/S3, même entrée historique et ordre du pool, CPU séquentiel borné."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys


job=Path(__file__).resolve().parent
root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
fixtures=Path('/tmp/kirari-tfix-window-n2.lA0mNq/fixtures')
reference=root/'reports/tfix-window-n2-20261130/fixture-manifest.json'
captures={2:Path('/tmp/kirari-tfix-s1-b2-conf-first2-20261129/manifest.json'),
          13:Path('/tmp/kirari-tfix-s1-conf-first13-20261129/manifest.json')}
destination=up/'tfix-level-oracles-v1'
H,W=540,960
MEMORY_CAP=5*1024**3


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok,why):
    if not ok:raise RuntimeError(why)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level',choices=('s2','s3'),required=True)
    args=parser.parse_args()
    # Aucun GPU ni plusieurs modèles en même temps. Borne d'espace virtuel du seul worker.
    os.nice(10)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    resource.setrlimit(resource.RLIMIT_AS,(MEMORY_CAP,MEMORY_CAP))
    available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    require(available>=8*1024**3,'mémoire hôte disponible <8 Gio, pas de calcul')
    import numpy as np
    import onnx
    import onnxruntime as ort
    sys.path[:0]=[str(root/'tools/bench/span_native'),str(root/'tools/temporalfix')]
    from prepare_tfix_block_inputs import pack_window,array_digest
    from prepare_rife_block_inputs import capture_model
    from fused_reference import resize
    historical=json.loads(reference.read_text())
    require(sha(fixtures/'manifest.json')==sha(reference),'manifeste fixture historique différent')
    audit=json.loads((job/'level-audit.json').read_text())['levels'][args.level]
    source=Path(audit['source'])
    require(sha(source)==audit['sha256'],'poids source différent')
    require(shutil.disk_usage(up).free>1024**3,'disque insuffisant')
    destination.mkdir(exist_ok=True)
    out=destination/args.level;out.mkdir()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    model=capture_model(onnx.load(source),{'output':[1,3,H,W]})
    onnx.checker.check_model(model)
    session=ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    require(session.get_providers()==['CPUExecutionProvider'],'EP CPU seul requis')
    results=[]
    for first in (13,2):
        prior=next(w for w in historical['windows'] if w['first']==first)
        capture=captures[first]
        require(sha(capture)==prior['historical_capture_sha256'],'capture historique modifiée')
        old=json.loads(capture.read_text())
        window=old['windows'][0]
        require(window['first']==first and window['window_half_sha256']==prior['pool_sha256'] and
                old['video_sha256']==prior['video_sha256'],'identité capture fenêtre')
        prefix=f'first{first:03}'
        rgb_file=fixtures/(prefix+'.rgb.f16');proof=prior['files'][rgb_file.name]
        require(rgb_file.stat().st_size==proof['bytes'] and sha(rgb_file)==proof['sha256'],'RGB FP16 historique différent')
        rgb=np.memmap(rgb_file,mode='r',dtype='<f2',shape=(7,3,2*H,2*W))
        # pool_rgb48 commence exactement par RGB48→FP16 CHW déjà conservé dans rgb_file.
        # Même ordre FP32 de la somme puis arrondi FP16 ; sept hashes + hash concat préexistants.
        pooled=[]
        for frame in rgb:
            half=frame.astype(np.float32)
            value=((half[:,0::2,0::2]+half[:,0::2,1::2])+half[:,1::2,0::2])+half[:,1::2,1::2]
            pooled.append(np.ascontiguousarray(value*np.float32(.25),dtype='<f2'))
        del half,value
        value=pack_window(pooled)
        require([array_digest(f) for f in pooled]==window['source_half_sha256'] and
                array_digest(value)==window['window_half_sha256'],'pool/concat ne reproduisent pas les hashes historiques')
        print(args.level,prefix,'sept SHA pool + SHA concat exacts, ORT CPU FP32',flush=True)
        net,=session.run(['output'],{'input':value.astype(np.float32)})
        require(net.shape==(1,3,H,W) and net.dtype==np.float32 and np.isfinite(net).all(),'oracle réseau invalide')
        full=rgb[3].astype(np.float32)+resize(net[0]-pooled[3].astype(np.float32),2*H,2*W)
        require(full.shape==(3,2*H,2*W) and np.isfinite(full).all(),'oracle RGB invalide')
        files={}
        for name,data in (('net',net),('output',full)):
            path=out/f'{prefix}.{name}.ref.f32'
            with path.open('xb') as f:data.astype('<f4',copy=False).tofile(f)
            files[path.name]={'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
        results.append({'first':first,'pts':window['pts'],'source_rgb':{'path':str(rgb_file),**proof},
                        'pool_sha256':prior['pool_sha256'],'historical_capture_sha256':prior['historical_capture_sha256'],
                        'video_sha256':prior['video_sha256'],'model_sha256':audit['sha256'],'files':files})
        del rgb,pooled,value,net,full
        print(args.level,prefix,'sortie FP32 terminée; pic RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    total=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    require(total==2*(6220800+24883200) and total<=64*1024**2,'budget oracle modèle')
    record={'scope':'whole ONNX FP32 CPU, exact historic RGB/pool, never compare other weights',
            'level':args.level,'source_model':str(source),'source_model_sha256':audit['sha256'],
            'source_fixture_manifest_sha256':sha(reference),'providers':session.get_providers(),'ort_version':ort.__version__,
            'threads':2,'memory_cap_bytes':MEMORY_CAP,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'windows':results,'gpu':False}
    with (out/'manifest.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    with (job/f'oracle-{args.level}.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print('CPU PASS',args.level,'two fixed windows, new FP32 reference, no GPU',flush=True)


if __name__=='__main__':main()
