"""Qualification indépendante ORT CPU FP32 des quatre pièces produites, deux mires reproductibles."""
import hashlib, json, shutil, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root/'tools/bench/span_native'))
from qualify_trt_linear import bindings, layout, pack, inputs, metrics, infer, reference

work = Path('/tmp/kirari-drba-contract-20261129')
cache = work/'runs/drba-fixture-producer/profil/.cache/kirari/engines'
old = Path('/tmp/kirari-release-stable-drba-20261129/profil/.cache/kirari/engines')
model = old.parent/'modeles'
rows = [('2eba','encode'),('9b409','bloc0'),('075db','bloc1'),('1a8ea','bloc2')]
out = work/'oracle'; out.mkdir()
results = []
for prefix, piece in rows:
    report, = cache.glob(f'aji-v3-{prefix}*.layers.json')
    plan = cache/report.name.removesuffix('.layers.json')
    onnx, = model.glob(f'distil_drba_v2_lite-fusion2-1088x1920-40bda3486348dd1a-{piece}.onnx')
    inp, dst = bindings(report)
    shape, output_shape = inp['Dimensions'], dst['Dimensions']
    args = SimpleNamespace(trtexec=work/'producer-bin/trtexec', input_name=inp['Name'],
                           input_layout=layout(inp), output_layout=layout(dst))
    for idx, value in enumerate(inputs(shape)):
        with tempfile.TemporaryDirectory(prefix='drba-oracle-case-', dir='/tmp') as scratch:
            d=Path(scratch); src=d/'input.f16'; pack(value,args.input_layout).tofile(src)
            oracle=reference(onnx,value)
            assert oracle.shape == tuple(output_shape) and np.isfinite(oracle).all()
            a=infer(args,old/plan.name,{'input':src},output_shape,d/'old')
            b=infer(args,plan,{'input':src},output_shape,d/'new')
            assert np.array_equal(a,b), f'{piece} case {idx} differs'
            groups=((0,16),(16,20),(20,52)) if piece!='encode' else ()
            verdict=metrics(b,oracle,groups)
            assert verdict['nonfinite']==0
            result={'piece':piece,'mire':idx,'input_sha256':hashlib.sha256(value.tobytes()).hexdigest(),
                    'output_sha256':hashlib.sha256(b.tobytes()).hexdigest(),'exact_old_new':True,**verdict}
            results.append(result)
            for route in ('old','new'):
                shutil.copy2(d/route/'infer.log',out/f'{piece}-{idx}-{route}.log')
            print(json.dumps(result),flush=True)
(out/'metrics.json').write_text(json.dumps(results,indent=2))
