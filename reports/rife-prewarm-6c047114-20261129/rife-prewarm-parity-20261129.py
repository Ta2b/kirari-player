"""Cold/warm exact serialization comparison, independent ORT CPU FP32 oracle."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer')
sys.path.insert(0, str(root / 'tools/bench/span_native'))
from qualify_trt_linear import bindings, layout, inputs, pack, infer, metrics, reference, write_json

small = Path('/tmp/kirari-rife-contract-20261129/runs')
body_cold = Path('/tmp/kirari-rife-contract-body1080-warm-20261129/profil/.cache/kirari')
body_warm = Path('/tmp/kirari-rife-prewarm-body1080-20261129/profil/.cache/kirari')
small_name = 'aji-v3-b0d55a3d54c6571387cd11b659e25f53ad75890437ad9ccf1897ec7d46467d1f.engine'
body_name = 'aji-v3-d1e0a6b45f6f0ed46b2ca89a3beeed5aa9644221ec4e72930e986095256cf717.engine'
cases = [
    ('encode640', small / 'rife-warm-producer/profil/.cache/kirari/engines' / small_name,
     Path('/tmp/kirari-rife-prewarm-20261129/runs/rife-producer/profil/.cache/kirari/engines') / small_name,
     next(Path('/tmp/rife-fixture-derived-20261129').glob('*encode.onnx'))),
    ('body1080', body_cold / 'engines' / body_name, body_warm / 'engines' / body_name,
     next(body_warm.glob('modeles/*encode-body*.onnx'))),
]
out = Path('/tmp/rife-prewarm-parity-20261129-v3')
out.mkdir()
data = []
for name, cold, warm, model in cases:
    inp, output = bindings(Path(str(cold) + '.layers.json'))
    assert (inp, output) == bindings(Path(str(warm) + '.layers.json'))
    args = SimpleNamespace(trtexec=Path('/tmp/kirari-rife-verdict-v3.9Xrwaa/build/src/app/trtexec'),
                           input_name=inp['Name'], input_layout=layout(inp), output_layout=layout(output))
    for i, value in enumerate(inputs(tuple(inp['Dimensions']))):
        folder = out / name / str(i)
        folder.mkdir(parents=True)
        raw = folder / 'input.f16'
        pack(value, args.input_layout).tofile(raw)
        oracle = reference(model, value)
        assert oracle.shape == tuple(output['Dimensions']) and np.isfinite(oracle).all()
        pair = {'input': raw}
        a = infer(args, cold, pair, output['Dimensions'], folder / 'cold')
        b = infer(args, warm, pair, output['Dimensions'], folder / 'warm')
        ma, mb = metrics(a, oracle), metrics(b, oracle)
        exact = bool(np.array_equal(a.view(np.uint16), b.view(np.uint16)))
        data.append({'recipe': name, 'input': i, 'baseline_bytes': cold.stat().st_size,
                     'candidate_bytes': warm.stat().st_size, 'baseline': ma, 'candidate': mb, 'bit_exact': exact})
        write_json(out / 'results.json', data)
        assert exact and not ma['nonfinite'] and not mb['nonfinite']
        assert min(ma['min_psnr_db'], mb['min_psnr_db']) >= 45
        print(name, i, ma['min_psnr_db'], mb['min_psnr_db'], exact, flush=True)
