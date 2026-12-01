#!/usr/bin/env python3
"""Oracle synthétique autonome, entier → FP16 exact → ORT CPU FP32.

Le dessin et les caractéristiques sont non constants dans trois zones à des
positions différentes. Aucun pixel ou poids venant d'une vidéo n'est exporté.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import onnx
import onnxruntime as ort

MODEL_SHA = '76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e'
NAMES = ('half0', 'half1', 'time', 'warped0_1', 'warped0_2', 'warped0_3',
         'warped1_1', 'warped1_2', 'warped1_3')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(shape, index):
    _, channels, h, w = shape
    if index == 2:
        return np.full(shape, 0.5, dtype='<f2')
    side = int(index == 1 or index >= 6)
    x = np.arange(w, dtype=np.int32)[None, :] * (960 // w) - 5 * side
    y = np.arange(h, dtype=np.int32)[:, None] * (576 // h) - 3 * side
    active = ((x >= 432) & (x < 528) & (y >= 240) & (y < 336)) | \
             ((x >= 0) & (x < 64) & (y >= 0) & (y < 64)) | \
             ((x >= 896) & (x < 960) & (y >= 512) & (y < 576))
    output = np.empty(shape, dtype='<f2')
    for c in range(channels):
        # Les plans RGB restent dans [0, 1]. Les autres caractéristiques sont
        # signées, dyadiques, différentes par niveau et par canal.
        if c < 3 and index in (0, 1, 3, 6):
            value = np.where(active, ((x // 8 + 2 * (y // 8) + 3 * c) % 12 + 2) / 16,
                             (4 + c) / 16)
        else:
            value = np.where(active, (((x // 8 + 3 * (y // 8) + 7 * c + index) % 17) - 8) / 16, 0)
        output[0, c] = value
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--fp32-tools', type=Path, required=True)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--inputs', type=Path, help='écrire seulement dans un scratch explicitement fourni')
    args = p.parse_args()
    assert sha(args.model.read_bytes()) == MODEL_SHA
    sys.path.insert(0, str(args.fp32_tools.resolve()))
    from fp32 import promote
    model = onnx.load(args.model)
    inputs, hashes = {}, {}
    if args.inputs:
        args.inputs.mkdir()
    for value in model.graph.input:
        name = value.name
        shape = [d.dim_value for d in value.type.tensor_type.shape.dim]
        assert value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 and all(shape)
        raw = fixture(shape, NAMES.index(name))
        hashes[name] = {'shape': shape, 'sha256': sha(raw.tobytes())}
        if args.inputs:
            raw.tofile(args.inputs / f'{name}.f16')
        inputs[name] = raw.astype(np.float32)
    assert set(inputs) == set(NAMES)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(promote(model).SerializeToString(), sess_options=opts,
                                   providers=['CPUExecutionProvider'])
    result, = session.run(None, inputs)
    assert result.shape == (1, 3, 1152, 1920) and result.dtype == np.float32 and np.isfinite(result).all()
    raw = result.astype('<f4', copy=False).tobytes()
    compressor = zlib.compressobj(9, wbits=-15)
    compressed = compressor.compress(raw) + compressor.flush()
    assert zlib.decompress(compressed, -15) == raw
    args.output.mkdir()
    (args.output / 'oracle.deflate').write_bytes(compressed)
    (args.output / 'oracle.json').write_text(json.dumps({'fixture': 'gmfss-split-sparse-v1',
        'model_sha256': MODEL_SHA, 'inputs': hashes, 'providers': session.get_providers(),
        'onnx': onnx.__version__, 'onnxruntime': ort.__version__, 'oracle_sha256': sha(raw),
        'compressed_sha256': sha(compressed), 'bytes': len(raw), 'compressed_bytes': len(compressed),
        'min': float(result.min()), 'max': float(result.max())}, indent=2) + '\n')
    print(f'Oracle FP32 complet : {len(raw)} octets, deflate {len(compressed)} octets')


if __name__ == '__main__':
    main()
