"""Build the bench-only ONNX B1 -> IPluginV3 same CUDA glue -> B2, preserving original weights."""

import argparse
import json
from pathlib import Path

import onnx
from onnx import helper as h, TensorProto as T

from rife_interblock import shape, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.manifest.read_text())
    if data['first'] != 1:
        raise ValueError('bench plugin is only for B1 -> B2')
    height, width = data['padded_size']
    models = []
    for k in (1, 2):
        path, digest = next((Path(p), digest) for p, digest in data['piece_sha'].items()
                            if p.endswith(f'-bloc{k}.onnx'))
        if sha(path) != digest:
            raise ValueError(f'{path}: SHA mismatch')
        models.append(onnx.load(path))
    a, b = models
    x1, x2 = a.graph.input[0].name, b.graph.input[0].name
    y1, y2 = a.graph.output[0].name, b.graph.output[0].name
    inputs = [h.make_tensor_value_info(x1, T.FLOAT16, shape(1, height, width)),
              h.make_tensor_value_info('prev_y0', T.FLOAT16, shape(0, height, width, True)),
              h.make_tensor_value_info('source', T.FLOAT16, [1, 7, height, width]),
              h.make_tensor_value_info('enc_a', T.FLOAT16, [1, height, width, 4]),
              h.make_tensor_value_info('enc_b', T.FLOAT16, [1, height, width, 4])]
    outputs = [h.make_tensor_value_info(y1, T.FLOAT16, shape(1, height, width, True)),
               h.make_tensor_value_info(y2, T.FLOAT16, shape(2, height, width, True))]
    glue = h.make_node('KirariBenchRifeB1B2Glue', ['prev_y0', y1, 'source', 'enc_a', 'enc_b'], [x2],
                       name='bench/native_glue', domain='kirari.bench')
    graph = h.make_graph([*a.graph.node, glue, *b.graph.node], 'RIFE425-B1-PluginV3-B2', inputs, outputs,
                         [*a.graph.initializer, *b.graph.initializer], value_info=[
                             h.make_tensor_value_info(x2, T.FLOAT16, shape(2, height, width))])
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 16), h.make_opsetid('kirari.bench', 1)],
                         ir_version=a.ir_version)
    onnx.checker.check_model(model)
    if args.out.exists():
        raise FileExistsError(args.out)
    onnx.save(model, args.out)
    print(args.out, sha(args.out))


if __name__ == '__main__':
    main()
