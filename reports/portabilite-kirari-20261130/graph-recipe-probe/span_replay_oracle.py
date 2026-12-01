#!/usr/bin/env python3
"""Vérifie le rejeu complet par bandes contre le graphe SPAN ONNX indépendant."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

from span_vertical_recipe import model_operands, recipe, require, verify_row_lifetimes

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'port-chaine-nvidia/span'))
from vertical_parity import FLOAT16, FLOAT32, FRAME, FRAME_SHA, MODELS, ROOT, digest

sys.path.insert(0, str(ROOT / 'tools/bench/qualite'))
from fp32 import promote


def conv_rows(source, layers, key, start, end):
    weight, bias = layers[key]
    pad = weight.shape[2] // 2
    lo, hi = max(0, start - pad), min(source.shape[1], end + pad)
    window = np.pad(source[:, lo:hi], ((0, 0), (lo - (start - pad), end + pad - hi), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(window, weight.shape[2:], axis=(1, 2))
    return np.einsum('crsij,ocij->ors', windows, weight, optimize=True) + bias[:, None, None]


def replay(frame, layers, plan, *, height, width):
    source = frame[0].reshape(3, height, 2, width, 2).transpose(0, 2, 4, 1, 3).reshape(12, height, width)
    arena = {name: np.full((64, height, width), np.nan, FLOAT32) for name in ('S0', 'K1', 'X0', 'X1', 'T1', 'T2')}
    for dispatch in plan:
        op = dispatch['op']
        block = dispatch['model_block']
        start, end = dispatch['rows']
        reads, writes = dispatch['reads'], dispatch['writes']
        if op == 'conv_1':
            value = conv_rows(source, layers, ('stem', None), start, end)
        elif op in ('c1_relu', 'c2_relu'):
            value = conv_rows(arena[reads[0]], layers, (op[:2], block), start, end)
            np.maximum(value, 0, out=value)
        else:
            c3 = conv_rows(arena['T2'], layers, ('c3', block), start, end)
            gain = np.tanh(conv_rows(c3, layers, ('attention', block), 0, end - start))
            value = (c3 + arena[reads[1]][:, start:end]) * gain
            if op == 'c3_gate_cat':
                merged = np.concatenate((arena['S0'][:, start:end], value, arena['K1'][:, start:end],
                                         arena['T1'][:, start:end]))
                value = conv_rows(merged, layers, ('cat', None), 0, end - start)
        require(np.isfinite(value).all(), f'Lecture non initialisée : {op} [{start},{end})')
        destination, = writes
        arena[destination][:, start:end] = value
    pixels = conv_rows(arena['S0'], layers, ('pixel', None), 0, height)
    return pixels.reshape(3, 4, 4, height, width).transpose(0, 3, 1, 4, 2).reshape(1, 3, height * 4, width * 4)


def load_fixture(height, width):
    inventory = HERE.parent / 'port-chaine-nvidia/span/span-convolutions.json'
    model, = (item for item in json.loads(inventory.read_text())['models'].values()
              if Path(item['file']).name.endswith('V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx'))
    path = MODELS / model['file']
    require(digest(path) == model['sha256'] and digest(FRAME) == FRAME_SHA, 'Poids et source certifiés requis')
    model_operands(model)
    graph = onnx.load(path)
    values = {v.name: numpy_helper.to_array(v) for v in graph.graph.initializer}
    layers = {}
    for row in model['convolutions']:
        operands = [values[row[key]['name']] for key in ('weights', 'bias')]
        for key, value in zip(('weights', 'bias'), operands, strict=True):
            require(sha256(np.ascontiguousarray(value).tobytes()).hexdigest() == row[key]['sha256'],
                    f'Constante différente : {row[key]["name"]}')
        layers[row['role'], row['block']] = tuple(item.astype(FLOAT32) for item in operands)
    source = np.memmap(FRAME, mode='r', shape=(1, 3, 1080, 1920), dtype=FLOAT16)
    top, left = (0, 0) if (height, width) == (540, 960) else (320, 768)
    frame = source[:, :, top:top + height * 2, left:left + width * 2].astype(FLOAT32)
    require(frame.shape == (1, 3, height * 2, width * 2), 'Cadre de référence trop petit')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(promote(graph).SerializeToString(), options, providers=['CPUExecutionProvider'])
    reference, = session.run(None, {'input': frame})
    return model, layers, frame, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    height, width = 63, 67
    model, layers, frame, reference = load_fixture(height, width)
    cases = []
    for band in (17, 28, height):
        plan = recipe(height, band, width)
        verify_row_lifetimes(plan, height)
        result = replay(frame, layers, plan, height=height, width=width)
        require(result.shape == reference.shape, 'Géométrie RGB différente')
        diff = np.abs(result - reference)
        maximum = float(diff.max())
        require(maximum <= 5e-5, f'Rejeu complet différent pour {band} lignes : {maximum}')
        cases.append({'band': band, 'dispatches': len(plan), 'max_abs': maximum, 'p99_abs': float(np.quantile(diff, .99))})
    receipt = {'scope': 'Rejeu CPU FP32 des 35 convolutions et épilogues, oracle ONNX entier FP32',
               'model_sha256': model['sha256'], 'source_sha256': FRAME_SHA,
               'shape_rgb': list(reference.shape), 'cases': cases}
    args.output.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
