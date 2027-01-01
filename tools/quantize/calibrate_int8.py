#!/usr/bin/env python3
"""Offline symmetric INT8 post-training quantization (PTQ) calibrator for Kirari ONNX models.

Collects activation statistics (no training or retraining), computes symmetric per-tensor activation
scales (percentile / 127) and per-output-channel weight scales (absmax / 127), and inserts standard
ONNX QuantizeLinear/DequantizeLinear (INT8, zero_point = 0) around interior Conv layers
(Cin >= 16, Cout >= 16, group == 1) while keeping the first and last RGB layers in FP16.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Dict, List, Optional, Tuple


def _load_deps():
  try:
    import numpy as np  # type: ignore
    import onnx  # type: ignore
    from onnx import TensorProto, helper, numpy_helper  # type: ignore
  except ImportError as exc:
    raise SystemExit(
        f"Missing required dependency ({exc}). Install with: pip install onnx onnxruntime numpy"
    ) from exc
  return np, onnx, TensorProto, helper, numpy_helper


def _eligible_convs(graph, initializers: Dict[str, object], skip_first_last: bool) -> List[int]:
  eligible: List[int] = []
  for idx, node in enumerate(graph.node):
    if node.op_type != "Conv" or len(node.input) < 2:
      continue
    group = 1
    for attr in node.attribute:
      if attr.name == "group":
        group = int(attr.i)
    if group != 1:
      continue
    w = initializers.get(node.input[1])
    if w is None or len(w.dims) != 4:
      continue
    cout, cin = int(w.dims[0]), int(w.dims[1])
    if cin < 16 or cout < 16:
      continue
    eligible.append(idx)
  if skip_first_last and len(eligible) > 2:
    eligible = eligible[1:-1]
  elif skip_first_last and len(eligible) <= 2:
    eligible = []
  return eligible


def _load_calibration_inputs(
    session, frames_dir: Optional[pathlib.Path], num_samples: int, np
) -> List[Dict[str, object]]:
  inputs_meta = session.get_inputs()
  samples: List[Dict[str, object]] = []
  if frames_dir is not None and frames_dir.is_dir():
    npy_files = sorted(frames_dir.glob("*.npy"))[:num_samples]
    for path in npy_files:
      arr = np.load(path)
      if len(inputs_meta) == 1:
        samples.append({inputs_meta[0].name: arr.astype(np.float32)})
  if samples:
    return samples
  rng = np.random.default_rng(42)
  for _ in range(max(1, num_samples)):
    feed = {}
    for inp in inputs_meta:
      shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
      if len(shape) == 4 and shape[2] == 1 and shape[3] == 1:
        shape[2], shape[3] = 64, 64
      dtype = np.float16 if "float16" in inp.type else np.float32
      feed[inp.name] = rng.uniform(0.0, 1.0, size=shape).astype(dtype)
    samples.append(feed)
  return samples


def _collect_activation_scales(
    model, tensor_names: List[str], frames_dir: Optional[pathlib.Path], num_samples: int, percentile: float
) -> Dict[str, float]:
  np, onnx, TensorProto, helper, _ = _load_deps()
  import onnxruntime as ort  # type: ignore

  probe = onnx.ModelProto()
  probe.CopyFrom(model)
  existing = {o.name for o in probe.graph.output}
  for name in tensor_names:
    if name not in existing:
      probe.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))

  session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
  samples = _load_calibration_inputs(session, frames_dir, num_samples, np)
  abs_max: Dict[str, float] = {name: 1.0 / 256.0 for name in tensor_names}

  for feed in samples:
    outputs = session.run(tensor_names, feed)
    for name, arr in zip(tensor_names, outputs):
      vals = np.abs(np.asarray(arr, dtype=np.float32).reshape(-1))
      if vals.size == 0:
        continue
      bound = float(np.percentile(vals, percentile))
      if bound > abs_max[name]:
        abs_max[name] = bound

  return {name: max(val, 1.0 / 256.0) / 127.0 for name, val in abs_max.items()}


def _make_qdq_pair(
    src_name: str,
    tag: str,
    scale: float,
    helper,
    numpy_helper,
    np,
    initializers: List[object],
) -> Tuple[List[object], str]:
  scale_name = f"{tag}_scale"
  zp_name = f"{tag}_zp"
  q_out = f"{tag}_q"
  dq_out = f"{tag}_dq"
  initializers.append(numpy_helper.from_array(np.array([scale], dtype=np.float32), name=scale_name))
  initializers.append(numpy_helper.from_array(np.array([0], dtype=np.int8), name=zp_name))
  q_node = helper.make_node("QuantizeLinear", [src_name, scale_name, zp_name], [q_out], name=f"{tag}_Q")
  dq_node = helper.make_node(
      "DequantizeLinear", [q_out, scale_name, zp_name], [dq_out], name=f"{tag}_DQ"
  )
  return [q_node, dq_node], dq_out


def calibrate(
    input_path: pathlib.Path,
    output_path: pathlib.Path,
    frames_dir: Optional[pathlib.Path],
    num_samples: int,
    percentile: float,
    skip_first_last: bool,
) -> int:
  np, onnx, _, helper, numpy_helper = _load_deps()
  model = onnx.load(str(input_path))
  graph = model.graph
  init_map = {init.name: init for init in graph.initializer}

  conv_indices = _eligible_convs(graph, init_map, skip_first_last)
  if not conv_indices:
    print("No eligible interior Conv layers found; copying model unchanged.", file=sys.stderr)
    onnx.save(model, str(output_path))
    return 0

  tensor_names = sorted(
      {graph.node[i].input[0] for i in conv_indices} | {graph.node[i].output[0] for i in conv_indices}
  )
  scales = _collect_activation_scales(model, tensor_names, frames_dir, num_samples, percentile)

  new_inits: List[object] = list(graph.initializer)
  new_nodes: List[object] = []
  replaced_in: Dict[Tuple[int, str], str] = {}
  eligible_set = set(conv_indices)

  for idx, node in enumerate(graph.node):
    if idx not in eligible_set:
      new_nodes.append(node)
      continue

    prefix = node.name if node.name else f"conv_{idx}"
    x_name = node.input[0]
    w_name = node.input[1]
    y_name = node.output[0]

    # Insert activation Q/DQ before Conv input.
    qdq_in, dq_x = _make_qdq_pair(
        x_name, f"{prefix}_in", scales[x_name], helper, numpy_helper, np, new_inits
    )
    new_nodes.extend(qdq_in)
    replaced_in[(idx, x_name)] = dq_x

    # Quantize Conv weights per output channel offline and emit constant DequantizeLinear.
    w_arr = numpy_helper.to_array(init_map[w_name]).astype(np.float32)
    flat = w_arr.reshape(w_arr.shape[0], -1)
    max_abs = np.maximum(np.max(np.abs(flat), axis=1), 1.0 / 256.0)
    w_scales = (max_abs / 127.0).astype(np.float32)
    w_q = np.clip(np.rint(w_arr / w_scales.reshape((-1, 1, 1, 1))), -127, 127).astype(np.int8)

    wq_name = f"{prefix}_w_i8"
    ws_name = f"{prefix}_w_scale"
    wzp_name = f"{prefix}_w_zp"
    wdq_name = f"{prefix}_w_dq"
    new_inits.append(numpy_helper.from_array(w_q, name=wq_name))
    new_inits.append(numpy_helper.from_array(w_scales, name=ws_name))
    new_inits.append(numpy_helper.from_array(np.zeros((w_arr.shape[0],), dtype=np.int8), name=wzp_name))
    new_nodes.append(
        helper.make_node("DequantizeLinear", [wq_name, ws_name, wzp_name], [wdq_name], name=f"{prefix}_WDQ")
    )

    # Rewrite Conv to consume dequantized input and weights, emitting raw output into Q/DQ.
    raw_y = f"{prefix}_raw_y"
    conv_copy = helper.make_node(
        "Conv",
        [dq_x, wdq_name, *node.input[2:]],
        [raw_y],
        name=node.name or prefix,
    )
    conv_copy.attribute.extend(node.attribute)
    new_nodes.append(conv_copy)

    qdq_out, dq_y = _make_qdq_pair(
        raw_y, f"{prefix}_out", scales[y_name], helper, numpy_helper, np, new_inits
    )
    new_nodes.extend(qdq_out)
    # Rewire dq_y to carry the original output tensor name so downstream nodes stay intact.
    qdq_out[1].output[0] = y_name

  del graph.node[:]
  graph.node.extend(new_nodes)
  del graph.initializer[:]
  graph.initializer.extend(new_inits)
  onnx.save(model, str(output_path))
  return len(conv_indices)


def main() -> int:
  parser = argparse.ArgumentParser(description="Offline symmetric INT8 PTQ calibrator for Kirari ONNX models.")
  parser.add_argument("--input", type=pathlib.Path, required=True, help="Input FP32/FP16 ONNX model.")
  parser.add_argument("--output", type=pathlib.Path, required=True, help="Output Q/DQ INT8 ONNX model.")
  parser.add_argument("--frames", type=pathlib.Path, default=None, help="Optional folder of .npy calibration frames.")
  parser.add_argument("--samples", type=int, default=8, help="Number of calibration samples (default: 8).")
  parser.add_argument(
      "--percentile", type=float, default=99.99, help="Activation clipping percentile (default: 99.99)."
  )
  parser.add_argument(
      "--skip-first-last",
      action="store_true",
      default=True,
      help="Keep first and last eligible Conv layers in FP16 (default: enabled).",
  )
  args = parser.parse_args()
  count = calibrate(
      args.input, args.output, args.frames, args.samples, args.percentile, args.skip_first_last
  )
  print(f"Quantized {count} interior Conv layers -> {args.output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
