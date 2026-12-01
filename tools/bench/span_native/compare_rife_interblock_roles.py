"""Second reading with the existing Kirari RIFE role gate, unchanged.

The first reading uses the half-boundary CPU oracle archived by rife_interblock.py; optional
diagnosis recomputes X2 from the actual shared GPU Y1 and also compares both Y outputs against
the separate FP32 block references at those fixed half inputs. Neither qualifies the final video.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx

from compare_rife_interblock import read, score
from qualify_trt_linear import metrics, output_groups, candidate_eligible
from rife_interblock import cpu_glue, promote, session


def read_spec(spec):
    return read(Path(spec['path']), spec['shape'])


def role_gate(baseline, fused, oracle, min_psnr):
    groups = output_groups(52, True, False)
    base = metrics(baseline, oracle, groups)
    got = metrics(fused, oracle, groups)
    relative = metrics(fused, baseline.astype(np.float32), groups)
    baseline_ok = base['nonfinite'] == 0 and base['min_psnr_db'] >= min_psnr
    eligible = baseline_ok and candidate_eligible(got, base, min_psnr, groups)
    return {'baseline': base, 'fused': got, 'fused_vs_baseline': relative, 'baseline_eligible': baseline_ok,
            'candidate_eligible': bool(eligible), 'bit_identical': bool(np.array_equal(
                baseline.view(np.uint16), fused.view(np.uint16)))}


def diagnose(data, entry, y1, x2, y2, fused_y1, fused_y2, threads, minimum):
    # The native and fused GPU producer outputs share the same input and (if exact) the same Y1.
    # Reconstruct native X2 independently with the actual GPU Y1 rather than its CPU approximation.
    inputs = entry['inputs']
    rgb = [read_spec(inputs[n]) for n in ['rgb_a', 'rgb_b']]
    enc = [read_spec(inputs[n]) for n in ['enc_a', 'enc_b']]
    time = float(read_spec(inputs['time']).item())
    y0 = read_spec(inputs['prev_y0'])
    native_x2 = cpu_glue(rgb, enc, time, [y0, y1], 2)
    paths = [Path(p) for p in data['piece_sha']]
    x1_spec = next(v for k, v in inputs.items() if k.endswith('/block1/Resize_output_0'))
    separately_fp32 = []
    for block, x, a, b in [(1, read_spec(x1_spec), y1, fused_y1), (2, native_x2, y2, fused_y2)]:
        path = next(p for p in paths if p.name.endswith(f'-bloc{block}.onnx'))
        s = session(promote(onnx.load(path)), threads)
        oracle = s.run(None, {s.get_inputs()[0].name: x.astype(np.float32)})[0]
        separately_fp32.append({'block': block, **role_gate(a, b, oracle, minimum)})
    return {'native_gpu_x2_vs_numpy_same_gpu_y1': score(native_x2, x2),
            'fp32_blocks_fixed_half_boundaries': separately_fp32,
            'note': ('The candidate internal X2 is not an exposed engine output. A difference in Y2 cannot be '
                     'isolated between candidate glue and its B2 tactics from these outputs alone.')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--time', required=True, choices=['0.25', '0.75'])
    p.add_argument('--verify', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--diagnose', action='store_true')
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    minimum = 50  # RIFE role circuit, as used by qualify_trt_linear in the existing campaign.
    data = json.loads(args.manifest.read_text())
    entry = data['times'][args.time]
    values, rows = {}, {}
    for role, key in [('y1', 'y_first'), ('x2', 'x_next'), ('y2', 'y_next')]:
        spec = entry['oracle'][key]
        oracle = read_spec(spec).astype(np.float32)
        base = read(args.verify / f'baseline-{role}.f16', spec['shape'])
        values[f'baseline_{role}'] = base
        if role == 'x2':
            rows[role] = {'baseline': metrics(base, oracle)}
        else:
            got = read(args.verify / f'fused-{role}.f16', spec['shape'])
            values[f'fused_{role}'] = got
            rows[role] = role_gate(base, got, oracle, minimum)
    output = {'time': args.time, 'min_psnr_db': minimum, 'role_groups': ['flow[0:16]', 'mask[16:20]', 'attributes[20:52]'],
              'oracle_scope': 'CPU FP32 block arithmetic with explicit half boundaries (rounded Y outputs)',
              'roles': rows, 'eligible_for_exploratory_timing': all(rows[k]['candidate_eligible'] for k in ('y1', 'y2'))}
    if args.diagnose:
        output['diagnosis'] = diagnose(data, entry, values['baseline_y1'], values['baseline_x2'],
                                       values['baseline_y2'], values['fused_y1'], values['fused_y2'], args.threads, minimum)
    text = json.dumps(output, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text)
    print(text)
    return 0 if output['eligible_for_exploratory_timing'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
