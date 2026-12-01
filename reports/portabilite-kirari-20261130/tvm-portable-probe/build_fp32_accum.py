#!/usr/bin/env python3
"""One precision intervention: FP32 convolution reductions, original FP16 boundaries."""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

from build_tvm import WORK, SOURCE, SOURCE_SHA, INPUT, SHAPE, OUTPUT_SHAPE, check, digest, rename_tensor_ids


def fp32_accum_convs(mod):
    import tvm
    from tvm import relax
    from tvm.relax.expr_functor import PyExprMutator, mutator

    @mutator
    class Promote(PyExprMutator):
        def __init__(self, module):
            super().__init__(module)
            self.count = 0

        def visit_call_(self, call):
            if not isinstance(call.op, tvm.ir.Op) or call.op.name != 'relax.nn.conv2d':
                return super().visit_call_(call)
            call = self.visit_expr_post_order(call)
            check(all(str(x.ty.dtype) == 'float16' for x in call.args), 'conv input/weight not FP16')
            check(str(call.ty.dtype) == 'float16', 'conv output not FP16')
            a = call.attrs
            conv = relax.op.nn.conv2d(*call.args, strides=tuple(a.strides), padding=tuple(a.padding),
                dilation=tuple(a.dilation), groups=int(a.groups), data_layout=str(a.data_layout),
                kernel_layout=str(a.kernel_layout), out_layout=str(a.out_layout), out_dtype='float32')
            self.count += 1
            promoted = self.builder_.emit(conv)
            return self.builder_.normalize(relax.op.astype(promoted, 'float16'))

    p = Promote(mod)
    for gv, func in mod.functions_items():
        if isinstance(func, relax.Function):
            p.builder_.update_func(gv, p.visit_expr(func))
    result = p.builder_.get()
    relax.analysis.well_formed(result)  # 0.27 raises on violation, returns None on success.
    return result, p.count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nvcc-retry', action='store_true')
    args = p.parse_args()
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'GPU must be masked for compilation')
    check(digest(SOURCE) == SOURCE_SHA, 'ONNX changed')
    import onnx
    import tvm
    from tvm import relax
    from tvm.relax.frontend.onnx import from_onnx
    check(tvm.__version__ == '0.27.0.post1' and Path(tvm.__file__).resolve().is_relative_to(WORK/'site'), 'TVM changed')
    if args.nvcc_retry:
        prior = json.loads((WORK/'build-cuda-fp32-accum-v1/report.json').read_text())
        check(prior['status'] == 'refused' and '`cuda-bindings` package is not available' in prior['reason'], 'NVCC retry hors contrat')
        check(os.environ.get('TVM_CUDA_COMPILE_MODE') == 'nvcc', 'retry NVCC non configuré')
    out = WORK/('build-cuda-fp32-accum-v2' if args.nvcc_retry else 'build-cuda-fp32-accum-v1'); out.mkdir()
    report = {'scope': 'FP32 convolution reductions, unchanged FP16 tensor boundaries, CUDA SM89 untuned',
              'source_sha256': SOURCE_SHA, 'version': tvm.__version__, 'compiler': os.environ.get('TVM_CUDA_COMPILE_MODE','nvrtc')}
    try:
        model, mapping = rename_tensor_ids(onnx.load(SOURCE))
        renamed = out/'renamed.onnx'; onnx.save(model, renamed)
        prior = json.loads((WORK/'build-cuda-v3/report.json').read_text())
        check(digest(renamed) == prior['renamed_sha256'], 'renamed graph differs from baseline')
        report.update(rename_inverse_exact=True, renamed_sha256=digest(renamed))
        start = time.monotonic()
        mod = from_onnx(model, shape_dict={mapping[INPUT]: list(SHAPE)}, dtype_dict={mapping[INPUT]: 'float16'}, keep_params_in_input=False)
        promoted, count = fp32_accum_convs(mod)
        check(count == 11, f'unexpected conv count {count}')
        fn = promoted['main']
        check(len(fn.params) == 1 and str(fn.params[0].ty.dtype) == 'float16' and str(fn.ret_ty.dtype) == 'float16' and
              tuple(map(int, fn.params[0].ty.shape)) == SHAPE and tuple(map(int, fn.ret_ty.shape)) == OUTPUT_SHAPE, 'signature changed')
        (out/'promoted.relax.txt').write_text(promoted.script())
        lowered = relax.transform.LegalizeOps()(promoted)
        lowered_text = lowered.script()
        (out/'legalized.tir.txt').write_text(lowered_text)
        check('T.Cast("float32"' in lowered_text, 'FP32 arithmetic absent from TIR')
        report.update(convs_promoted=count, import_transform_seconds=time.monotonic()-start)
        target = tvm.target.Target({'kind':'cuda','arch':'sm_89'})
        start = time.monotonic()
        output = out/'module.so'
        with target:
            executable = relax.build(promoted,target=target)
            executable.export_library(str(output))
        report.update(status='compiled', build_seconds=time.monotonic()-start, artifact_sha256=digest(output),
                      artifact_bytes=output.stat().st_size, artifact=str(output))
        return 0
    except Exception as exc:
        report.update(status='refused', reason=str(exc))
        (out/'traceback.txt').write_text(traceback.format_exc()); return 3
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    raise SystemExit(main())
