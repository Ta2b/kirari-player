# lower: ONNX import, internal representation, passes and FP32 CPU interpreter. The basis of the in-house
# Vulkan engine; touches no GPU. Half float is the one from kernels (kernels/ref/half.h): a single
# implementation.
kirari_add_module(lower
  SOURCES
    constant_pool.cpp describe.cpp graph.cpp import.cpp import_attrs.cpp interpreter.cpp memory_plan.cpp
    onnx_reader.cpp onnx_tensor.cpp op_elementwise.cpp op_logic.cpp op_matrix.cpp
    op_pixel.cpp op_sample.cpp op_shape.cpp op_slice.cpp
    op_util.cpp op_window.cpp ops.cpp pass_cast.cpp pass_fold.cpp pass_grid.cpp pass_fuse.cpp pass_join.cpp
    pass_layout.cpp pass_luma.cpp pass_order.cpp pass_pixel.cpp pass_quant.cpp pass_rank.cpp pass_transpose.cpp protobuf.cpp shape.cpp
  DEPS kirari::core_types
  PRIVATE_DEPS kirari::core_log kirari::kernels)

# The interpreter serves as the reference: no compiler contracts a multiply-add into an FMA. The transcendental
# functions (exp, tanh, erf, sin, cos, pow) come from the system's libm, glibc or UCRT, a few ulps apart.
if(NOT MSVC)
  target_compile_options(kirari_lower PRIVATE -ffp-contract=off)
endif()

