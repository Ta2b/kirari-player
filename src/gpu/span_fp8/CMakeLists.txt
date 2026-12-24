# gpu_span_fp8: the ".span8" weight package of the native FP16 SPAN (docs/cuda-kernels.md), its size guards, and
# the CPU f32 SPAN that judges the kernels at load time (forward.h). Pure C++, without CUDA: the package is
# read and checked everywhere, the kernels that consume it live in the CUDA backend (nets/span/native16.cu).
kirari_add_module(gpu_span_fp8 SOURCES forward.cpp package.cpp
  DEPS kirari::core_types PRIVATE_DEPS kirari::kernels)

# The SPAN weights read from its ONNX (onnx_weights.h), for the player: not the CUDA backend, which does not
# carry lower.
kirari_add_module(gpu_span_fp8_onnx SOURCES onnx_weights.cpp DEPS kirari::gpu_span_fp8 kirari::lower kirari::kernels
  PRIVATE_DEPS kirari::onnx)
