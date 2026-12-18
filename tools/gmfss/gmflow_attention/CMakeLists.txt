# The attention layers of native GMFlow outside the player:
# - gmflow_attention_empty: the attention as onnx/gmflow_attention_native.h reads it (weights and plan), dumped
#    for gmflow_attention_emulate.py; without a GPU or dependencies, the reading and the ONNX decoder compiled
#    from src/;
# - gmflow_attention_bench (with -DKIRARI_BENCH_CUDA=ON, nvcc and the CUDA runtime): a native layer timed in a
#    CUDA graph (QKV, then the fused attention), or its outputs compared with those the emulation writes.
#
#   cmake -S tools/gmfss/gmflow_attention -B build/gmflow_attention -DCMAKE_BUILD_TYPE=Release [-DKIRARI_BENCH_CUDA=ON]
#   cmake --build build/gmflow_attention
cmake_minimum_required(VERSION 3.24)
project(gmflow_attention LANGUAGES CXX)
set(KIRARI_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../src")
set(gmflow_attention_lecture "${KIRARI_SRC}/onnx/gmflow_attention_native.cpp"
    "${KIRARI_SRC}/onnx/gmflow_attention_check.cpp" "${KIRARI_SRC}/onnx/gmflow_attention_mask.cpp"
    "${KIRARI_SRC}/onnx/gmflow_onnx_view.cpp"
    "${KIRARI_SRC}/lower/onnx_reader.cpp" "${KIRARI_SRC}/lower/onnx_tensor.cpp" "${KIRARI_SRC}/lower/protobuf.cpp"
    "${KIRARI_SRC}/kernels/ref/half.cpp")
add_executable(gmflow_attention_empty gmflow_attention_empty.cpp ${gmflow_attention_lecture})
set_target_properties(gmflow_attention_empty PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
target_include_directories(gmflow_attention_empty PRIVATE "${KIRARI_SRC}")

option(KIRARI_BENCH_CUDA "Build the CUDA bench of an attention layer" OFF)
if(KIRARI_BENCH_CUDA)
  # The reference PC (RTX 4070 Ti): sm 8.9, unless -DCMAKE_CUDA_ARCHITECTURES=…
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89-real)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  # The bench reads the pair in C++23; nvcc only compiles the network, in C++20 (nets/gmflow/net.h).
  add_executable(gmflow_attention_bench gmflow_attention_bench.cpp
                 "${KIRARI_SRC}/gpu/nvidia/nets/gmflow/attention_net.cu" ${gmflow_attention_lecture})
  set_target_properties(gmflow_attention_bench PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 20
                                                         CUDA_STANDARD_REQUIRED ON)
  target_include_directories(gmflow_attention_bench PRIVATE "${KIRARI_SRC}")
  target_compile_options(gmflow_attention_bench PRIVATE
                         $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=--verbose,--warn-on-spills>)
  target_link_libraries(gmflow_attention_bench PRIVATE CUDA::cudart)

  add_executable(gmflow_transformer_check gmflow_transformer_check.cpp
                 "${KIRARI_SRC}/gpu/nvidia/nets/gmflow/transformer_net.cpp"
                 "${KIRARI_SRC}/gpu/nvidia/nets/gmflow/attention_net.cu"
                 "${KIRARI_SRC}/gpu/nvidia/nets/gmflow/mlp_net.cu"
                 "${KIRARI_SRC}/onnx/gmflow_mlp.cpp" ${gmflow_attention_lecture})
  set_target_properties(gmflow_transformer_check PROPERTIES
                        CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_include_directories(gmflow_transformer_check PRIVATE "${KIRARI_SRC}")
  target_compile_options(gmflow_transformer_check PRIVATE
                         $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=--verbose,--warn-on-spills>)
  target_link_libraries(gmflow_transformer_check PRIVATE CUDA::cudart)
endif()
