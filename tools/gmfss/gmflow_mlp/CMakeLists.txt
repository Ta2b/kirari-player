# Native GMFlow's MLP outside the player, the reading and the ONNX decoder compiled as is from src/:
# - gmflow_mlp_empty (without a GPU): the weights and uses onnx/gmflow_mlp.h reads, dumped for
#    gmflow_mlp_emulate.py, which replays them with the kernel's roundings against ONNX Runtime;
# - gmflow_mlp_bench (with nvcc): the nets/gmflow/mlp_net.cu kernel timed, and its outputs compared with the
#    emulation's.
#
#   cmake -S tools/gmfss/gmflow_mlp -B build/gmflow_mlp -DCMAKE_BUILD_TYPE=Release [-DCMAKE_CUDA_ARCHITECTURES=89]
#   cmake --build build/gmflow_mlp
cmake_minimum_required(VERSION 3.24)
project(gmflow_mlp LANGUAGES CXX)
set(KIRARI_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../src")
set(gmflow_mlp_lecture "${KIRARI_SRC}/onnx/gmflow_mlp.cpp" "${KIRARI_SRC}/onnx/gmflow_onnx_view.cpp"
    "${KIRARI_SRC}/lower/onnx_reader.cpp"
    "${KIRARI_SRC}/lower/onnx_tensor.cpp" "${KIRARI_SRC}/lower/protobuf.cpp" "${KIRARI_SRC}/kernels/ref/half.cpp")

add_executable(gmflow_mlp_empty gmflow_mlp_empty.cpp ${gmflow_mlp_lecture})
target_compile_features(gmflow_mlp_empty PRIVATE cxx_std_23)
target_include_directories(gmflow_mlp_empty PRIVATE "${KIRARI_SRC}")

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(gmflow_mlp_bench gmflow_mlp_bench.cpp "${KIRARI_SRC}/gpu/nvidia/nets/gmflow/mlp_net.cu"
                 ${gmflow_mlp_lecture})
  target_compile_features(gmflow_mlp_bench PRIVATE cxx_std_23 cuda_std_20)
  target_include_directories(gmflow_mlp_bench PRIVATE "${KIRARI_SRC}")
  target_link_libraries(gmflow_mlp_bench PRIVATE CUDA::cudart)
  target_compile_options(gmflow_mlp_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=--warn-on-spills>)
else()
  message(STATUS "gmflow_mlp_bench: no nvcc, only gmflow_mlp_empty is built")
endif()
