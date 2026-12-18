# Native GMFlow's MLP outside the player, the reading and the ONNX decoder compiled as is from src/:
# - gmflow_mlp_vide (without a GPU): the weights and uses onnx/gmflow_mlp.h reads, dumped for
#    gmflow_mlp_emule.py, which replays them with the kernel's roundings against ONNX Runtime;
# - gmflow_mlp_banc (with nvcc): the nets/gmflow/mlp_net.cu kernel timed, and its outputs compared with the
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

add_executable(gmflow_mlp_vide gmflow_mlp_vide.cpp ${gmflow_mlp_lecture})
target_compile_features(gmflow_mlp_vide PRIVATE cxx_std_23)
target_include_directories(gmflow_mlp_vide PRIVATE "${KIRARI_SRC}")

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(gmflow_mlp_banc gmflow_mlp_banc.cpp "${KIRARI_SRC}/gpu/nvidia/nets/gmflow/mlp_net.cu"
                 ${gmflow_mlp_lecture})
  target_compile_features(gmflow_mlp_banc PRIVATE cxx_std_23 cuda_std_20)
  target_include_directories(gmflow_mlp_banc PRIVATE "${KIRARI_SRC}")
  target_link_libraries(gmflow_mlp_banc PRIVATE CUDA::cudart)
  target_compile_options(gmflow_mlp_banc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=--warn-on-spills>)
else()
  message(STATUS "gmflow_mlp_banc : pas de nvcc, seul gmflow_mlp_vide est construit")
endif()
