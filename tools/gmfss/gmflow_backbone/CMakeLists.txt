# gmflow_backbone_empty: the GMFlow skeleton as onnx/gmflow_native.h reads it (weights and plan), dumped for
# gmflow_backbone_emulate.py, which replays it with the kernels' roundings against ONNX Runtime. Outside the
# player, without a GPU or dependencies: the reading and the ONNX decoder are compiled as is from src/.
#
#   cmake -S tools/gmfss/gmflow_backbone -B build/gmflow_backbone -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/gmflow_backbone
cmake_minimum_required(VERSION 3.24)
project(gmflow_backbone_empty LANGUAGES CXX)
set(KIRARI_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../src")
add_executable(gmflow_backbone_empty gmflow_backbone_empty.cpp "${KIRARI_SRC}/onnx/gmflow_native.cpp"
               "${KIRARI_SRC}/onnx/onnx_conv_node.cpp" "${KIRARI_SRC}/onnx/gmflow_onnx_view.cpp"
               "${KIRARI_SRC}/onnx/conv_weights.cpp"
               "${KIRARI_SRC}/lower/onnx_reader.cpp" "${KIRARI_SRC}/lower/onnx_tensor.cpp"
               "${KIRARI_SRC}/lower/protobuf.cpp" "${KIRARI_SRC}/kernels/ref/half.cpp")
target_compile_features(gmflow_backbone_empty PRIVATE cxx_std_23)
target_include_directories(gmflow_backbone_empty PRIVATE "${KIRARI_SRC}")
