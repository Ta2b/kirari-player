# Helper executable: child process for the launcher and the key lock.
add_executable(kirari_onnx_helper helper.cpp)
target_link_libraries(kirari_onnx_helper PRIVATE kirari::onnx)
kirari_set_warnings(kirari_onnx_helper)

kirari_add_unit_tests(onnx
  SOURCES
    artcnn_native_test.cpp key_lock_test.cpp drba_split_test.cpp onnx_cache_test.cpp onnx_dims_test.cpp onnx_frames_test.cpp onnx_outputs_test.cpp onnx_scan_test.cpp
    gmflow_mlp_test.cpp gmflow_native_test.cpp gmfss_native_test.cpp gmfss_pair_pieces_test.cpp gmfss_pair_test.cpp rife_native_test.cpp rife_split_test.cpp rife_split_guards_test.cpp tfix_split_test.cpp
    gmflow_attention_test.cpp onnx_conv_node_test.cpp
    conv_weights_test.cpp derived_files_test.cpp model_source_test.cpp one_decoder_test.cpp process_test.cpp
  DEPS kirari::lower kirari::core_os)
target_compile_definitions(kirari_onnx_tests PRIVATE KIRARI_ONNX_HELPER="$<TARGET_FILE:kirari_onnx_helper>")
# The shipped ArtCNNs are stored in the repository: read in place by artcnn_native_test.cpp.
target_compile_definitions(kirari_onnx_tests PRIVATE KIRARI_ARTCNN_MODEL_DIR="${PROJECT_SOURCE_DIR}/tools/upscale/models")
add_dependencies(kirari_onnx_tests kirari_onnx_helper)
# KIRARI_RIFE_MODEL_DIR: the folder of the player's RIFE models (rife_v4.25.onnx, rife_v4.22_lite.onnx), read
# in place for the split test; absent, this test SKIPs.
set(KIRARI_RIFE_MODEL_DIR "${KIRARI_MODELS_DIR}" CACHE PATH "Folder of the player's RIFE ONNX (split test)")
target_compile_definitions(kirari_onnx_tests PRIVATE KIRARI_RIFE_MODEL_DIR="${KIRARI_RIFE_MODEL_DIR}")
# KIRARI_DRBA_MODEL_DIR: the folder of the player's models (distil_drba_v2_lite.onnx), read in place for the
# split test; absent, this test SKIPs.
set(KIRARI_DRBA_MODEL_DIR "${KIRARI_MODELS_DIR}" CACHE PATH "Folder of the player's DistilDRBA ONNX (split test)")
target_compile_definitions(kirari_onnx_tests PRIVATE KIRARI_DRBA_MODEL_DIR="${KIRARI_DRBA_MODEL_DIR}")
# KIRARI_TFIX_MODEL_DIR is shared with the backend's hardware test, see tests/CMakeLists.txt.
target_compile_definitions(kirari_onnx_tests PRIVATE KIRARI_TFIX_MODEL_DIR="${KIRARI_TFIX_MODEL_DIR}")
