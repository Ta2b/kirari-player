# Tests of the Vulkan backend on the system's Vulkan device (the RTX on the reference PC, lavapipe in CI):
# each operation of the network engine against lower's interpreter, SPAN-like and RIFE-like graphs, artifacts,
# replayed recordings, KernelOps against kernels/ref, GPU families, autotuner, loading the library with the
# right ABI and a wrong one. Without Vulkan, the tests that need it are skipped with their reason; those that
# open no device carry [no_device] and also run on Windows, whose runner has none.

# A backend library of another ABI, built here and never stored in the repository.
add_library(kirari_vk_backend_fake MODULE fake_backend.cpp)
set_target_properties(kirari_vk_backend_fake PROPERTIES PREFIX "" CXX_VISIBILITY_PRESET hidden)
kirari_set_warnings(kirari_vk_backend_fake)

kirari_add_unit_tests(vk_backend DEVICE
  SOURCES
    backend_rig.cpp
    artcnn_backend_test.cpp
    artcnn_bench_test.cpp
    artcnn_engine_test.cpp
    artcnn_plan_test.cpp
    backend_test.cpp
    checked_artifacts_test.cpp
    conv_layer.cpp
    deband_test.cpp
    entry_test.cpp
    family_test.cpp
    kernel_ops_test.cpp
    pan_warp_test.cpp
    kernel_planes_test.cpp
    net_agreement_test.cpp
    net_alias_test.cpp
    net_artcnn_test.cpp
    net_conv_cn_wino_test.cpp
    net_conv_coopmat_test.cpp
    net_conv_m8_test.cpp
    net_conv_entry_test.cpp
    net_conv_window_test.cpp
    net_conv_planes_test.cpp
    net_conv_rim_test.cpp
    net_conv_resident_matrix_test.cpp
    net_conv_resident_wino_test.cpp
    net_conv_held_sums_test.cpp
    net_conv_matrix_wino_test.cpp
    net_conv_held_stride_test.cpp
    net_conv_held_wino_test.cpp
    net_conv_lane_wino_test.cpp
    net_conv_resident_test.cpp
    net_conv_test.cpp
    net_conv_separable_test.cpp
    net_conv_store_test.cpp
    net_conv_wino_tiles_test.cpp
    net_conv_relay_test.cpp
    net_conv_ends_test.cpp
    net_relay_end_test.cpp
    net_unrolled_loops_test.cpp
    net_float_twins_test.cpp
    net_conv_tiled_test.cpp
    net_conv_depthwise_test.cpp
    tfix_fused_bench_test.cpp
    queue_bench_test.cpp
    recording_rotation_test.cpp
    net_f16p_flush_test.cpp
    net_lowering_recipes_test.cpp
    net_gate_test.cpp
    net_gmfss_test.cpp
    neuflow_kernels_test.cpp
    neuflow_pieces_test.cpp
    net_hoist_test.cpp
    net_head_split_test.cpp
    net_output_trim_test.cpp
    net_measure_test.cpp
    net_ops_test.cpp
    net_passes_test.cpp
    net_presets_test.cpp
    artifact_purge_test.cpp
    net_profile_test.cpp
    net_rig.cpp
    fused_rig.cpp
    net_sums_test.cpp
    net_transpose_bench_test.cpp
    net_trial_guard_test.cpp
    net_tune_duel_test.cpp
    net_tune_memory_test.cpp
    net_tune_submit_test.cpp
    span_waves_bench_test.cpp
    net_tune_waves_test.cpp
    net_waves_test.cpp
    net_weights_columns_test.cpp
    drba_encoder_test.cpp
    drba_fused_chain_test.cpp
    drba_fused_test.cpp
    gmfss_flow_test.cpp
    gmfss_flow_tiles_test.cpp
    gmfss_ifnet_test.cpp
    gmfss_ops_test.cpp
    gmfss_poses_test.cpp
    gmfss_bench_test.cpp
    gmfss_pair_chain_test.cpp
    gmfss_pair_image_test.cpp
    gmfss_splats_test.cpp
    rife_fused_bench_test.cpp
    drba_fused_bench_test.cpp
    net_isa_audit_test.cpp
    table_capture_test.cpp
    rife_fused_chain_test.cpp
    tfix_encoder_test.cpp
    tfix_fused_chain_test.cpp
    tfix_fused_test.cpp
    tfix_head_test.cpp
    rife_encoder_test.cpp
    rife_fused_test.cpp
    ring_warp_test.cpp
    ../backend_cuda/conv_reference.cpp
    ../backend_cuda/gmflow_reference.cpp
    ../vk_compute/storage_image.cpp
    # The passes and the measurement of the player's verdict (gmfss_pair_image_test.cpp), without the player.
    ${PROJECT_SOURCE_DIR}/src/app/play/engines/kernel_verdict.cpp
    ${PROJECT_SOURCE_DIR}/src/app/play/engines/verdict_probes.cpp
    slice_ops_test.cpp
    matrix_shared_test.cpp
    spirv_shared.cpp
    stage_clock_test.cpp
    test_models.cpp
    vendor_runtime_test.cpp
    relay_rig.cpp
  # core: the SHA-256 of the real model of the references (core/sha256.h).
  DEPS kirari::lower kirari::kernels kirari::core kirari::onnx ${CMAKE_DL_LIBS}
  MAIN kirari_test_vulkan)

# The resident Convs with their lanes exchanged through shared memory (net_conv_resident_test.cpp): their parity
# on a CPU driver, whose subgroups are too narrow for the shipped modules. The Winograd on cooperative matrices
# with its products written out (net_conv_matrix_wino_test.cpp), the one by lanes with those of its group
# (net_conv_lane_wino_test.cpp) and the products of eight rows written out (net_conv_m8_test.cpp), for the same
# reason. So are the products of every kernel that has a form of net/matrix_form.h, under the name that it gives
# (matrix_forms, net_rig.h).
include(KirariSpirv)
set(shaders "${PROJECT_SOURCE_DIR}/src/gpu/vulkan/shaders")
kirari_add_spirv(kirari_vk_backend_tests
  NAMESPACE kirari::gpu::vk::test::spirv
  SHADERS shared_remains.comp
  NAMED
    "resident_emulated|${shaders}/net_conv_resident_f16.comp|KIRARI_RESIDENT_EMULATED,KIRARI_RESIDENT_DOT2,KIRARI_DOT2_GLSL"
    "resident_f16p_emulated|${shaders}/net_conv_resident_f16.comp|KIRARI_RESIDENT_EMULATED,KIRARI_RESIDENT_PACKED"
    "matrix_wino_emulated|${shaders}/net_conv_matrix_wino_f16.comp|KIRARI_MATRIX_EMULATED"
    "matrix_wino_acc16_emulated|${shaders}/net_conv_matrix_wino_f16.comp|KIRARI_MATRIX_EMULATED,KIRARI_MATRIX_ACC16"
    "window_emulated|${shaders}/net_conv_window_f16.comp|KIRARI_MATRIX_EMULATED"
    "window_acc16_emulated|${shaders}/net_conv_window_f16.comp|KIRARI_MATRIX_EMULATED,KIRARI_MATRIX_ACC16"
    "net_conv_ends_columns_c48_s0_emulated|${shaders}/net_conv_ends_columns.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=0,KIRARI_MATRIX_EMULATED"
    "net_conv_ends_columns_c48_s3_emulated|${shaders}/net_conv_ends_columns.comp|KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=3,KIRARI_MATRIX_EMULATED"
    "net_conv_ends_columns_c64_s0_emulated|${shaders}/net_conv_ends_columns.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=0,KIRARI_MATRIX_EMULATED"
    "net_conv_ends_columns_c64_s3_emulated|${shaders}/net_conv_ends_columns.comp|KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=3,KIRARI_MATRIX_EMULATED"
    "m8_emulated|${shaders}/net_conv_m8_f16.comp|KIRARI_M8_EMULATED"
    "lane_wino_emulated|${shaders}/net_conv_lane_wino_f16.comp|KIRARI_LANE_EMULATED,KIRARI_LANE_DOT2,KIRARI_DOT2_GLSL"
    "lane_wino_f16p_emulated|${shaders}/net_conv_lane_wino_f16.comp|KIRARI_LANE_EMULATED,KIRARI_LANE_PACKED"
    "net_conv_resident_matrix_f16_emulated|${shaders}/net_conv_resident_matrix_f16.comp|KIRARI_MATRIX_EMULATED"
    "net_conv_resident_matrix_acc16_emulated|${shaders}/net_conv_resident_matrix_f16.comp|KIRARI_MATRIX_EMULATED,KIRARI_MATRIX_ACC16"
    "net_conv_resident_wino_f16_emulated|${shaders}/net_conv_resident_wino_f16.comp|KIRARI_MATRIX_EMULATED"
    "net_conv_held_sums_f16_emulated|${shaders}/net_conv_held_sums_f16.comp|KIRARI_MATRIX_EMULATED"
    "net_conv_resident_wino_acc16_emulated|${shaders}/net_conv_resident_wino_f16.comp|KIRARI_MATRIX_EMULATED,KIRARI_MATRIX_ACC16"
    "net_conv_separable_columns_emulated|${shaders}/net_conv_separable_columns.comp|KIRARI_MATRIX_EMULATED"
    "net_conv_separable_f16_emulated|${shaders}/net_conv_separable_f16.comp|KIRARI_MATRIX_EMULATED"
    "drba_fused_encode_pixels_emulated|${shaders}/drba_fused_encode_rows.comp|KIRARI_MATRIX_EMULATED,KIRARI_GIVE_BY_SCRATCH"
    "drba_fused_encode_rows_emulated|${shaders}/drba_fused_encode_rows.comp|KIRARI_MATRIX_EMULATED"
    "drba_fused_found_matrix_emulated|${shaders}/drba_fused_found_matrix.comp|KIRARI_MATRIX_EMULATED"
    "drba_fused_glue_columns_emulated|${shaders}/drba_fused_glue_columns.comp|KIRARI_MATRIX_EMULATED"
    "drba_fused_glue_teams_emulated|${shaders}/drba_fused_glue_teams.comp|KIRARI_MATRIX_EMULATED"
    "gmfss_ifnet_entry_matrix_emulated|${shaders}/gmfss_ifnet_entry_matrix.comp|KIRARI_MATRIX_EMULATED"
    "gmfss_ifnet_tables_matrix_emulated|${shaders}/gmfss_ifnet_tables_matrix.comp|KIRARI_MATRIX_EMULATED"
    "rife_fused_encode_matrix_emulated|${shaders}/rife_fused_encode_matrix.comp|KIRARI_MATRIX_EMULATED"
    "rife_fused_encode_rows_emulated|${shaders}/rife_fused_encode_rows.comp|KIRARI_MATRIX_EMULATED"
    "rife_fused_glue_matrix_emulated|${shaders}/rife_fused_glue_matrix.comp|KIRARI_MATRIX_EMULATED"
    "rife_fused_motion_matrix_emulated|${shaders}/rife_fused_motion_matrix.comp|KIRARI_MATRIX_EMULATED"
    "rife_fused_tables_matrix_emulated|${shaders}/rife_fused_tables_matrix.comp|KIRARI_MATRIX_EMULATED"
    "tfix_fused_encode_rows_emulated|${shaders}/tfix_fused_encode_rows.comp|KIRARI_MATRIX_EMULATED"
    "tfix_fused_entry_matrix_emulated|${shaders}/tfix_fused_entry_matrix.comp|KIRARI_MATRIX_EMULATED"
    "tfix_fused_head_columns_emulated|${shaders}/tfix_fused_head_matrix.comp|KIRARI_MATRIX_EMULATED,KIRARI_HEAD_COLUMNS"
    "tfix_fused_head_matrix_emulated|${shaders}/tfix_fused_head_matrix.comp|KIRARI_MATRIX_EMULATED"
    "tfix_fused_head_teams_emulated|${shaders}/tfix_fused_head_teams.comp|KIRARI_MATRIX_EMULATED"
    "net_conv_relay_c64_emulated|${shaders}/net_conv_relay.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=64"
    "net_conv_relay_c48_emulated|${shaders}/net_conv_relay.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=48"
    "net_conv_relay_end_c48_emulated|${shaders}/net_conv_relay.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=48,KIRARI_RELAY_GATE"
    "net_conv_relay_c64_planes_emulated|${shaders}/net_conv_relay.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=64,KIRARI_RELAY_PLANES"
    "net_conv_relay_c48_planes_emulated|${shaders}/net_conv_relay.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=48,KIRARI_RELAY_PLANES"
    "net_conv_block_end_c64_emulated|${shaders}/net_conv_block_end.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=64"
    "net_conv_block_end_c48_emulated|${shaders}/net_conv_block_end.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=48"
    "net_conv_ends_c64_s0_emulated|${shaders}/net_conv_ends.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=0"
    "net_conv_ends_c64_s3_emulated|${shaders}/net_conv_ends.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=64,KIRARI_ENDS_SOURCES=3"
    "net_conv_ends_c48_s0_emulated|${shaders}/net_conv_ends.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=0"
    "net_conv_ends_c48_s3_emulated|${shaders}/net_conv_ends.comp|KIRARI_MATRIX_EMULATED,KIRARI_RELAY_CHANNELS=48,KIRARI_ENDS_SOURCES=3")

# Reference outputs per model (vendor_runtime_test.cpp): recorded under the build folder, then compared with
# the Vulkan engine when its hardware is there. KIRARI_SPAN_MODEL: AnimeJaNai's real SPAN installed on the
# machine, read in place; absent, only the synthetic models serve.
set(KIRARI_SPAN_MODEL "${KIRARI_ANIMEJANAI_ONNX_DIR}/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
    CACHE FILEPATH "AnimeJaNai SPAN ×2 model for the runtime tests")
# The player's RIFE folder (rife_v4.22_lite.onnx, rife_v4.25.onnx), read in place by the hidden test
# [.rife_fused]: the fused chain against the whole RIFE, both on the Vulkan backend.
set(KIRARI_RIFE_MODEL_DIR "${KIRARI_MODELS_DIR}" CACHE PATH "Folder of the player's RIFE ONNX (hidden test [.rife_fused])")
# GMFSS's pair (gmfss_fortuna_union_pair.onnx, tools/gmfss/export_gmfss.py), read in place by
# net_gmfss_test.cpp. tools/release/fetch-models.sh stores it with the RIFE models; without it in that place,
# the "gmfss" neighbour of this folder, in the order the player searches
# (src/app/play/engines/gmfss_model.cpp).
set(_kirari_gmfss_default "${KIRARI_MODELS_DIR}")
get_filename_component(_kirari_gmfss_parent "${KIRARI_MODELS_DIR}" DIRECTORY)
if(NOT EXISTS "${KIRARI_MODELS_DIR}/gmfss_fortuna_union_pair.onnx" AND IS_DIRECTORY "${_kirari_gmfss_parent}/gmfss")
  set(_kirari_gmfss_default "${_kirari_gmfss_parent}/gmfss")
endif()
set(KIRARI_GMFSS_MODEL_DIR "${_kirari_gmfss_default}" CACHE PATH "Folder of the GMFSS ONNX graphs")
# The shipped ArtCNN models are stored in the repository (190 and 51 KB): read in place by
# net_artcnn_test.cpp.
target_compile_definitions(kirari_vk_backend_tests PRIVATE
  KIRARI_ARTCNN_MODEL_DIR="${PROJECT_SOURCE_DIR}/tools/upscale/models"
  KIRARI_RIFE_MODEL_DIR="${KIRARI_RIFE_MODEL_DIR}"
  KIRARI_TFIX_MODEL_DIR="${KIRARI_TFIX_MODEL_DIR}"
  KIRARI_GMFSS_MODEL_DIR="${KIRARI_GMFSS_MODEL_DIR}"
  KIRARI_TEST_BACKEND="$<TARGET_FILE:kirari_backend_vulkan>"
  KIRARI_TEST_FAKE_BACKEND="$<TARGET_FILE:kirari_vk_backend_fake>"
  KIRARI_TEST_REFERENCE_DIR="${CMAKE_CURRENT_BINARY_DIR}/reference"
  KIRARI_SPAN_MODEL="${KIRARI_SPAN_MODEL}"
  $<$<BOOL:${KIRARI_SPIRV_OPT}>:KIRARI_SPIRV_OPT_FOUND>)
add_dependencies(kirari_vk_backend_tests kirari_backend_vulkan kirari_vk_backend_fake)

# The hidden tests of the Vulkan fallback on the real card: fused RIFE, DistilDRBA and TemporalFix against the
# whole engine, the GMFSS pair against the interpreter, RIFE's profile and the convolution sums (`ctest -L
# gpu`, see tests/CMakeLists.txt), and the variants that need cooperative matrices (coopmat),
# which lavapipe lacks. The benches stay manual (tools/ci/check-hidden-tests.py names them).
kirari_add_hardware_tests(kirari_vk_backend_tests gpu 3600 rife_fused drba_fused tfix_fused gmfss_pair rife_profile artcnn_profile span_profile sums coopmat)
