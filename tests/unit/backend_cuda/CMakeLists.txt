# The backend loads by dlopen, as the player loads it: the test does not link it. KIRARI_SPAN_MODEL:
# AnimeJaNai's SPAN model installed on the machine, read in place (never copied into the repository); absent,
# the test that runs it SKIPs.
set(KIRARI_SPAN_MODEL "${KIRARI_ANIMEJANAI_ONNX_DIR}/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
    CACHE FILEPATH "AnimeJaNai SPAN ×2 model for the CUDA module test")
# KIRARI_RIFE_MODEL_DIR: the player's RIFE folder (rife_v4.25.onnx, rife_v4.22_lite.onnx), read in place by
# the hidden test [.rife_fused].
set(KIRARI_RIFE_MODEL_DIR "${KIRARI_MODELS_DIR}" CACHE PATH "Folder of the player's RIFE ONNX (hidden test [.rife_fused])")
# The module's pieces tested alone (backend_parts_test.cpp): compiled here, since the module is not linked.
set(kirari_cuda_src "${PROJECT_SOURCE_DIR}/src/gpu/nvidia")
add_executable(kirari_backend_cuda_tests artcnn_native_test.cpp artcnn_plan_test.cpp artcnn_stream_test.cpp backend_fixture.cpp backend_motion_test.cpp conv_reference.cpp
  cross_bench_test.cpp cross_parity.cpp cross_parity_gmfss_test.cpp cross_parity_rife_test.cpp cross_parity_temporal_test.cpp backend_pan_test.cpp backend_parts_test.cpp backend_test.cpp card_images.cpp cuda_status_test.cpp down_conv_test.cpp drba_fused_test.cpp encoder_test.cpp export_test.cpp frame_stats_test.cpp gmflow_backbone_test.cpp gmflow_convex_test.cpp gmflow_matching_test.cpp gmflow_native_test.cpp gmflow_reference.cpp gmfss_ifnet_test.cpp gmfss_native_test.cpp gmfss_poses_test.cpp gmfss_test.cpp
  ingest_chroma_test.cpp interpolation_rig.cpp neuflow_reference.cpp neuflow_test.cpp ordered_reductions_test.cpp plain_conv_test.cpp residual_chain_test.cpp resident_conv_test.cpp rife_fused_encode_test.cpp rife_fused_test.cpp separable_conv_test.cpp span_native_test.cpp tfix_fused_test.cpp tfix_kernels_test.cpp
  ${kirari_cuda_src}/sched/gpu_timing.cpp ${kirari_cuda_src}/io/host_upload.cpp ${kirari_cuda_src}/sched/activations.cpp ${kirari_cuda_src}/nets/image_key.cpp
  # GMFlow's transformer (gmflow_native_test.cpp), GMFSS's IFNet (gmfss_ifnet_test.cpp).
  ${kirari_cuda_src}/nets/gmflow/global_net.cpp ${kirari_cuda_src}/nets/gmflow/transformer_net.cpp
  ${kirari_cuda_src}/nets/gmfss/ifnet_native.cpp ${kirari_cuda_src}/nets/rife/trunk.cpp
  # The measurement and the passes of the native kernels' verdict, taken over by the cross parity without
  # linking the player.
  ${PROJECT_SOURCE_DIR}/src/app/play/engines/kernel_verdict.cpp
  ${PROJECT_SOURCE_DIR}/src/app/play/engines/verdict_probes.cpp)
target_link_libraries(kirari_backend_cuda_tests PRIVATE
  kirari::gpu kirari::cuda_fused_keys kirari::lower kirari::gpu_span_fp8 kirari::gpu_span_fp8_onnx kirari::kernels kirari::media kirari::onnx kirari::core kirari::core_log kirari_backend_cuda_kernels kirari::dep::cudart ${CMAKE_DL_LIBS} Catch2::Catch2WithMain)
target_compile_definitions(kirari_backend_cuda_tests PRIVATE
  KIRARI_BACKEND_CUDA="$<TARGET_FILE:kirari_backend_cuda>"
  KIRARI_TEST_CACHE_DIR="${CMAKE_CURRENT_BINARY_DIR}/engines"
  KIRARI_SPAN_MODEL="${KIRARI_SPAN_MODEL}"
  KIRARI_ARTCNN_MODEL_DIR="${PROJECT_SOURCE_DIR}/tools/upscale/models"
  KIRARI_RIFE_MODEL_DIR="${KIRARI_RIFE_MODEL_DIR}"
  KIRARI_TFIX_MODEL_DIR="${KIRARI_TFIX_MODEL_DIR}"
  KIRARI_PARITY_REPORT="${CMAKE_CURRENT_BINARY_DIR}/parity.tsv")
add_dependencies(kirari_backend_cuda_tests kirari_backend_cuda)
# The cross parity (cross_parity.h) also loads the Vulkan module, its reference; absent, it is skipped.
if(TARGET kirari_backend_vulkan)
  target_compile_definitions(kirari_backend_cuda_tests PRIVATE KIRARI_BACKEND_VULKAN="$<TARGET_FILE:kirari_backend_vulkan>")
  add_dependencies(kirari_backend_cuda_tests kirari_backend_vulkan)
else()
  target_compile_definitions(kirari_backend_cuda_tests PRIVATE KIRARI_BACKEND_VULKAN="")
endif()
kirari_set_warnings(kirari_backend_cuda_tests)
# Labelled cuda: the Linux hardware report (linux-prefix-cuda-hardware) runs these visible CUDA cases too
# (ingestion, ring writes, reductions, export), not only the hidden groups.
catch_discover_tests(kirari_backend_cuda_tests TEST_PREFIX "backend_cuda: " DISCOVERY_MODE PRE_TEST PROPERTIES LABELS cuda)

# The hidden tests that judge quality on the real card: fused RIFE's kept encoding, fused TemporalFix's
# windows, the CUDA cross parity against the Vulkan reference (RIFE, DistilDRBA, TemporalFix, GMFSS; also run
# by "parity: native nodes", which takes all of [parity]). `ctest -L nvidia` runs them all before a tag (see
# tests/CMakeLists.txt). Without a model or an image (CMake variables above), a group is skipped with its
# reason.
kirari_add_hardware_tests(kirari_backend_cuda_tests nvidia 3600 rife_fused tfix_fused cross_parity)
# Per-node parity (node_parity.h): each native kernel against its reference, under an NMSE threshold, in a
# single launch; the parity.tsv report tracks the margins. `ctest -L parity` on a CUDA machine.
if(KIRARI_HARDWARE_TESTS)
  kirari_hardware_reporter(reporter "parity: native nodes")
  add_test(NAME "parity: native nodes" COMMAND kirari_backend_cuda_tests "[parity]" ${reporter})
  set_tests_properties("parity: native nodes" PROPERTIES LABELS "nvidia;parity" TIMEOUT 3600 RUN_SERIAL TRUE)
  if(NOT KIRARI_HARDWARE_TESTS_STRICT)
    set_tests_properties("parity: native nodes" PROPERTIES SKIP_RETURN_CODE 4)
  endif()
  # The margins of this run only: the report is appended to case by case, so it is emptied before the hardware
  # tests (a ctest fixture, pulled in by any of them) and attached to the hardware report as it stands.
  add_test(NAME "parity: empty the backend_cuda margins" COMMAND "${CMAKE_COMMAND}" -E rm -f
           "${CMAKE_CURRENT_BINARY_DIR}/parity.tsv")
  set_tests_properties("parity: empty the backend_cuda margins" PROPERTIES FIXTURES_SETUP backend_cuda_parity)
  set_tests_properties("parity: native nodes" "nvidia: kirari_backend_cuda_tests rife_fused"
                       "nvidia: kirari_backend_cuda_tests tfix_fused" "nvidia: kirari_backend_cuda_tests cross_parity"
                       PROPERTIES FIXTURES_REQUIRED backend_cuda_parity)
endif()
