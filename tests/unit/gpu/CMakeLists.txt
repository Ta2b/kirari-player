# gpu contracts: backend interface and chain kernels, without a GPU (conv_stream_test: the schedule of the
# streaming shape of the native convolutions, and the kernel replayed on the host in FP16).
kirari_add_unit_tests(gpu
  SOURCES card_rules_test.cpp graph_book_test.cpp backend_test.cpp conv_stream_test.cpp cuda_fused_keys_test.cpp span_band_plan_test.cpp
    lanes_test.cpp gpu_profile_test.cpp guarded_relay_test.cpp fused_trial_refusal_test.cpp trial_bits_test.cpp
    tfix_plan_test.cpp drba_dedicated_test.cpp gmfss_stage_test.cpp
  DEPS kirari::media kirari::cuda_fused_keys kirari::kernels)
# guarded_relay_test.cpp reads the boundary headers.
target_compile_definitions(kirari_gpu_tests PRIVATE KIRARI_GPU_SOURCE_DIR="${PROJECT_SOURCE_DIR}/src/gpu")

# The fingerprint of the boundary headers follows an added virtual, not a comment.
add_test(NAME "gpu: the boundary fingerprint changes with a virtual, not with a comment"
         COMMAND ${CMAKE_COMMAND} -DSOURCE=${PROJECT_SOURCE_DIR} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/boundary_hash
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/boundary_hash_test.cmake)
