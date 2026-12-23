# The native FP16 SPAN's kernels alone: nothing is read or written beyond the work zone and the output,
# to_pixel's epilogue writes the ring to the bit of write_rgba16, the network follows the FP16 reference
# (nets/span/ref.h). Without a GPU on which the player enables the native FP16 SPAN
# (SpanFp8Net::supported_fp16_device), each test SKIPs.
add_executable(kirari_span_native_kernel_tests span_native_kernel_test.cpp span_native16_test.cpp)
target_include_directories(kirari_span_native_kernel_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_span_native_kernel_tests PRIVATE
  kirari::gpu_span_fp8 kirari_backend_span_net kirari_backend_span_ref kirari_backend_cuda_kernels kirari::dep::cudart
  Catch2::Catch2WithMain)
target_compile_definitions(kirari_span_native_kernel_tests PRIVATE KIRARI_PARITY_REPORT="${CMAKE_CURRENT_BINARY_DIR}/parity.tsv")
kirari_set_warnings(kirari_span_native_kernel_tests)
# Labelled cuda, like backend_cuda's cases: the Linux hardware report runs them.
catch_discover_tests(kirari_span_native_kernel_tests TEST_PREFIX "span_native_kernels: " DISCOVERY_MODE PRE_TEST
                     PROPERTIES LABELS cuda)
# The parity of the native FP16 SPAN (node_parity.h), with that of the other nodes: `ctest -L parity`.
if(KIRARI_HARDWARE_TESTS)
  kirari_hardware_reporter(reporter "parity: native span")
  add_test(NAME "parity: native span" COMMAND kirari_span_native_kernel_tests "[parity]" ${reporter})
  set_tests_properties("parity: native span" PROPERTIES LABELS "nvidia;parity" TIMEOUT 600 RUN_SERIAL TRUE)
  # Outside strict mode, a card without the native FP16 SPAN skips (Catch2's code 4) instead of failing, like
  # "parity: native nodes".
  if(NOT KIRARI_HARDWARE_TESTS_STRICT)
    set_tests_properties("parity: native span" PROPERTIES SKIP_RETURN_CODE 4)
  endif()
  add_test(NAME "parity: empty the native span margins" COMMAND "${CMAKE_COMMAND}" -E rm -f
           "${CMAKE_CURRENT_BINARY_DIR}/parity.tsv")
  set_tests_properties("parity: empty the native span margins" PROPERTIES FIXTURES_SETUP span_native_parity)
  set_tests_properties("parity: native span" PROPERTIES FIXTURES_REQUIRED span_native_parity)
endif()
