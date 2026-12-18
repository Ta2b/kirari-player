# The native FP16 SPAN's kernels alone: nothing is read or written beyond the work zone and the output,
# to_pixel's epilogue writes the ring to the bit of write_rgba16, the network follows the FP16 reference
# (nets/span/ref.h). Without a GPU on which the player enables the native FP16 SPAN
# (SpanFp8Net::supported_fp16_device), each test SKIPs.
add_executable(kirari_span_native_kernel_tests span_native_kernel_test.cpp span_native16_test.cpp)
target_include_directories(kirari_span_native_kernel_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_span_native_kernel_tests PRIVATE
  kirari::gpu_span_fp8 kirari_backend_span_net kirari_backend_span_ref kirari_backend_cuda_kernels kirari::dep::cudart
  Catch2::Catch2WithMain)
target_compile_definitions(kirari_span_native_kernel_tests PRIVATE KIRARI_PARITE_REPORT="${CMAKE_CURRENT_BINARY_DIR}/parite.tsv")
kirari_set_warnings(kirari_span_native_kernel_tests)
catch_discover_tests(kirari_span_native_kernel_tests TEST_PREFIX "span_native_kernels: " DISCOVERY_MODE PRE_TEST)
# The parity of the native FP16 SPAN (node_parity.h), with that of the other nodes: `ctest -L parite`.
if(KIRARI_HARDWARE_TESTS)
  add_test(NAME "parite: span natif" COMMAND kirari_span_native_kernel_tests "[parite]")
  set_tests_properties("parite: span natif" PROPERTIES LABELS "nvidia;parite" TIMEOUT 600 RUN_SERIAL TRUE)
endif()
