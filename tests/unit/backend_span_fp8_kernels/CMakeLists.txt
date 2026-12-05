# Noyaux CUTLASS du SPAN FP8 seuls (étape 3.1 du plan NVIDIA) : aucune ligne au-delà de M lue ni écrite, aux tailles
# dont la dernière tuile de 128 lignes déborde ; l'épilogue de to_pixel écrit l'anneau au bit près de write_rgba16
# (étape 3.4a) ; un modèle à 48 canaux calculé en 48 suit le calcul en 64 (kKernelsVersion 4) ; l'abandon des lignes
# mortes dans le L2 (--span-l2-discard) garde la sortie au bit près. Construit avec
# KIRARI_WITH_SPAN_FP8 ; sans GPU sm 8.9, chaque test se SKIP.
add_executable(kirari_span_fp8_kernel_tests span_fp8_kernel_test.cpp span_fp8_48_test.cpp span_l2_discard_test.cpp)
target_include_directories(kirari_span_fp8_kernel_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(kirari_span_fp8_kernel_tests PRIVATE
  kirari::gpu_span_fp8 kirari_backend_span_net kirari_backend_cuda_kernels kirari::dep::cudart
  Catch2::Catch2WithMain)
target_compile_definitions(kirari_span_fp8_kernel_tests PRIVATE KIRARI_PARITE_REPORT="${CMAKE_CURRENT_BINARY_DIR}/parite.tsv")
kirari_set_warnings(kirari_span_fp8_kernel_tests)
catch_discover_tests(kirari_span_fp8_kernel_tests TEST_PREFIX "span_fp8_kernels: " DISCOVERY_MODE PRE_TEST)
# La parité du SPAN FP16 natif (node_parity.h), avec celle des autres nœuds : `ctest -L parite`.
if(KIRARI_HARDWARE_TESTS)
  add_test(NAME "parite: span natif" COMMAND kirari_span_fp8_kernel_tests "[parite]")
  set_tests_properties("parite: span natif" PROPERTIES LABELS "nvidia;parite" TIMEOUT 600 RUN_SERIAL TRUE)
endif()
