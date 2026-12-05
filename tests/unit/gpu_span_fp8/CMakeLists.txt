# Test caché [.span_b5f48] (étape 3.2a) : la structure du SPAN b5f48 d'AnimeJaNai, imprimée ; vide ou absent, SKIP.
set(KIRARI_SPAN_B5F48_MODEL "${KIRARI_ANIMEJANAI_ONNX_DIR}/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
    CACHE FILEPATH "SPAN b5f48 d'AnimeJaNai (test caché [.span_b5f48])")
kirari_add_unit_tests(gpu_span_fp8 SOURCES forward_test.cpp onnx_weights_test.cpp package_test.cpp
  DEPS kirari::gpu_span_fp8_onnx)
target_compile_definitions(kirari_gpu_span_fp8_tests PRIVATE KIRARI_SPAN_B5F48_MODEL="${KIRARI_SPAN_B5F48_MODEL}")

# Le test caché qui lit le SPAN installé sur le poste (B40-02) : `ctest -L models`. Sans le modèle (variable CMake
# ci-dessus), il se saute avec sa raison.
kirari_add_hardware_tests(kirari_gpu_span_fp8_tests models 600 span_b5f48)
