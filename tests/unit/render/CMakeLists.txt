# Le grade HDR : décisions de grade_params (sans GPU) et hooks rendus par libplacebo ([gpu], sautés
# sans appareil Vulkan, sous la couche de validation de tests/support).
kirari_add_unit_tests(render SOURCES cube_lut_test.cpp shaders_test.cpp display_model_test.cpp grade_params_test.cpp grade_gpu_test.cpp grade_gpu_anime_test.cpp grade_gpu_effects_test.cpp grade_gpu_trials_test.cpp grade_chain_gpu_test.cpp look_table_gpu_test.cpp grade_before_warp_test.cpp output_tune_test.cpp emitters_test.cpp sharpen_gpu_test.cpp film_grain_gpu_test.cpp anime4k_test.cpp anime4k_gpu_test.cpp
  DEPS kirari::dep::placebo kirari::dep::vulkan kirari::kernels kirari::core_os
  MAIN kirari_test_vulkan)
# Les LUT livrées (data/luts), lues par les tests de la chaîne complète du grade.
target_compile_definitions(kirari_render_tests PRIVATE KIRARI_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
# La référence des émetteurs (A5) n'a pas d'appelant dans le lecteur (B41-05) : son code vit hors de la
# bibliothèque render, compilé avec ses tests seulement. tools/grade/emitters en garde la version numpy.
target_sources(kirari_render_tests PRIVATE "${CMAKE_SOURCE_DIR}/src/render/emitters.cpp")
