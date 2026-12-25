# The HDR grade: grade_params decisions (without a GPU) and hooks rendered by libplacebo ([gpu], skipped
# without a Vulkan device, under the validation layer of tests/support).
kirari_add_unit_tests(render SOURCES cube_lut_test.cpp shaders_test.cpp display_model_test.cpp grade_params_test.cpp grade_gpu_test.cpp grade_gpu_anime_test.cpp grade_chain_gpu_test.cpp emitters_gpu_test.cpp gamut_widening_test.cpp grade_axis_test.cpp grade_pass_gpu_test.cpp grade_vivid_gpu_test.cpp passes_measure_test.cpp grade_before_warp_test.cpp output_tune_test.cpp sharpen_gpu_test.cpp film_grain_gpu_test.cpp flash_dim_gpu_test.cpp graded_frame_gpu_test.cpp anime4k_test.cpp anime4k_gpu_test.cpp
  DEPS kirari::dep::placebo kirari::dep::vulkan kirari::kernels kirari::core_os
  MAIN kirari_test_vulkan)
# The shipped LUTs (data/luts), read by the tests of the complete grade chain.
target_compile_definitions(kirari_render_tests PRIVATE KIRARI_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
