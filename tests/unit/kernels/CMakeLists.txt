kirari_add_unit_tests(kernels
  SOURCES
    color_test.cpp
    deband_test.cpp
    detect_test.cpp
    dither_test.cpp
    distil_drba_test.cpp
    glsl_test.cpp
    gmfss_test.cpp
    gmfss_poses_test.cpp
    drba_fused_test.cpp
    half_test.cpp
    parity_test.cpp
    resample_test.cpp
    rife_fused_test.cpp
    rife_test.cpp
    ring_pack_test.cpp
    tfix_fused_test.cpp
    tolerance_test.cpp
    transfer_test.cpp
    frame_stats_test.cpp
    warp_test.cpp
    warp_pan_test.cpp)

# The shaders that read the generated GLSL constants (glsl_test.cpp).
target_compile_definitions(kirari_kernels_tests PRIVATE KIRARI_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")

# The tests evaluate the constexpr formulas of spec.h with the reference's roundings: kirari_add_unit_tests
# gives them -ffp-contract=off. The simulated FMA ports call std::fma.

# The generated GLSL header is compiled with glslc, found when the player is built.
if(KIRARI_GLSLC)
  add_test(NAME "kernels: the GLSL header of spec.h compiles with glslc"
    COMMAND "${KIRARI_GLSLC}" -fshader-stage=compute -I "${KIRARI_KERNELS_GLSL_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/spec_check.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/spec_check.spv")
endif()
