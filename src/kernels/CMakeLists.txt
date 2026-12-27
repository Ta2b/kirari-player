# kernels: kernel specification (spec.h) and FP32 CPU reference (ref/), the ground truth of the CUDA, GLSL and
# Metal ports. The reference serves the tests and goldens, but part of ref/ is production code, linked into
# the shipped binaries: the half float of ref/half.h (lower, Vulkan, CUDA: round like the kernels), the image
# analysis of ref/frame_stats.h (the shot pre-analysis, shot_probe.cpp, and the measurements drawn from the
# kernel's counts), and, from ref/resample.h, compute_weights and Weights (the chroma tables of CUDA
# ingestion, gpu/nvidia/io/ingest_chroma.cpp, of export and of Vulkan ingestion). frame_stats calls
# ref/transfer.cpp. Changing these functions changes the player; the rest of ref/ (color, detect, rife, the
# fused networks, warp) is only read by the tests, but fixes the contract the ports must follow. Leaf of the
# graph: depends on nothing.
kirari_add_module(kernels
  SOURCES
    glsl.cpp
    ref/color.cpp
    ref/deband.cpp
    ref/detect.cpp
    ref/drba_fused.cpp
    ref/frame_stats.cpp
    ref/gmfss.cpp
    ref/gmfss_poses.cpp
    ref/gmfss_ifnet.cpp
    ref/graph_ops.cpp
    ref/half.cpp
    ref/resample.cpp
    ref/rife.cpp
    ref/rife_fused.cpp
    ref/tfix_fused.cpp
    ref/transfer.cpp
    ref/warp.cpp
    ref/warp_pan.cpp)

# The reference never contracts a × b + c into an FMA: its roundings are those written in spec.h. PRIVATE: the
# inline formulas of spec/ are evaluated in the file that calls them, and each spec/ header opens its own
# region without contraction there (spec/fp_off_begin.h), without imposing the option on the rest of the
# player. C++ only: nvcc refuses the option, and the CUDA ports follow their own settings. MSVC does not
# contract under /fp:precise.
if(NOT MSVC)
  target_compile_options(kirari_kernels PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

# GLSL header of the spec.h constants, for the Vulkan engine's shaders:
#   #include "kirari_kernels_spec.glsl", with the KIRARI_KERNELS_GLSL_DIR folder as -I of glslc.
add_executable(kirari_kernels_glsl glsl_main.cpp)
target_link_libraries(kirari_kernels_glsl PRIVATE kirari::kernels)
kirari_set_warnings(kirari_kernels_glsl)

set(KIRARI_KERNELS_GLSL_DIR "${CMAKE_CURRENT_BINARY_DIR}/glsl"
    CACHE INTERNAL "Folder of the GLSL header generated from kernels/spec.h")
add_custom_command(
  OUTPUT "${KIRARI_KERNELS_GLSL_DIR}/kirari_kernels_spec.glsl"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${KIRARI_KERNELS_GLSL_DIR}"
  COMMAND kirari_kernels_glsl "${KIRARI_KERNELS_GLSL_DIR}/kirari_kernels_spec.glsl"
  DEPENDS kirari_kernels_glsl
  COMMENT "Constants of kernels/spec.h for GLSL"
  VERBATIM)
add_custom_target(kirari_kernels_glsl_header ALL DEPENDS "${KIRARI_KERNELS_GLSL_DIR}/kirari_kernels_spec.glsl")
