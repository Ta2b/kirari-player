# gpu: execution of the Plan, output ring, compute streams. GPU thread. The CUDA and Vulkan backends are
# libraries loaded at run time. Weight package of the integer SPAN (pure C++); its native kernels are in
# nvidia/.
add_subdirectory(span_fp8)
if(KIRARI_WITH_CUDA)
  add_subdirectory(nvidia)
endif()
option(KIRARI_WITH_METAL "Build native Metal 3/4 backend on Apple Silicon" ${APPLE})
if(APPLE AND KIRARI_WITH_METAL)
  add_subdirectory(metal)
endif()

kirari_add_module(gpu DEPS kirari::core kirari::core_log kirari::kernels)

# The fingerprint of the boundary headers (cmake/BoundaryHash.cmake), recomputed when one of them changes.
include(BoundaryHash)
list(TRANSFORM KIRARI_BOUNDARY_HEADERS PREPEND "${PROJECT_SOURCE_DIR}/" OUTPUT_VARIABLE kirari_boundary_files)
kirari_boundary_hash(kirari_boundary ${kirari_boundary_files})
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${kirari_boundary_files})
# Written into a header that only gpu/backend.h reads, rewritten only when it changes: set as a definition on
# kirari::gpu, it changed the command line of the 543 units that link it, at every edit of the boundary.
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/gpu/boundary_hash.h"
     CONTENT "// Written by src/gpu/CMakeLists.txt: the boundary fingerprint (cmake/BoundaryHash.cmake).\n#pragma once\n#define KIRARI_BOUNDARY_HASH 0x${kirari_boundary}ULL\n")
target_include_directories(kirari_gpu INTERFACE "${CMAKE_CURRENT_BINARY_DIR}/generated")

# Vulkan compute base (vk_compute), under vulkan/compute.
add_subdirectory(vulkan)
# The Artifact keys of the CUDA backend's fused engines, in pure C++: tested without CUDA.
kirari_add_module(cuda_fused_keys SOURCES nvidia/verdict/keys.cpp DEPS kirari::kernels PRIVATE_DEPS kirari::core_types)
