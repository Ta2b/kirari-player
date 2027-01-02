# Native Metal 3/4 backend for Apple Silicon (M1-M5).
# Opt-in on macOS via -DKIRARI_WITH_METAL=ON (docs/metal-backend-plan.md).

if(NOT APPLE)
  message(FATAL_ERROR "kirari_backend_metal requires macOS / Apple Silicon")
endif()

enable_language(OBJCXX)

set(metal_shaders
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv_simdgroup_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv_dot4_i8_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/depthwise_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/winograd_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ops_f16.metal")

set(metal_airs "")
foreach(shader IN LISTS metal_shaders)
  get_filename_component(name "${shader}" NAME_WE)
  set(air "${CMAKE_CURRENT_BINARY_DIR}/${name}.air")
  add_custom_command(
    OUTPUT "${air}"
    COMMAND xcrun -sdk macosx metal -O2 -std=metal3.1 -c "${shader}" -o "${air}"
    DEPENDS "${shader}"
    COMMENT "Metal AIR ${name}")
  list(APPEND metal_airs "${air}")
endforeach()

set(metallib "${CMAKE_CURRENT_BINARY_DIR}/kirari_metal.metallib")
add_custom_command(
  OUTPUT "${metallib}"
  COMMAND xcrun -sdk macosx metallib ${metal_airs} -o "${metallib}"
  DEPENDS ${metal_airs}
  COMMENT "Metal library kirari_metal.metallib")

add_library(kirari_backend_metal SHARED
  metal_backend.mm
  "${metallib}")

set_target_properties(kirari_backend_metal PROPERTIES
  OBJCXX_STANDARD 20
  OBJCXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)

target_include_directories(kirari_backend_metal PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_metal PRIVATE
  "-framework Metal"
  "-framework Foundation"
  "-framework CoreVideo")
