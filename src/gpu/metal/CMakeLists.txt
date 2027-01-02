# Native Metal 3/4 backend for Apple Silicon (M1-M5).
# Built as a runtime-loaded plugin (kirari_backend_metal.so) alongside kirari_metal.metallib so Metal
# appears next to Vulkan in the Backend selector on macOS.

if(NOT APPLE)
  message(FATAL_ERROR "kirari_backend_metal requires macOS / Apple Silicon")
endif()

enable_language(OBJCXX)

set(metal_shaders
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv_simdgroup_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv_1x1_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv_dot4_i8_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/depthwise_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/winograd_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ops_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv_extra_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/io_f16.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fused_glue_f16.metal")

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

add_custom_target(kirari_metal_lib DEPENDS "${metallib}")

add_library(kirari_backend_metal MODULE
  metal_backend.mm
  entry.mm)
add_dependencies(kirari_backend_metal kirari_metal_lib)

set_target_properties(kirari_backend_metal PROPERTIES
  PREFIX ""
  SUFFIX ".so"
  OBJCXX_STANDARD 23
  OBJCXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
  KIRARI_METALLIB "${metallib}")

target_compile_options(kirari_backend_metal PRIVATE -fobjc-arc)
target_compile_definitions(kirari_backend_metal PRIVATE VK_NO_PROTOTYPES)
target_include_directories(kirari_backend_metal PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(kirari_backend_metal PRIVATE
  kirari::gpu
  kirari::kernels
  kirari::lower
  kirari::onnx
  kirari::core
  kirari::core_log
  kirari::dep::vulkan
  "-framework Metal"
  "-framework Foundation"
  "-framework CoreVideo")
