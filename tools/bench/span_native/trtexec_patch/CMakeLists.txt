cmake_minimum_required(VERSION 3.31)
project(KirariTrtexecReference LANGUAGES CXX CUDA)

# Construire uniquement le CLI public NVIDIA, avec les bibliothèques exactes de
# la version testée. Le paquet RTX/Ada local n'a pas besoin des autres runtimes.
set(TRT_OSS_SOURCE "" CACHE PATH "Sources NVIDIA du même tag que le runtime")
set(TRT_PACKAGE "" CACHE PATH "Paquet TensorRT correspondant")
set(NLOHMANN_JSON_INCLUDE_DIRS "" CACHE PATH "En-tête nlohmann/json v3.11.3")
foreach(required IN ITEMS TRT_OSS_SOURCE TRT_PACKAGE NLOHMANN_JSON_INCLUDE_DIRS)
  if(NOT IS_DIRECTORY "${${required}}")
    message(FATAL_ERROR "${required} doit désigner un dossier existant")
  endif()
endforeach()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(tensorrt_headers INTERFACE)
target_include_directories(tensorrt_headers INTERFACE "${TRT_PACKAGE}/include")
add_library(tensorrt SHARED IMPORTED GLOBAL)
set_target_properties(tensorrt PROPERTIES IMPORTED_LOCATION "${TRT_PACKAGE}/lib/libnvinfer.so"
  INTERFACE_INCLUDE_DIRECTORIES "${TRT_PACKAGE}/include")
add_library(nvonnxparser SHARED IMPORTED GLOBAL)
set_target_properties(nvonnxparser PROPERTIES IMPORTED_LOCATION "${TRT_PACKAGE}/lib/libnvonnxparser.so"
  INTERFACE_INCLUDE_DIRECTORIES "${TRT_PACKAGE}/include")
add_library(trt_global_definitions INTERFACE)
target_compile_definitions(trt_global_definitions INTERFACE TRT_WINML=0 ENABLE_UNIFIED_BUILDER=0
  TRT_BUILD_ONNX_PARSER=1)
target_include_directories(trt_global_definitions INTERFACE ${CUDAToolkit_INCLUDE_DIRS})
set(TRT_BUILD_TESTING OFF)
set(TRT_BUILD_SAMPLES_LINK_STATIC_TRT OFF)

add_subdirectory("${TRT_OSS_SOURCE}/shared" shared)
add_subdirectory("${TRT_OSS_SOURCE}/samples/trtexecCommon" trtexecCommon)
add_executable(trtexec "${TRT_OSS_SOURCE}/samples/trtexec/trtexec_main.cpp"
  "${TRT_OSS_SOURCE}/samples/trtexec/trtexec.cpp")
target_link_libraries(trtexec PRIVATE trtexec_common)
set_target_properties(trtexec PROPERTIES BUILD_RPATH "${TRT_PACKAGE}/lib")
