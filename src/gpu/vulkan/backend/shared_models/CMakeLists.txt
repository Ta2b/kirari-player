# Le SDK asynchrone peut ne fournir que les deux en-têtes modifiés et libncnn.
set(KIRARI_VULKAN_NCNN_BASE "" CACHE PATH "SDK ncnn complet de même version pour les en-têtes de base")
set(ncnn_overlay "${KIRARI_VULKAN_NCNN_SDK}/include/ncnn")
set(ncnn_base "${ncnn_overlay}")
if(KIRARI_VULKAN_NCNN_BASE)
  set(ncnn_base "${KIRARI_VULKAN_NCNN_BASE}/include/ncnn")
endif()
if(NOT EXISTS "${ncnn_base}/net.h" OR NOT EXISTS "${ncnn_overlay}/gpu.h" OR
   NOT EXISTS "${ncnn_overlay}/command.h")
  message(FATAL_ERROR "SDK ncnn asynchrone incomplet. Renseigner KIRARI_VULKAN_NCNN_BASE pour un overlay.")
endif()
find_library(shared_ncnn_library NAMES ncnn
  PATHS "${KIRARI_VULKAN_NCNN_SDK}" "${KIRARI_VULKAN_NCNN_SDK}/lib"
  NO_DEFAULT_PATH NO_CACHE REQUIRED)

# ncnn inclut certains en-têtes par chemin relatif. Les deux variantes doivent partager un dossier.
set(ncnn_include "${CMAKE_CURRENT_BINARY_DIR}/sdk/include")
file(GLOB ncnn_headers CONFIGURE_DEPENDS "${ncnn_base}/*.h" "${ncnn_overlay}/*.h")
foreach(header IN LISTS ncnn_headers)
  get_filename_component(name "${header}" NAME)
  if(EXISTS "${ncnn_overlay}/${name}")
    set(header "${ncnn_overlay}/${name}")
  endif()
  configure_file("${header}" "${ncnn_include}/ncnn/${name}" COPYONLY)
endforeach()

include(CheckCXXSourceCompiles)
block()
  set(CMAKE_REQUIRED_INCLUDES "${ncnn_include};${ncnn_include}/ncnn")
  set(CMAKE_REQUIRED_LIBRARIES "${shared_ncnn_library}")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
  unset(KIRARI_VULKAN_NCNN_ASYNC_ABI CACHE)
  check_cxx_source_compiles([=[
    #include <ncnn/command.h>
    #include <ncnn/net.h>
    int main() {
      auto volatile adopt = &ncnn::adopt_gpu_instance;
      auto volatile submit = &ncnn::VkCompute::submit_async;
      auto volatile retire = &ncnn::VkCompute::wait_async;
      auto volatile count = &ncnn::VkCompute::pending_dispatch_total;
      return adopt == nullptr || submit == nullptr || retire == nullptr || count == nullptr;
    }
  ]=] KIRARI_VULKAN_NCNN_ASYNC_ABI)
  if(NOT KIRARI_VULKAN_NCNN_ASYNC_ABI)
    message(FATAL_ERROR "Le SDK ncnn sélectionné ne fournit pas l'ABI Vulkan asynchrone empruntée.")
  endif()
endblock()

add_library(kirari_vulkan_ncnn_sdk UNKNOWN IMPORTED GLOBAL)
set_target_properties(kirari_vulkan_ncnn_sdk PROPERTIES IMPORTED_LOCATION "${shared_ncnn_library}")
target_include_directories(kirari_vulkan_ncnn_sdk SYSTEM INTERFACE "${ncnn_include}" "${ncnn_include}/ncnn")

target_sources(kirari_backend_vulkan PRIVATE
  shared_models.cpp
  span_slang.cpp
  rife_ncnn.cpp
  rife_ncnn_device.cpp)
target_compile_definitions(kirari_backend_vulkan PRIVATE KIRARI_VULKAN_SHARED_MODELS)
target_link_libraries(kirari_backend_vulkan PRIVATE kirari_vulkan_ncnn_sdk)
get_filename_component(ncnn_library_dir "${shared_ncnn_library}" DIRECTORY)
set_property(TARGET kirari_backend_vulkan APPEND PROPERTY BUILD_RPATH "${ncnn_library_dir}")
