# All third-party dependencies are found here, once, and exposed under kirari::dep::<name> targets. Modules
# never call find_package.
#
# Two possible sources: the vcpkg manifest (Windows), or a prefix built by tools/deps/linux-from-source.sh
# (Linux, CI) or macos-from-source.sh. What the repository pins itself is at the same references there
# (tools/ci/check-deps-versions.sh checks it, including vcpkg.json's "overrides"). The rest is not: on Linux,
# dav1d, lcms2, shaderc, FriBidi, FreeType and HarfBuzz come from the distribution (Ubuntu 24.04 for the
# package), on Windows from vcpkg's baseline, which is newer. A measured difference
# between the two systems can therefore come from these libraries.
include_guard(GLOBAL)

function(kirari_alias_dep name target)
  add_library(kirari_dep_${name} INTERFACE)
  target_link_libraries(kirari_dep_${name} INTERFACE ${target})
  add_library(kirari::dep::${name} ALIAS kirari_dep_${name})
endfunction()

# toml++ header-only, everywhere: vcpkg's compiled library (Windows) only exports the exception API
# (toml::ex), and kirari builds with TOML_EXCEPTIONS=0 (toml::noex). 3.5.1 at least: from that version, the parser
# no longer reaches TOML_UNREACHABLE on a non-ASCII character that is not a space (#305, found by tests/fuzz).
# src/core/toml_config.h completes its configuration.
# The minimums state what the repository pins (DEPS of tools/deps/linux-from-source.sh, vcpkg.json's
# overrides), not "any version". tools/ci/check-deps-versions.sh cross-checks these numbers with DEPS.
find_package(tomlplusplus 3.5.1 CONFIG REQUIRED)
get_target_property(kirari_toml_include tomlplusplus::tomlplusplus INTERFACE_INCLUDE_DIRECTORIES)
add_library(kirari_toml_headers INTERFACE)
target_include_directories(kirari_toml_headers SYSTEM INTERFACE "${kirari_toml_include}")
target_compile_definitions(kirari_toml_headers INTERFACE TOML_HEADER_ONLY=1
                                                      "TOML_CONFIG_HEADER=\"${CMAKE_CURRENT_LIST_DIR}/../src/core/toml_config.h\"")
kirari_alias_dep(toml kirari_toml_headers)

find_package(spdlog 1.17 CONFIG REQUIRED)
kirari_alias_dep(spdlog spdlog::spdlog)
target_compile_definitions(kirari_dep_spdlog INTERFACE SPDLOG_USE_STD_FORMAT)

# CUDA 13.5 (at least; the exact shipped version is pinned in tools/release/versions.env), only with
# KIRARI_WITH_CUDA (CUDA module and its kernels). The static runtime loads the driver (libcuda) at run time:
# without a driver, a binary starts and refuses cleanly.
if(KIRARI_WITH_CUDA)
  find_package(CUDAToolkit 13.5 REQUIRED)
  kirari_alias_dep(cudart CUDA::cudart_static)
  # NVTX3 (header-only, CUDA toolkit): src/core/trace.h's ranges for Nsight Systems.
  if(TARGET CUDA::nvtx3)
    get_target_property(KIRARI_NVTX_INCLUDES CUDA::nvtx3 INTERFACE_INCLUDE_DIRECTORIES)
    if(KIRARI_NVTX_INCLUDES)
      include_directories(SYSTEM ${KIRARI_NVTX_INCLUDES})
      add_compile_definitions(KIRARI_WITH_NVTX)
    endif()
  endif()
endif()

if(NOT KIRARI_BUILD_PLAYER)
  return()
endif()

find_package(PkgConfig REQUIRED)

# The image and decoding libraries the repository does not pin (dav1d, shaderc, lcms2, FreeType, HarfBuzz,
# FriBidi: the distribution's on Linux, vcpkg's baseline's on Windows): their versions at build time go into
# the "Report a problem" report, so that a rendering or speed difference between Windows and CachyOS can be
# read without investigation. The Linux package leaves FreeType and HarfBuzz to the system: problem_report.cpp
# reads those two there when it runs. pkg-config gives FreeType's libtool number (26.1.20), hence the header.
set(kirari_lib_versions "")
foreach(kirari_lib IN ITEMS dav1d shaderc lcms2 freetype2 harfbuzz fribidi)
  pkg_check_modules(KIRARI_VERSION_${kirari_lib} QUIET ${kirari_lib})
  if(KIRARI_VERSION_${kirari_lib}_FOUND)
    if(kirari_lib STREQUAL "freetype2")
      find_file(KIRARI_FREETYPE_HEADER freetype/freetype.h NO_DEFAULT_PATH
                HINTS ${KIRARI_VERSION_freetype2_INCLUDE_DIRS} "${KIRARI_VERSION_freetype2_INCLUDEDIR}")
      if(KIRARI_FREETYPE_HEADER)
        file(STRINGS "${KIRARI_FREETYPE_HEADER}" kirari_ft REGEX "^#define FREETYPE_(MAJOR|MINOR|PATCH) ")
        string(REGEX MATCHALL "[0-9]+" kirari_ft "${kirari_ft}")
        list(JOIN kirari_ft "." KIRARI_VERSION_freetype2_VERSION)
      endif()
    endif()
    list(APPEND kirari_lib_versions "${kirari_lib} ${KIRARI_VERSION_${kirari_lib}_VERSION}")
  endif()
endforeach()
list(JOIN kirari_lib_versions ", " KIRARI_SYSTEM_LIBS_TEXT)
message(STATUS "System libraries: ${KIRARI_SYSTEM_LIBS_TEXT}")

# FFmpeg 9.1 (libavformat 63.1 at least), shared LGPL.
pkg_check_modules(KIRARI_FFMPEG REQUIRED IMPORTED_TARGET
  libavformat>=63.1 libavcodec>=63.1 libavfilter>=12.1 libavutil>=61.1 libswresample>=7.1 libswscale>=10.1)
kirari_alias_dep(ffmpeg PkgConfig::KIRARI_FFMPEG)

# A dependency the repository patches (libplacebo, libass): its header must declare the function the patch
# adds. Without this check, an official library found before the prefix's passed configuration and only failed
# at link time, far from its cause.
function(kirari_require_patched name include_dirs header symbol)
  # The header of the library pkg-config found, the one linked: CMAKE_PREFIX_PATH and the default paths come
  # before HINTS, and could pass the check with another copy's header. The default paths only when pkg-config
  # gives no folder (it leaves out the system's /usr/include).
  if(include_dirs)
    find_file(KIRARI_${name}_HEADER NAMES ${header} PATHS ${include_dirs} NO_DEFAULT_PATH NO_CACHE)
  else()
    find_file(KIRARI_${name}_HEADER NAMES ${header} NO_CACHE)
  endif()
  if(KIRARI_${name}_HEADER)
    file(STRINGS "${KIRARI_${name}_HEADER}" found REGEX "${symbol}" LIMIT_COUNT 1)
  endif()
  if(NOT found)
    message(FATAL_ERROR
      "${name}: ${header} does not declare ${symbol} (${KIRARI_${name}_HEADER}). This is not the repository's "
      "patched library: build the prefix with tools/deps/linux-from-source.sh (or "
      "macos-from-source.sh, or the vcpkg ports of ports/) and put it before the system's "
      "(KIRARI_DEPS_PREFIX, PKG_CONFIG_PATH).")
  endif()
endfunction()

# libplacebo v7.387.0 (ports/libplacebo overlay), with the presentation patch.
pkg_check_modules(KIRARI_PLACEBO REQUIRED IMPORTED_TARGET libplacebo>=7.387)
kirari_require_patched(libplacebo "${KIRARI_PLACEBO_INCLUDE_DIRS}" libplacebo/vulkan.h pl_vulkan_swapchain_submit)
kirari_alias_dep(placebo PkgConfig::KIRARI_PLACEBO)

# Upstream libass 0.17.5 plus multithreaded rendering (ports/libass overlay, its patch and its portfile).
pkg_check_modules(KIRARI_ASS REQUIRED IMPORTED_TARGET libass>=0.17.5)
kirari_require_patched(libass "${KIRARI_ASS_INCLUDE_DIRS}" ass/ass.h ass_set_render_thread_count)
kirari_alias_dep(ass PkgConfig::KIRARI_ASS)

# An optional dependency that is missing takes a feature away: configuration says which, and with
# KIRARI_REQUIRE_OPTIONAL_DEPS (a shipped build) it refuses to go on.
option(KIRARI_REQUIRE_OPTIONAL_DEPS "Refuse to configure when an optional dependency is missing" OFF)
function(kirari_optional_missing name lost)
  if(KIRARI_REQUIRE_OPTIONAL_DEPS)
    message(FATAL_ERROR "${name} not found (KIRARI_REQUIRE_OPTIONAL_DEPS): ${lost}")
  endif()
  message(STATUS "${name} not found: ${lost}")
endfunction()

# fontconfig, optional: the desktop font for the interface (app/play/ui/ui.cpp).
pkg_check_modules(KIRARI_FONTCONFIG QUIET IMPORTED_TARGET fontconfig)
if(KIRARI_FONTCONFIG_FOUND)
  kirari_alias_dep(fontconfig PkgConfig::KIRARI_FONTCONFIG)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  kirari_optional_missing(fontconfig "the interface keeps its embedded font instead of the desktop's")
endif()

# libva, optional (Linux): choose the VA-API render node that decodes the codec (media/vaapi_device.cpp).
# Without it, VA-API takes the default device.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  pkg_check_modules(KIRARI_VA QUIET IMPORTED_TARGET libva)
  if(KIRARI_VA_FOUND)
    kirari_alias_dep(va PkgConfig::KIRARI_VA)
  else()
    kirari_optional_missing(libva "VA-API decodes on the default device (the wrong card on a hybrid laptop)")
  endif()
endif()

# wp_presentation (--present=wayland): wayland-client and wayland-scanner, optional; without them the Wayland
# level is never offered.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  pkg_check_modules(KIRARI_WAYLAND QUIET IMPORTED_TARGET wayland-client)
  find_program(KIRARI_WAYLAND_SCANNER NAMES wayland-scanner)
  if(KIRARI_WAYLAND_FOUND AND KIRARI_WAYLAND_SCANNER)
    enable_language(C)  # the protocol code produced by wayland-scanner
    kirari_alias_dep(wayland PkgConfig::KIRARI_WAYLAND)
  else()
    kirari_optional_missing("wayland-client or wayland-scanner" "no --present=wayland level")
  endif()
endif()

# SDL 3.4.20 at least: Windows HDR depends on it (host_facts.cpp); vcpkg.json and DEPS pin it to 3.4.20.
find_package(SDL3 3.4.20 CONFIG REQUIRED)
message(STATUS "SDL3 ${SDL3_VERSION}, FFmpeg (libavformat ${KIRARI_FFMPEG_libavformat_VERSION}, libavcodec ${KIRARI_FFMPEG_libavcodec_VERSION})")

kirari_alias_dep(sdl3 SDL3::SDL3)

find_package(VulkanHeaders CONFIG QUIET)
if(TARGET Vulkan::Headers)
  kirari_alias_dep(vulkan Vulkan::Headers)
else()
  find_package(Vulkan REQUIRED)
  kirari_alias_dep(vulkan Vulkan::Headers)
endif()

# GLSL to SPIR-V compiler, for shaders compiled offline. Without the Vulkan SDK (Windows, vcpkg): the shaderc
# port's glslc, a host tool.
find_program(KIRARI_GLSLC NAMES glslc
  HINTS "$ENV{VULKAN_SDK}/bin" "${VCPKG_INSTALLED_DIR}/${VCPKG_HOST_TRIPLET}/tools/shaderc" REQUIRED)

# Dear ImGui: sources installed by the prefix script (share/imgui), or the vcpkg port. The prefix comes first:
# without that, a system imgui package (CachyOS, Arch) that installs an imguiConfig.cmake won over the
# prefix's sources, with another version and other compile options (FreeType, backends).
set(KIRARI_IMGUI_VERSION_WANTED "1.93.0")  # DEPS of tools/deps/linux-from-source.sh and vcpkg.json's
                                           # overrides
find_path(KIRARI_IMGUI_DIR imgui.cpp PATHS ${CMAKE_PREFIX_PATH} PATH_SUFFIXES share/imgui NO_DEFAULT_PATH)
if(NOT KIRARI_IMGUI_DIR)
  find_package(imgui CONFIG QUIET)
endif()
if(NOT KIRARI_IMGUI_DIR AND TARGET imgui::imgui)
  kirari_alias_dep(imgui imgui::imgui)
  # The port with its "freetype" feature (vcpkg.json): the same font loader as on Linux, for the CFF2 and
  # variable fonts stb_truetype refuses.
  get_target_property(KIRARI_IMGUI_DEFINITIONS imgui::imgui INTERFACE_COMPILE_DEFINITIONS)
  find_path(KIRARI_IMGUI_FREETYPE_DIR imgui_freetype.h PATH_SUFFIXES misc/freetype)
  if("${KIRARI_IMGUI_DEFINITIONS}" MATCHES "IMGUI_ENABLE_FREETYPE" AND KIRARI_IMGUI_FREETYPE_DIR)
    target_include_directories(kirari_dep_imgui SYSTEM INTERFACE "${KIRARI_IMGUI_FREETYPE_DIR}")
    target_compile_definitions(kirari_dep_imgui INTERFACE KIRARI_WITH_FREETYPE=1)
  else()
    kirari_optional_missing("ImGui's FreeType loader" "CFF2 and variable fonts (Japanese) will be refused")
  endif()
else()
  find_path(KIRARI_IMGUI_DIR imgui.cpp PATH_SUFFIXES share/imgui REQUIRED)
  file(STRINGS "${KIRARI_IMGUI_DIR}/imgui.h" KIRARI_IMGUI_VERSION_LINE REGEX "^#define IMGUI_VERSION +\"" LIMIT_COUNT 1)
  if(NOT KIRARI_IMGUI_VERSION_LINE MATCHES "\"${KIRARI_IMGUI_VERSION_WANTED}\"")
    message(WARNING "Dear ImGui: ${KIRARI_IMGUI_DIR} is at ${KIRARI_IMGUI_VERSION_LINE}, the repository pins ${KIRARI_IMGUI_VERSION_WANTED}")
  endif()
  message(STATUS "Dear ImGui: sources from ${KIRARI_IMGUI_DIR}")
  add_library(kirari_imgui STATIC
    "${KIRARI_IMGUI_DIR}/imgui.cpp" "${KIRARI_IMGUI_DIR}/imgui_draw.cpp"
    "${KIRARI_IMGUI_DIR}/imgui_tables.cpp" "${KIRARI_IMGUI_DIR}/imgui_widgets.cpp")
  # No ImGui backend: the player fills ImGuiIO itself (app/play/ui/ui.cpp) and draws through libplacebo
  # (placebo_imgui.cpp).
  target_include_directories(kirari_imgui SYSTEM PUBLIC "${KIRARI_IMGUI_DIR}")
  # FreeType for fonts: stb_truetype reads neither CFF2 (variable Noto Sans CJK, installed by default on
  # Fedora) nor variable fonts; without this loader Japanese does not appear. Optional: without FreeType or
  # without the loader's sources, ImGui keeps stb_truetype.
  pkg_check_modules(KIRARI_FREETYPE QUIET IMPORTED_TARGET freetype2)
  if(KIRARI_FREETYPE_FOUND AND EXISTS "${KIRARI_IMGUI_DIR}/misc/freetype/imgui_freetype.cpp")
    target_sources(kirari_imgui PRIVATE "${KIRARI_IMGUI_DIR}/misc/freetype/imgui_freetype.cpp")
    target_include_directories(kirari_imgui SYSTEM PUBLIC "${KIRARI_IMGUI_DIR}/misc/freetype")
    target_link_libraries(kirari_imgui PUBLIC PkgConfig::KIRARI_FREETYPE)
    target_compile_definitions(kirari_imgui PUBLIC KIRARI_WITH_FREETYPE=1)
  else()
    kirari_optional_missing("FreeType for ImGui" "CFF2 and variable fonts (Japanese) will be refused")
  endif()
  kirari_alias_dep(imgui kirari_imgui)
endif()

