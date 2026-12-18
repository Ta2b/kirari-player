# libplacebo only builds with GCC or Clang: its meson.build passes its -W and -f flags as is, which cl refuses
# (D8021). On Windows, clang-cl (shipped with Visual Studio) takes its place, the rest like vcpkg's default
# Windows toolchain.
set(CMAKE_C_COMPILER clang-cl)
set(CMAKE_CXX_COMPILER clang-cl)
# vcpkg's root: that of scripts/buildsystems/vcpkg.cmake, which includes this file (try_compile receives
# neither _VCPKG_ROOT_DIR nor CMAKE_TOOLCHAIN_FILE).
get_filename_component(kirari_vcpkg_root "${CMAKE_PARENT_LIST_FILE}/../../.." ABSOLUTE)
include("${kirari_vcpkg_root}/scripts/toolchains/windows.cmake")
