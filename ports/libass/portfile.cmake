# Upstream libass (0.17.5), plus multithreaded rendering from the the-database/libass fork
# (ass_set_render_thread_count, the only non-upstream function the player calls) and a bound on a glyph's
# image (four times the video image's area: an oversized subtitle took GBs), in one patch:
# rendu-sur-plusieurs-fils.patch, the same as tools/deps/linux-from-source.sh. An upstream security fix
# therefore arrives by changing REF (tools/ci/deps_vulns.py reports it). The fork's deferred GPU rendering
# modes, unused here, are not in it.
#
# Regenerating the patch on a new upstream version: clone libass, start from the tag, apply the current patch
# (or, if it no longer applies, take the fork's commits 8354eaf 7180665 218cf48 4a32722 3b4f4b9 4e6e7d1
# a26dc9a bc2e43e with git cherry-pick), then "git diff <tag> HEAD" under the file's header.
#
# Assembler (NASM on x64), libunibreak and threads required, like the official port.
vcpkg_from_git(
  OUT_SOURCE_PATH SOURCE_PATH
  URL https://github.com/libass/libass.git
  REF 4a05d8127f525943ebf45fdc6497c9e665947f0d
  PATCHES rendu-sur-plusieurs-fils.patch
)

if(VCPKG_TARGET_IS_WINDOWS)
  set(font_options -Dfontconfig=disabled -Ddirectwrite=enabled -Dcoretext=disabled)
  # Multithreaded rendering uses <stdatomic.h>: MSVC refuses it under gnu99 (meson.build's default) and keeps
  # it behind /experimental:c11atomics. The patch has an Interlocked fallback for an MSVC without
  # <stdatomic.h> (ass_threading.h): the <stdatomic.h> path is wanted, GCC's and clang's, which the
  # multithreaded rendering tests (tests/unit/subs/thread_test.cpp, windows-ci preset) play under MSVC.
  # Removing the flag would silently switch to the fallback, which nobody tests. Per-thread variables
  # (ASS_TLS) pick __declspec(thread) by themselves under MSVC: no __thread to redefine.
  set(std_options -Dc_std=c11)
  string(APPEND VCPKG_C_FLAGS " /experimental:c11atomics")
  string(APPEND VCPKG_CXX_FLAGS " ")  # vcpkg_cmake_configure wants both flags, or neither
elseif(VCPKG_TARGET_IS_OSX)
  set(font_options -Dfontconfig=disabled -Ddirectwrite=disabled -Dcoretext=enabled)
else()
  set(font_options -Dfontconfig=enabled -Ddirectwrite=disabled -Dcoretext=disabled)
endif()

if(VCPKG_TARGET_ARCHITECTURE STREQUAL "x64")
  vcpkg_find_acquire_program(NASM)
  get_filename_component(nasm_dir "${NASM}" DIRECTORY)
  vcpkg_add_to_path("${nasm_dir}")
endif()

vcpkg_configure_meson(
  SOURCE_PATH "${SOURCE_PATH}"
  OPTIONS ${font_options} ${std_options} -Dasm=enabled -Dtest=disabled -Dcompare=disabled -Dprofile=disabled -Dfuzz=disabled -Dcheckasm=disabled -Dlibunibreak=enabled -Dthreads=enabled
)
vcpkg_install_meson()
vcpkg_fixup_pkgconfig()
vcpkg_copy_pdbs()
vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/COPYING")
