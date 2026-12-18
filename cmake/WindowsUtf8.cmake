# Windows: each executable of the project takes the UTF-8 code page (utf8.manifest manifest, activeCodePage,
# Windows 10 1903 and later). Without it, argv arrives in the ANSI page (1252 on the runners): the name of a
# Catch2 test CTest passes as an argument ("144 Hz fixe divise le rafraîchissement") no longer matches the
# program's UTF-8 bytes (/utf-8), and a non-ASCII video path, opened from Explorer, is misread in
# std::filesystem::path and FFmpeg.
include_guard(GLOBAL)

function(_kirari_utf8_manifest_in dir)
  get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(type STREQUAL "EXECUTABLE")
      target_sources(${target} PRIVATE "${CMAKE_SOURCE_DIR}/cmake/utf8.manifest")
    endif()
  endforeach()
  get_property(subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(subdir IN LISTS subdirs)
    _kirari_utf8_manifest_in("${subdir}")
  endforeach()
endfunction()

# To call at the end of the root CMakeLists.txt, when all targets exist. MSVC only: its linker (and CMake with
# it) embeds the sources' .manifest files.
function(kirari_utf8_manifests)
  if(MSVC)
    _kirari_utf8_manifest_in("${CMAKE_SOURCE_DIR}")
  endif()
endfunction()
