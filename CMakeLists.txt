cmake_minimum_required(VERSION 3.28)

project(kirari
  VERSION 0.13.0
  DESCRIPTION "Lecteur vidéo anime : upscaling, interpolation et HDR en temps réel"
  LANGUAGES CXX)

# CUDA only comes in with the native CUDA module. Architectures are always passed whole: CMake predefines
# CMAKE_CUDA_ARCHITECTURES during enable_language(), so an "if(NOT DEFINED)" fallback would never run.
option(KIRARI_WITH_CUDA "Construire le module CUDA et ses noyaux" OFF)
option(KIRARI_BUILD_TESTS "Construire les tests unitaires" ON)
option(KIRARI_BUILD_PLAYER "Construire le lecteur ; OFF ne garde que core, kernels et leurs tests" ON)
# Warnings as errors: ON in the development and CI presets (base, prefix), OFF by default and in
# linux-prefix-cuda-machine (the player built on the workstation, with the distribution's compiler), so that a
# newer compiler (new warnings) still builds.
option(KIRARI_WARNINGS_AS_ERRORS "Avertissements en erreurs" OFF)
# Precompiled headers: the most read standard library headers, per module. For local builds; CI leaves them
# off, so that ccache works and a forgotten include stays an error.
option(KIRARI_PCH "En-têtes précompilés de la bibliothèque standard dans chaque module" OFF)
option(KIRARI_TRANSITIVE_RPATH "RPATH valable pour les dépendances indirectes (préfixe Linux)" OFF)

if(KIRARI_WITH_CUDA)
  # Release: the RTX cards, Turing to Blackwell, plus PTX 120 for the next ones. Local development on
  # a 4070 Ti: KIRARI_CUDA_ARCHITECTURES is 89-real (preset linux-prefix-cuda), a single target, much
  # faster to compile.
  set(KIRARI_CUDA_ARCHITECTURES "75-real;86-real;89-real;120-real;120-virtual"
      CACHE STRING "Architectures CUDA, passées en entier à CMAKE_CUDA_ARCHITECTURES")
  set(CMAKE_CUDA_ARCHITECTURES "${KIRARI_CUDA_ARCHITECTURES}" CACHE STRING "Reprise de KIRARI_CUDA_ARCHITECTURES" FORCE)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# Windows: kirari.exe's icon is a resource (src/app/kirari.rc).
if(WIN32)
  enable_language(RC)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# windows.h makes min and max macros, which break std::max and std::numeric_limits<T>::min in any file that
# includes it, even through a third-party header.
if(WIN32)
  add_compile_definitions(NOMINMAX)
endif()
# A minidump can only be read with its binary's PDB: outside Debug, the objects carry their symbols (/Z7,
# without a shared PDB: sccache caches them and parallel compilation has no lock) and the linker writes a
# complete PDB for each executable and each module. CI archives them separately, never in the release.
if(MSVC)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<IF:$<CONFIG:Debug>,ProgramDatabase,Embedded>")
  add_link_options($<$<NOT:$<CONFIG:Debug>>:/DEBUG:FULL$<SEMICOLON>/OPT:REF$<SEMICOLON>/OPT:ICF>)
endif()
set(CMAKE_CXX_EXTENSIONS OFF)
# An engine module only exports its four entry points (KIRARI_BACKEND_EXPORT, gpu/backend.h); the rest is
# hidden, and position-independent code is no longer interposable (direct calls).
if(NOT WIN32)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fno-semantic-interposition>)
  endif()
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# C++ modules are forbidden: no scanning, nor .modmap options in compile_commands.json (clang-tidy cannot read
# them).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(KirariModule)
include(Dependencies)

# The libraries of a prefix like /opt/kirari-deps do not all have a RUNPATH: libavcodec would not find
# libswresample there. A DT_RPATH, unlike DT_RUNPATH, also applies to indirect dependencies: each executable
# and shared library then starts without LD_LIBRARY_PATH. Set before any target.
if(KIRARI_TRANSITIVE_RPATH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_link_options("LINKER:--disable-new-dtags")
endif()
# Each binary's GNU build-id, set on purpose (some GCC versions do not do it by default): the "Report a
# problem" report gives it (problem_report.h), and it ties a crash's raw stack to the release's symbols.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_link_options("LINKER:--build-id")
endif()

# The build tree's paths do not enter the binaries (assertions, __FILE__, debug information): neither those of
# the building machine, nor those of the dependency prefix. The same sources give the same bytes from one
# machine to another.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  add_compile_options("-ffile-prefix-map=${CMAKE_SOURCE_DIR}=." "-ffile-prefix-map=${CMAKE_BINARY_DIR}=_build")
  if(DEFINED ENV{KIRARI_DEPS_PREFIX} AND NOT "$ENV{KIRARI_DEPS_PREFIX}" STREQUAL "")
    add_compile_options("-ffile-prefix-map=$ENV{KIRARI_DEPS_PREFIX}=/deps")
  endif()
endif()
# MSVC: /Brepro (linker and object timestamps replaced by a fingerprint), -d1trimfile (the source folder no
# longer enters __FILE__ or assertions) and /PDBALTPATH (the PDB without the workstation's path in the
# executable). -d1trimfile is written with a dash: sccache does not know this option, and an unknown option
# written "/…" is taken for a second source file ("multiple input files"): no object was cached any more on
# Windows (0 out of 893 in ci.yml). An unknown option written "-…" passes as is and enters the fingerprint.
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX,C>:/Brepro> "$<$<COMPILE_LANGUAGE:CXX,C>:-d1trimfile:${CMAKE_SOURCE_DIR}/>")
  add_link_options(/Brepro "/PDBALTPATH:%_PDB%")
endif()

# Xcode 16's libc++ (LLVM 19) files std::jthread and <stop_token> among its experimental features: entirely in
# its headers, they are enabled by this macro, without -fexperimental-library or libc++experimental.a.
# Harmless on a newer libc++.
if(APPLE)
  add_compile_definitions(_LIBCPP_ENABLE_EXPERIMENTAL)
endif()

# Order from the leaves to the root: a target only depends on what precedes it.
add_subdirectory(src/core)
add_subdirectory(src/kernels)
if(KIRARI_BUILD_PLAYER)
  add_subdirectory(src/av)
  add_subdirectory(src/media)
  add_subdirectory(src/subs)
  add_subdirectory(src/lower)
  add_subdirectory(src/gpu)
  add_subdirectory(src/onnx)
  add_subdirectory(src/audio)
  add_subdirectory(src/render)
  add_subdirectory(src/export)
  add_subdirectory(src/chain)
  add_subdirectory(src/app)
endif()

if(KIRARI_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# Windows: argv and paths in UTF-8 in every executable (cmake/WindowsUtf8.cmake).
include(WindowsUtf8)
kirari_utf8_manifests()
