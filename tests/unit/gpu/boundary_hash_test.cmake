# The boundary fingerprint (cmake/BoundaryHash.cmake): an added virtual changes it, a comment or whitespace
# does not. Run by CTest: cmake -DSOURCE=<repository> -DWORK=<folder> -P boundary_hash_test.cmake
include("${SOURCE}/cmake/BoundaryHash.cmake")
set(header "${SOURCE}/src/gpu/backend.h")
file(READ "${header}" text)
kirari_boundary_hash(base "${header}")

file(MAKE_DIRECTORY "${WORK}")
file(WRITE "${WORK}/commented.h" "// une note de plus\n${text}\n/* et un bloc */  \n")
kirari_boundary_hash(commented "${WORK}/commented.h")
if(NOT commented STREQUAL base)
  message(FATAL_ERROR "un commentaire change l'empreinte : ${base} puis ${commented}")
endif()

string(REPLACE "virtual ~Backend() = default;" "virtual ~Backend() = default;\n  virtual void added();" virtual_text
       "${text}")
if(virtual_text STREQUAL text)
  message(FATAL_ERROR "le destructeur de Backend est introuvable dans backend.h")
endif()
file(WRITE "${WORK}/virtual.h" "${virtual_text}")
kirari_boundary_hash(added "${WORK}/virtual.h")
if(added STREQUAL base)
  message(FATAL_ERROR "une virtuelle ajoutée ne change pas l'empreinte (${base})")
endif()
message(STATUS "empreinte ${base} ; virtuelle ajoutée : ${added}")

# The kernels/spec headers are part of the boundary: a field of FrameStats changes it.
list(FIND KIRARI_BOUNDARY_HEADERS "src/kernels/spec/frame_stats.h" spec_found)
list(FIND KIRARI_BOUNDARY_HEADERS "src/core/moving_area.h" moving_found)
if(spec_found EQUAL -1 OR moving_found EQUAL -1)
  message(FATAL_ERROR "kernels/spec/frame_stats.h ou core/moving_area.h hors de l'empreinte : ${KIRARI_BOUNDARY_HEADERS}")
endif()

# A comment in first or last position (leading or trailing whitespace left by its removal) does not change the
# fingerprint: removing the licence line of a header must not make the already-built module be refused.
file(WRITE "${WORK}/bare.h" "#pragma once\nint x;\n")
file(WRITE "${WORK}/head_comment.h" "// licence\n#pragma once\nint x;\n")
file(WRITE "${WORK}/tail_comment.h" "#pragma once\nint x;\n// fin\n")
file(WRITE "${WORK}/block_comment.h" "/* licence */\n#pragma once\nint x;\n/* fin */\n")
file(WRITE "${WORK}/licensed.h" "// licence\n#pragma once\nint x;\n// fin")  # without a final newline
kirari_boundary_hash(bare "${WORK}/bare.h")
foreach(variant head_comment tail_comment block_comment licensed)
  kirari_boundary_hash(with_comment "${WORK}/${variant}.h")
  if(NOT with_comment STREQUAL bare)
    message(FATAL_ERROR "${variant} change l'empreinte : ${bare} puis ${with_comment}")
  endif()
endforeach()

# A line comment that contains "/*" does not open a block; the code that follows it stays in the fingerprint.
file(WRITE "${WORK}/glob_comment.h" "int a; // voir src/*.h\nint b;\nint c; /* x */\n")
file(WRITE "${WORK}/glob_comment_changed.h" "int a; // voir src/*.h\nint b2;\nint c; /* x */\n")
kirari_boundary_hash(glob_before "${WORK}/glob_comment.h")
kirari_boundary_hash(glob_after "${WORK}/glob_comment_changed.h")
if(glob_before STREQUAL glob_after)
  message(FATAL_ERROR "un champ après « // …/*… » ne change pas l'empreinte (${glob_before})")
endif()

# The list covers the closure of the project's includes, step by step, from its headers: an "#include
# "core/…"" added to one of them without adding it to the list would take its types out of the fingerprint.
set(pending ${KIRARI_BOUNDARY_HEADERS})
set(seen "")
while(pending)
  list(POP_FRONT pending header)
  list(FIND seen "${header}" known)
  if(NOT known EQUAL -1)
    continue()
  endif()
  list(APPEND seen "${header}")
  file(STRINGS "${SOURCE}/${header}" includes REGEX "^[ \t]*#[ \t]*include[ \t]*\"")
  foreach(line IN LISTS includes)
    string(REGEX REPLACE "^[ \t]*#[ \t]*include[ \t]*\"([^\"]+)\".*$" "\\1" included "${line}")
    if(NOT EXISTS "${SOURCE}/src/${included}")
      continue()  # a third-party or relative header: outside the project
    endif()
    list(FIND KIRARI_BOUNDARY_HEADERS "src/${included}" listed)
    if(listed EQUAL -1)
      message(FATAL_ERROR "${header} inclut src/${included}, absent de KIRARI_BOUNDARY_HEADERS (cmake/BoundaryHash.cmake)")
    endif()
    list(APPEND pending "src/${included}")
  endforeach()
endwhile()
list(LENGTH seen closure)
message(STATUS "fermeture de la frontière : ${closure} en-têtes")
