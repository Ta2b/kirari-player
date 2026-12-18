# The fingerprint of the headers of the player ⇄ backend boundary: their text without comments or whitespace,
# hashed. A virtual added, removed or moved changes it; a comment does not. It enters kBackendLayout
# (gpu/backend.h) through KIRARI_BOUNDARY_HASH: a backend built against other headers is refused on loading
# even if kBackendAbi has not moved. Test: tests/unit/gpu/boundary_hash_test.cmake.
include_guard(GLOBAL)

# Everything backend.h includes from the project, transitively: kernel_ops.h holds kernels/spec.h (FrameStats,
# Filter, constants the kernels copy) and core/moving_area.h, ring.h holds messages.h. The headers of
# kernels/spec/ are all taken, sorted: a new one goes in without any edit.
file(GLOB kirari_kernel_spec_headers RELATIVE "${CMAKE_CURRENT_LIST_DIR}/.."
     "${CMAKE_CURRENT_LIST_DIR}/../src/kernels/spec/*.h")
list(SORT kirari_kernel_spec_headers)
set(KIRARI_BOUNDARY_HEADERS
  src/core/film_grain.h src/core/frame.h src/core/gpu_device.h src/core/messages.h src/core/moving_area.h src/core/ring.h
  src/core/types.h
  src/gpu/backend.h src/gpu/gpu_profile.h src/gpu/kernel_ops.h src/gpu/lanes.h src/gpu/tensor.h
  src/kernels/spec.h ${kirari_kernel_spec_headers})

# out: sixteen hexadecimal digits, the start of the SHA-256 of the reduced text of the files, in the given
# order.
function(kirari_boundary_hash out)
  set(all "")
  foreach(file IN LISTS ARGN)
    file(READ "${file}" text)
    # Both kinds of comments in a single pass, the leftmost wins: removing blocks first took the "/*" of a "//
    # see src/*.h" for the start of a block, and the code up to the next "*/" left the fingerprint.
    string(REGEX REPLACE "(/\\*([^*]|\\*+[^*/])*\\*+/|//[^\n]*)" " " text "${text}")
    string(REGEX REPLACE "[ \t\r\n]+" " " text "${text}")
    # Without leading or trailing whitespace: a comment in first or last position changes nothing either.
    string(STRIP "${text}" text)
    string(APPEND all "${text}\n")
  endforeach()
  string(SHA256 digest "${all}")
  string(SUBSTRING "${digest}" 0 16 digest)
  set(${out} "${digest}" PARENT_SCOPE)
endfunction()
