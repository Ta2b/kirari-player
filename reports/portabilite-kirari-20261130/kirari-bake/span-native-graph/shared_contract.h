#pragma once

#include <limits>

#include "shared_span.h"

namespace kirari::bake::span_native::detail {

constexpr bool valid_range(BufferRange view, std::size_t required, std::size_t alignment) {
  return view.buffer != 0 && alignment != 0 && view.offset % alignment == 0 && view.bytes >= required &&
         view.offset <= std::numeric_limits<std::size_t>::max() - required;
}

constexpr bool valid_io(BufferRange input, BufferRange output, std::size_t alignment) {
  if (!valid_range(input, kRgbInputBytes, alignment) || !valid_range(output, kRgbOutputBytes, alignment))
    return false;
  return input.buffer != output.buffer || input.offset + kRgbInputBytes <= output.offset ||
         output.offset + kRgbOutputBytes <= input.offset;
}

constexpr bool valid_points(Point wait, Point done) {
  return wait.semaphore != 0 && done.semaphore != 0 && wait.value != 0 && done.value != 0 &&
         (wait.semaphore != done.semaphore || wait.value < done.value);
}

}  // namespace kirari::bake::span_native::detail
