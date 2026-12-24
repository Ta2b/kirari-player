// A small valid file damaged where the input says: the readers of the binary formats refuse arbitrary bytes
// on their first field, and only a file that is almost right reaches the checks behind it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace kirari::fuzz {

// The first two bytes of the input give where, the 64 that follow at most are mixed in by exclusive or.
inline void damage(std::span<std::byte> file, const std::uint8_t* data, std::size_t size) {
  if (size < 3 || file.empty()) return;
  const std::size_t at = ((std::size_t{data[0]} << 8U) | data[1]) % file.size();
  const std::size_t count = std::min<std::size_t>({size - 2, 64, file.size() - at});
  for (std::size_t i = 0; i < count; ++i) file[at + i] ^= static_cast<std::byte>(data[2 + i]);
}

}  // namespace kirari::fuzz
