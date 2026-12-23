// 64-bit FNV-1a, the hash of the short keys: names of cache files and of the instance's socket, fingerprints
// of shaders, keys compared in memory from one frame to the next. The multi-MB files take xxh64.h, faster.
// What a file holds or is named after depends on these values: they do not change.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace kirari::core {

inline constexpr std::uint64_t kFnv1aBasis = 0xCBF29CE484222325ULL;

// One step. The algorithm takes one byte at a time; a key that never leaves memory may take a whole word, in
// one multiplication, for a value of its own.
constexpr std::uint64_t fnv1a_step(std::uint64_t hash, std::uint64_t unit) {
  return (hash ^ unit) * 0x100000001B3ULL;
}

// Of these bytes, after those `hash` already covers.
constexpr std::uint64_t fnv1a(std::span<const std::byte> bytes, std::uint64_t hash = kFnv1aBasis) {
  for (const std::byte b : bytes) hash = fnv1a_step(hash, std::to_integer<std::uint64_t>(b));
  return hash;
}

}  // namespace kirari::core
