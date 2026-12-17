// xxHash64 (the XXH64 algorithm of xxhash.h, same values as the library): the checksum of multi-MB cache
// files, artifacts and the Vulkan pipeline cache. Eight bytes per step over four independent lanes, where
// FNV-1a handles one per step and waits for each multiplication: reading back DistilDRBA's artifacts (22.5
// MB) goes from 31 to 10 ms at -O2 on a 2.3 GHz Xeon. It protects from a cut write or a damaged byte, not
// from a forged file: it is not a cryptographic digest.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <span>

namespace kirari::core {

namespace xxh64_detail {

inline constexpr std::uint64_t kP1 = 0x9E3779B185EBCA87ULL;
inline constexpr std::uint64_t kP2 = 0xC2B2AE3D27D4EB4FULL;
inline constexpr std::uint64_t kP3 = 0x165667B19E3779F9ULL;
inline constexpr std::uint64_t kP4 = 0x85EBCA77C2B2AE63ULL;
inline constexpr std::uint64_t kP5 = 0x27D4EB2F165667C5ULL;

// Words are read little-endian, like the library: a checksum does not depend on the host.
template <class T>
T read_le(const std::byte* at) {
  T value = 0;
  std::memcpy(&value, at, sizeof(T));
  if constexpr (std::endian::native == std::endian::big) value = std::byteswap(value);
  return value;
}

inline std::uint64_t lane_round(std::uint64_t acc, std::uint64_t input) {
  return std::rotl(acc + input * kP2, 31) * kP1;
}

inline std::uint64_t merge_lane(std::uint64_t acc, std::uint64_t lane) {
  return (acc ^ lane_round(0, lane)) * kP1 + kP4;
}

}  // namespace xxh64_detail

inline std::uint64_t xxh64(std::span<const std::byte> bytes, std::uint64_t seed = 0) {
  using namespace xxh64_detail;
  const std::byte* at = bytes.data();
  std::size_t left = bytes.size();
  std::uint64_t hash = seed + kP5;
  if (left >= 32) {
    std::uint64_t v1 = seed + kP1 + kP2;
    std::uint64_t v2 = seed + kP2;
    std::uint64_t v3 = seed;
    std::uint64_t v4 = seed - kP1;
    for (; left >= 32; left -= 32, at += 32) {
      v1 = lane_round(v1, read_le<std::uint64_t>(at));
      v2 = lane_round(v2, read_le<std::uint64_t>(at + 8));
      v3 = lane_round(v3, read_le<std::uint64_t>(at + 16));
      v4 = lane_round(v4, read_le<std::uint64_t>(at + 24));
    }
    hash = std::rotl(v1, 1) + std::rotl(v2, 7) + std::rotl(v3, 12) + std::rotl(v4, 18);
    for (const std::uint64_t lane : {v1, v2, v3, v4}) hash = merge_lane(hash, lane);
  }
  hash += bytes.size();
  for (; left >= 8; left -= 8, at += 8)
    hash = std::rotl(hash ^ lane_round(0, read_le<std::uint64_t>(at)), 27) * kP1 + kP4;
  if (left >= 4) {
    hash = std::rotl(hash ^ (read_le<std::uint32_t>(at) * kP1), 23) * kP2 + kP3;
    left -= 4;
    at += 4;
  }
  for (; left > 0; --left, ++at)
    hash = std::rotl(hash ^ (std::to_integer<std::uint64_t>(*at) * kP5), 11) * kP1;
  hash ^= hash >> 33;
  hash *= kP2;
  hash ^= hash >> 29;
  hash *= kP3;
  hash ^= hash >> 32;
  return hash;
}

}  // namespace kirari::core
