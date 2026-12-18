// Two formats read from disk: user.toml's [keys] section (the only thing this file keeps) and the .span8
// weight package of SPAN FP8. Each reads arbitrary bytes without crashing or reading outside the buffer, and
// checks a property.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "../support/span_fp8_synthetic.h"
#include "core/keys.h"
#include "fuzz_check.h"
#include "fuzz_targets.h"
#include "gpu/span_fp8/package.h"

int kirari::fuzz::keys(const std::uint8_t* data, std::size_t size) {
  const std::string_view text(reinterpret_cast<const char*>(data), size);
  // The strict read, then the lenient one: the second never refuses, whatever the file contains.
  (void)kirari::core::parse_keys(text);
  const kirari::core::KeysRead read = kirari::core::read_keys(text);
  // A shortcut of the map finds its action again: one key does not open two actions.
  for (std::size_t index = 0; index < kirari::core::kActionCount; ++index) {
    const auto action = static_cast<kirari::core::Action>(index);
    if (const auto& chord = read.map.chord(action)) {
      kirari::fuzz::require(read.map.action_for(*chord) == action, "a key binding finds its action again");
    }
  }
  return 0;
}

// The received bytes first, as they are (the header, the refusals); then a real small package (synthetic)
// that they damage, because a valid package weighs much more than the replay driver's input bound: the first
// byte gives the number of blocks (bits 2 to 4), whether to cut the package (bit 0) and whether to recompute
// the CRC after the damage (bit 1, to reach the checks that follow the CRC: finite values, positive scales);
// the next two give where (bit 7 of the first: in the header), the rest is mixed in by exclusive or.
int kirari::fuzz::span_package(const std::uint8_t* data, std::size_t size) {
  namespace pkg = kirari::gpu::span_fp8;
  const auto raw = pkg::parse({reinterpret_cast<const std::byte*>(data), size});
  if (raw) {
    // A package read is rewritten and read back identically (the read checked sizes, CRC and finite values).
    const auto again = pkg::parse(pkg::serialize(*raw));
    kirari::fuzz::require(again.has_value(), "a written packet is read back");
  }
  if (size < 3) return 0;
  const int blocks =
      pkg::kMinBlocks +
      static_cast<int>(((data[0] >> 2U) & 7U) % static_cast<unsigned>(pkg::kBlocks - pkg::kMinBlocks + 1));
  std::vector<std::byte> bytes = pkg::serialize(pkg::testing::synthetic(0.01F, blocks));
  const std::size_t at =
      (data[1] & 0x80U) != 0U
          ? data[2] % pkg::kHeaderBytes
          : pkg::kHeaderBytes + ((std::size_t{data[1]} << 8U) | data[2]) % (bytes.size() - pkg::kHeaderBytes);
  for (std::size_t i = 3; i < size && i < 67; ++i)
    bytes[(at + i - 3) % bytes.size()] ^= static_cast<std::byte>(data[i]);
  if ((data[0] & 2U) != 0U) {
    const std::uint32_t crc = pkg::crc32(std::span<const std::byte>(bytes).subspan(pkg::kHeaderBytes));
    for (unsigned i = 0; i < 4U; ++i) bytes[32 + i] = static_cast<std::byte>((crc >> (8U * i)) & 0xFFU);
  }
  if ((data[0] & 1U) != 0U) bytes.resize(at);
  (void)pkg::parse(bytes);
  return 0;
}
