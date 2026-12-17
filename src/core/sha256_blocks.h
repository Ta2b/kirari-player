// The core of SHA-256 (FIPS 180-4): the compression of 64-byte blocks, shared by core::Sha256 and
// onnx::Sha256. The x86 SHA instructions when the processor has them (cpuid), otherwise the portable code.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace kirari::core {

void sha256_blocks(std::array<std::uint32_t, 8>& state, const std::uint8_t* data, std::size_t count);

// The portable code alone, whatever the processor: on a machine with SHA instructions (every target machine),
// the portable path never runs in sha256_blocks, and a regression in either would go unnoticed. Exposed so
// that a test compares both paths.
void sha256_blocks_portable(std::array<std::uint32_t, 8>& state, const std::uint8_t* data, std::size_t count);

}  // namespace kirari::core
