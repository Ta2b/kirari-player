// Outputs compared on the host; the contract is in agreement.h. The loops keep to what a compiler turns into
// vectors: one block of floats at a time, no early exit within it.
#include "gpu/vulkan/backend/tune/agreement.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/parallel.h"
#include "kernels/ref/half.h"

namespace kirari::gpu::vk::net {
namespace {

// The floats of a block of the two outputs hold in the processor's first cache.
constexpr std::size_t kBlock = 1024;
using Block = std::array<float, kBlock>;
// What a thread takes at a time, and the threads: beyond four, memory gives no more.
constexpr std::size_t kPart = 512 * kBlock;
constexpr unsigned kThreads = 4;

std::size_t value_bytes(lower::DataType type) {
  if (type == lower::DataType::F16) return 2;
  return type == lower::DataType::F32 ? 4 : 0;
}

// count values from `at` on.
void read(OutputBytes from, std::size_t at, std::size_t count, Block& into) {
  if (from.type != lower::DataType::F16) {
    std::memcpy(into.data(), from.bytes.data() + (4 * at), 4 * count);
    return;
  }
  std::array<std::uint16_t, kBlock> halves;
  std::memcpy(halves.data(), from.bytes.data() + (2 * at), 2 * count);
  kernels::ref::halves_to_floats(std::span(halves).first(count), std::span(into).first(count));
}

// block(at, count) for each block of the part k of `values` values.
template <class Each>
void by_blocks(std::size_t k, std::size_t values, const Each& block) {
  const std::size_t end = std::min(values, (k + 1) * kPart);
  for (std::size_t at = k * kPart; at < end; at += kBlock) block(at, std::min(kBlock, end - at));
}

std::size_t part_count(std::size_t values) {
  return (values + kPart - 1) / kPart;
}

template <class Part>
void shared_out(std::size_t values, const Part& part) {
  in_parallel("output-check", part_count(values), working_threads(kThreads), part);
}

// The largest finite magnitude of a block: without their signs, floats are in the order of their bits.
std::int32_t peak_bits(const Block& values, std::size_t count) {
  constexpr std::int32_t kInfinity = 0x7F80'0000;
  std::int32_t peak = 0;
  for (std::size_t k = 0; k < count; ++k) {
    const std::int32_t bits = std::bit_cast<std::int32_t>(values[k]) & 0x7FFF'FFFF;
    peak = std::max(peak, bits < kInfinity ? bits : 0);
  }
  return peak;
}

// The values of a block out of tolerance.
int count_apart(const Block& out, const Block& reference, std::size_t count, float of_peak, float of_value) {
  int apart = 0;
  for (std::size_t k = 0; k < count; ++k) {
    // False when either is a NaN.
    const bool within =
        std::abs(out[k] - reference[k]) <= of_peak + (of_value * std::abs(reference[k])) + 1e-3F;
    const bool both_nan = std::isnan(out[k]) && std::isnan(reference[k]);
    apart += static_cast<int>(!within) & static_cast<int>(!both_nan);
  }
  return apart;
}

}  // namespace

std::size_t OutputBytes::values() const {
  const std::size_t size = value_bytes(type);
  return size == 0 ? 0 : bytes.size() / size;
}

bool agrees(OutputBytes out, OutputBytes reference, bool low) {
  const std::size_t values = reference.values();
  if (out.values() != values) return false;
  if (values == 0) return true;
  std::vector<std::int32_t> peaks(part_count(values));
  shared_out(values, [&](std::size_t k) {
    std::int32_t peak = 0;
    by_blocks(k, values, [&](std::size_t at, std::size_t count) {
      Block wants;
      read(reference, at, count, wants);
      peak = std::max(peak, peak_bits(wants, count));
    });
    peaks[k] = peak;
  });
  const float of_peak = (low ? 0.03F : 0.01F) * std::bit_cast<float>(std::ranges::max(peaks));
  const float of_value = low ? 0.02F : 0.01F;
  std::atomic<bool> agreed{true};
  shared_out(values, [&](std::size_t k) {
    by_blocks(k, values, [&](std::size_t at, std::size_t count) {
      if (!agreed) return;
      Block gots;
      Block wants;
      read(out, at, count, gots);
      read(reference, at, count, wants);
      if (count_apart(gots, wants, count, of_peak, of_value) != 0) agreed = false;
    });
  });
  return agreed;
}

Gap output_gap(OutputBytes out, OutputBytes reference) {
  Gap all;
  const std::size_t values = std::min(out.values(), reference.values());
  std::vector<Gap> parts(part_count(values));
  shared_out(values, [&](std::size_t k) {
    Gap gap;
    by_blocks(k, values, [&](std::size_t at, std::size_t count) {
      Block gots;
      Block wants;
      read(out, at, count, gots);
      read(reference, at, count, wants);
      for (std::size_t i = 0; i < count; ++i) {
        const double got = gots[i];
        const double want = wants[i];
        gap.squared += (got - want) * (got - want);
        gap.energy += want * want;
        gap.peak = std::max(gap.peak, std::abs(want));
        gap.out_finite = gap.out_finite && std::isfinite(got);
        gap.reference_finite = gap.reference_finite && std::isfinite(want);
      }
    });
    parts[k] = gap;
  });
  for (const Gap& part : parts) {
    all.squared += part.squared;
    all.energy += part.energy;
    all.peak = std::max(all.peak, part.peak);
    all.out_finite = all.out_finite && part.out_finite;
    all.reference_finite = all.reference_finite && part.reference_finite;
  }
  return all;
}

}  // namespace kirari::gpu::vk::net
