// Two outputs compared on the host (tune/agreement.h) against the definition of the tolerance and of the
// sums, value by value: sizes around a block (1,024 values) and a thread's part (524,288), in both types.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "gpu/vulkan/backend/tune/agreement.h"
#include "kernels/ref/half.h"
#include "net_rig.h"

using namespace kirari::gpu::vk::test;
namespace lw = kirari::lower;
namespace net = kirari::gpu::vk::net;
namespace ref = kirari::kernels::ref;

namespace {

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInfinity = std::numeric_limits<float>::infinity();

// A tensor as the card writes it, and the floats that it holds.
struct Output {
  lw::DataType type = lw::DataType::F32;
  std::vector<std::byte> bytes;

  Output(lw::DataType stored, const std::vector<float>& values) : type(stored) {
    const std::size_t size = type == lw::DataType::F16 ? 2 : 4;
    bytes.resize(values.size() * size);
    for (std::size_t k = 0; k < values.size(); ++k) set(k, values[k]);
  }
  void set(std::size_t k, float value) {
    if (type == lw::DataType::F16) {
      const std::uint16_t half = ref::float_to_half(value);
      std::memcpy(bytes.data() + (2 * k), &half, 2);
    } else {
      std::memcpy(bytes.data() + (4 * k), &value, 4);
    }
  }
  std::vector<float> values() const {
    std::vector<float> out(view().values());
    for (std::size_t k = 0; k < out.size(); ++k) {
      if (type == lw::DataType::F16) {
        std::uint16_t half = 0;
        std::memcpy(&half, bytes.data() + (2 * k), 2);
        out[k] = ref::half_to_float(half);
      } else {
        std::memcpy(&out[k], bytes.data() + (4 * k), 4);
      }
    }
    return out;
  }
  net::OutputBytes view() const { return {.bytes = bytes, .type = type}; }
};

bool agrees_by_value(const std::vector<float>& out, const std::vector<float>& reference, bool low) {
  float peak = 0.0F;
  for (const float v : reference)
    if (std::isfinite(v)) peak = std::max(peak, std::abs(v));
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (std::isnan(out[k]) != std::isnan(reference[k])) return false;
    if (std::isnan(reference[k])) continue;
    const float slack = ((low ? 0.03F : 0.01F) * peak) + ((low ? 0.02F : 0.01F) * std::abs(reference[k]));
    if (!(std::abs(out[k] - reference[k]) <= slack + 1e-3F)) return false;
  }
  return true;
}

constexpr std::size_t kSizes[] = {1, 1023, 1024, 1025, 524'288 + 1025};

}  // namespace

TEST_CASE("Output check: the tolerance, value by value", "[vk_backend][autotune][no_device]") {
  std::size_t agreed = 0;
  std::size_t refused = 0;
  for (const lw::DataType type : {lw::DataType::F16, lw::DataType::F32}) {
    for (const std::size_t size : kSizes) {
      const Output reference(type, test_values(type, {static_cast<std::int64_t>(size)}, 11).f);
      const std::vector<float> wanted = reference.values();
      for (const std::size_t at : {std::size_t{0}, size / 2, size - 1}) {
        // One value moved, up to either side of the four tolerances, or not finite.
        for (const float got :
             {wanted[at], wanted[at] + 0.009F, wanted[at] - 0.015F, wanted[at] + 0.022F, wanted[at] - 0.03F,
              wanted[at] + 0.045F, wanted[at] - 0.06F, kNan, kInfinity}) {
          Output out = reference;
          out.set(at, got);
          for (const bool low : {false, true}) {
            const bool expected = agrees_by_value(out.values(), wanted, low);
            INFO(size << " values, " << got << " for " << wanted[at] << " at " << at << ", low " << low);
            CHECK(net::agrees(out.view(), reference.view(), low) == expected);
            ++(expected ? agreed : refused);
          }
        }
      }
    }
  }
  CHECK(agreed > 100);
  CHECK(refused > 100);
}

TEST_CASE("Output check: not finite, sizes and types", "[vk_backend][autotune][no_device]") {
  const auto f32 = [](const std::vector<float>& values) { return Output(lw::DataType::F32, values); };
  const Output plain = f32({1.0F, 2.0F, 3.0F});
  CHECK(net::agrees(f32({1.0F, kNan, 3.0F}).view(), f32({1.0F, kNan, 3.0F}).view(), false));
  CHECK_FALSE(net::agrees(plain.view(), f32({1.0F, kNan, 3.0F}).view(), false));
  // An infinity of the reference does not widen the tolerance of the others.
  CHECK_FALSE(net::agrees(f32({1.5F, kInfinity, 3.0F}).view(), f32({1.0F, kInfinity, 3.0F}).view(), true));
  CHECK_FALSE(net::agrees(f32({1.0F, 2.0F}).view(), plain.view(), true));
  CHECK(net::agrees(Output(lw::DataType::F16, {1.0F, 2.0F, 3.0F}).view(), plain.view(), false));
  CHECK(net::agrees({}, {}, false));
}

TEST_CASE("Output gap: the sums, value by value", "[vk_backend][autotune][no_device]") {
  using Catch::Matchers::WithinRel;
  for (const lw::DataType type : {lw::DataType::F16, lw::DataType::F32}) {
    for (const std::size_t size : kSizes) {
      const auto count = static_cast<std::int64_t>(size);
      const Output out(type, test_values(type, {count}, 5).f);
      // The float twin of a network in float16 storage: another type (tune/gate.h).
      const Output reference(lw::DataType::F32, test_values(lw::DataType::F32, {count}, 6).f);
      const std::vector<float> got = out.values();
      const std::vector<float> wanted = reference.values();
      double squared = 0.0;
      double energy = 0.0;
      double peak = 0.0;
      for (std::size_t k = 0; k < size; ++k) {
        const double apart = static_cast<double>(got[k]) - static_cast<double>(wanted[k]);
        squared += apart * apart;
        energy += static_cast<double>(wanted[k]) * static_cast<double>(wanted[k]);
        peak = std::max(peak, std::abs(static_cast<double>(wanted[k])));
      }
      const net::Gap gap = net::output_gap(out.view(), reference.view());
      INFO(size << " values");
      CHECK_THAT(gap.squared, WithinRel(squared, 1e-12));
      CHECK_THAT(gap.energy, WithinRel(energy, 1e-12));
      CHECK(gap.peak == peak);
      CHECK(gap.out_finite);
      CHECK(gap.reference_finite);
    }
  }
  const Output plain(lw::DataType::F32, {1.0F, 2.0F});
  const Output broken(lw::DataType::F32, {1.0F, kNan});
  CHECK_FALSE(net::output_gap(broken.view(), plain.view()).out_finite);
  CHECK(net::output_gap(broken.view(), plain.view()).reference_finite);
  CHECK_FALSE(net::output_gap(plain.view(), broken.view()).reference_finite);
}
