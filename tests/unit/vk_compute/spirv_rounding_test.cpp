// The rounding of float16 asked of the driver (spirv_rounding.h): the module it writes, then what the device
// does with it.
#include "gpu/vulkan/compute/spirv_rounding.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "kirari_vk_compute_spirv.h"
#include "kirari_vk_compute_tests_spirv.h"
#include "rig.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

constexpr std::uint32_t kEntryPoint = 15, kExecutionMode = 16, kCapability = 17;
constexpr std::uint32_t kRoundingModeRte = 4467, kModeRte = 4462;

struct Instruction {
  std::size_t at;
  std::uint32_t op;
  std::span<const std::uint32_t> words;
};
std::vector<Instruction> instructions(std::span<const std::uint32_t> module) {
  std::vector<Instruction> out;
  for (std::size_t at = 5; at < module.size();) {
    const std::uint32_t count = module[at] >> 16U;
    REQUIRE(count > 0);
    REQUIRE(at + count <= module.size());
    out.push_back({at, module[at] & 0xFFFFU, module.subspan(at, count)});
    at += count;
  }
  return out;
}

}  // namespace

TEST_CASE("Rounding: every embedded module with float16 asks for the nearest value, once",
          "[vk_compute][rounding]") {
  std::size_t asked = 0;
  for (const spirv::SpirvShader& shader : spirv::shaders()) {
    INFO(shader.name);
    const std::vector<std::uint32_t> made = spirv_float16_to_nearest(shader.words);
    if (made.size() == shader.words.size()) continue;
    ++asked;
    // Two words of capability, four of execution mode: a compute shader has one entry point.
    CHECK(made.size() == shader.words.size() + 6);
    std::size_t capabilities = 0, modes = 0, entry = 0, mode = 0;
    std::uint32_t name = 0;
    bool capabilities_first = true, others = false;
    for (const Instruction& i : instructions(made)) {
      if (i.op == kCapability) {
        capabilities_first = capabilities_first && !others;
        if (i.words[1] == kRoundingModeRte) ++capabilities;
      } else {
        others = true;
      }
      if (i.op == kEntryPoint) {
        entry = i.at;
        name = i.words[2];
      }
      if (i.op == kExecutionMode && i.words[2] == kModeRte) {
        ++modes;
        mode = i.at;
        CHECK(i.words[1] == name);
        CHECK(i.words[3] == 16);
      }
    }
    CHECK(capabilities_first);
    CHECK(capabilities == 1);
    CHECK(modes == 1);
    CHECK(mode > entry);
    CHECK(spirv_float16_to_nearest(made) == made);
  }
  CHECK(asked > 0);
}

TEST_CASE("Rounding: a module without float16, cut short or older than SPIR-V 1.4 stays as it is",
          "[vk_compute][rounding]") {
  const auto same = [](std::span<const std::uint32_t> words) {
    const std::vector<std::uint32_t> made = spirv_float16_to_nearest(words);
    return std::ranges::equal(made, words);
  };
  CHECK(same({}));
  CHECK(same(test_shaders::words("transfer")));
  const std::span<const std::uint32_t> module = test_shaders::words("rounding");
  CHECK_FALSE(same(module));
  std::vector<std::uint32_t> cut(module.begin(), module.end());
  cut.push_back(4U << 16U | kExecutionMode);  // an instruction of four words, one left
  CHECK(same(cut));
  std::vector<std::uint32_t> old(module.begin(), module.end());
  old[1] = 0x00010300;
  CHECK(same(old));
}

TEST_CASE("Rounding: a float stored in float16 goes to the nearest value, ties to even",
          "[vk_compute][rounding]") {
  Rig rig = make_rig();
  require_f16(rig);
  if (!rig.context->caps().float16_to_nearest) SKIP("the device rounds float16 as it likes");
  // Between two float16 of each power of two: just above the first, at the middle on either side, just below
  // the second; from an even and from an odd first, with both signs.
  std::vector<float> values;
  for (int exponent = -14; exponent <= 15; ++exponent)
    for (const int first : {512, 513})
      for (const float part : {.001F, .25F, .499F, .5F, .501F, .75F, .999F})
        for (const float sign : {1.F, -1.F})
          values.push_back(sign * std::ldexp(1024.F + static_cast<float>(first) + part, exponent - 10));
  Buffer src = make_buffer(rig, values.size() * sizeof(float));
  Buffer dst = make_buffer(rig, values.size() * sizeof(std::uint16_t));
  write_bytes(rig, src, std::as_bytes(std::span(values)));
  record_and_run(rig, [&](Recorder& recorder) -> Done {
    auto pipeline =
        rig.pipelines->get({.shader = "rounding", .buffers = 2, .spirv = test_shaders::words("rounding")});
    if (!pipeline) return std::unexpected(pipeline.error());
    const std::array buffers{src.view(), dst.view()};
    return recorder.dispatch(**pipeline, buffers, {}, {},
                             {(static_cast<std::uint32_t>(values.size()) + 63) / 64, 1, 1});
  });
  const std::vector<std::uint16_t> read = read_as<std::uint16_t>(rig, dst, values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    INFO(values[i]);
    CHECK(read[i] == kernels::ref::float_to_half(values[i]));
  }
}
