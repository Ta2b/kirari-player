// What the kernel of ArtCNN does on a card (nets/artcnn/plan.h), without a card: the frame covered once by
// the strips and the pieces, the limits of the device, and the shared memory that the host counts against the
// one that each module declares.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/artcnn/engine.h"
#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "gpu/vulkan/backend/nets/artcnn/race.h"
#include "kirari_vk_backend_spirv.h"
#include "spirv_shared.h"

namespace kirari::gpu::vk::test {
namespace {

using artcnn::Frame;
using artcnn::Plan;
using artcnn::Sums;

// A Radeon without matrix units; the shared memory is that of AMD's own driver unless said otherwise.
DeviceProfile radeon(std::uint32_t shared = 32768) {
  DeviceProfile card;
  card.family = GpuFamily::AmdBeforeRdna3;
  card.target.f16_storage = true;
  card.target.f16_math = true;
  card.target.subgroup_min = 32;
  card.target.subgroup_max = 64;
  card.target.max_shared_memory = shared;
  card.target.max_workgroup_invocations = 1024;
  return card;
}

// The columns that the strips make, the first one six short of its width, the others ten (artcnn_group.glsl).
std::uint32_t covered(const Plan& plan, std::uint32_t strips) {
  return strips * (plan.strip - 10) + 4;
}

TEST_CASE("ArtCNN's kernel: the shared memory that the host counts is the module's",
          "[vk_backend][artcnn][no_device]") {
  int modules = 0;
  for (const auto& shader : net::spirv::shaders()) {
    if (!shader.name.starts_with("artcnn_")) continue;
    ++modules;
    const std::uint32_t channels = shader.name.starts_with("artcnn_c32") ? 32 : 16;
    for (const std::uint32_t strip : {64U, 128U, 256U}) {
      INFO(shader.name << ", " << strip << " columns");
      const std::array<std::uint32_t, 2> constants{strip, strip * (channels / 16)};
      const auto declared = spirv_shared_bytes(shader.words, spec_constants(constants));
      REQUIRE(declared);
      CHECK(*declared == artcnn::shared_bytes(channels, strip));
    }
  }
  CHECK(modules == 6);
}

TEST_CASE("ArtCNN's kernel: strips and pieces cover the frame, and none is left over",
          "[vk_backend][artcnn][no_device]") {
  for (const std::uint32_t channels : {16U, 32U})
    for (const std::uint32_t units : {0U, 1U, 4U, 16U, 32U, 60U, 96U})
      for (const Frame frame : {Frame{1, 1}, Frame{2, 3}, Frame{480, 854}, Frame{540, 960}, Frame{719, 1279},
                                Frame{1080, 1920}, Frame{2160, 3840}}) {
        INFO(channels << " channels, " << units << " units, " << frame.width << "×" << frame.height);
        const auto plan = artcnn::plan(channels, frame, radeon(), units, false);
        REQUIRE(plan);
        CHECK(plan->rows % 2 == 0);
        CHECK(covered(*plan, plan->strips) >= frame.width);
        CHECK((plan->strips == 1 || covered(*plan, plan->strips - 1) < frame.width));
        CHECK(plan->pieces * plan->rows >= frame.height);
        CHECK((plan->pieces - 1) * plan->rows < frame.height);
        CHECK(plan->strip / 2 % plan->subgroup == 0);
        CHECK(artcnn::shared_bytes(channels, plan->strip) <= 32768);
        CHECK(!net::spirv::words(plan->shader()).empty());
      }
}

TEST_CASE("ArtCNN's kernel: the strip follows the shared memory, the subgroup the strip",
          "[vk_backend][artcnn][no_device]") {
  const Frame frame{1080, 1920};
  const auto strip = [&](std::uint32_t channels, const DeviceProfile& card) {
    const auto plan = artcnn::plan(channels, frame, card, 0, false);
    return plan ? plan->strip : 0;
  };
  // 32 KB: AMD's own driver, NVIDIA's; 64 KB: RADV.
  CHECK(strip(16, radeon()) == 128);
  CHECK(strip(32, radeon()) == 64);
  CHECK(strip(32, radeon(65536)) == 128);
  CHECK(strip(16, radeon(16384)) == 64);
  CHECK(strip(32, radeon(16384)) == 0);
  CHECK(artcnn::plan(16, frame, radeon(), 0, false)->subgroup == 64);
  CHECK(artcnn::plan(32, frame, radeon(), 0, false)->subgroup == 32);

  DeviceProfile card = radeon();
  card.target.max_workgroup_invocations = 100;
  CHECK(strip(16, card) == 64);
  card = radeon();
  card.target.f16_math = false;
  CHECK(strip(16, card) == 0);
  card = radeon();
  card.target.subgroup_min = card.target.subgroup_max = 0;  // no size can be required
  CHECK(strip(16, card) == 0);
  CHECK_FALSE(artcnn::plan(48, frame, radeon(), 0, false));
}

// Whatever the number of units, the last groups must not leave most of them idle.
TEST_CASE("ArtCNN's kernel: the pieces fill the card", "[vk_backend][artcnn][no_device]") {
  for (const Frame frame : {Frame{720, 1280}, Frame{1080, 1920}, Frame{2160, 3840}})
    for (std::uint32_t units = 4; units <= 96; ++units) {
      const Plan plan = artcnn::plan(16, frame, radeon(), units, false).value();
      const std::uint32_t groups = plan.strips * plan.pieces, at_once = 2 * units;
      const std::uint32_t turns = (groups + at_once - 1) / at_once;
      INFO(units << " units, " << frame.width << "×" << frame.height << ": " << plan.strips << " × "
                 << plan.pieces << " groups, " << turns << " turns");
      CHECK(10 * groups >= 8 * turns * at_once);
      CHECK(plan.rows >= 16);
    }
}

TEST_CASE("ArtCNN's kernel: the sums and the read-ahead that a card takes",
          "[vk_backend][artcnn][no_device]") {
  const auto plan = [](const DeviceProfile& card, bool strict) {
    return artcnn::plan(16, {1080, 1920}, card, 0, strict).value();
  };
  DeviceProfile card = radeon();
  CHECK(plan(card, false).sums == Sums::Half);
  CHECK(plan(card, true).sums == Sums::Float);
  CHECK(plan(card, false).ahead == 3);
  card.target.f16_dot2 = true;
  CHECK(plan(card, false).sums == Sums::Paired);
  CHECK(plan(card, true).sums == Sums::Paired);
  card.target.f16_dot2_glsl = true;
  CHECK(plan(card, false).sums == Sums::Float);
  card.family = GpuFamily::NvidiaTuring;
  CHECK(plan(card, false).ahead == 0);
}

TEST_CASE("ArtCNN's kernel: the key of its artifact says its frame and what was checked",
          "[vk_backend][artcnn][no_device]") {
  const Frame frame{1080, 1920};
  const Plan plan = artcnn::plan(16, frame, radeon(), 16, false).value();
  const std::string key = artcnn_artifact_key(frame, plan);
  CHECK(artcnn_artifact_key_parse(key) == frame);
  Plan other = plan;
  other.sums = Sums::Float;
  CHECK(artcnn_artifact_key(frame, other) != key);
  other = plan;
  other.ahead = 0;
  CHECK(artcnn_artifact_key(frame, other) != key);
  other = plan;
  other.rows += 2;
  CHECK(artcnn_artifact_key(frame, other) != key);
  for (const char* const bad : {"", "artcnn-vk:", "artcnn-vk:1080", "artcnn-vk:1080x", "artcnn-vk:0x4:a",
                                "artcnn-vk:-2x4:a", "tfix-fused-vk:1080x1920", "00112233445566aa"})
    CHECK_FALSE(artcnn_artifact_key_parse(bad));
}

TEST_CASE("ArtCNN's races: the last ones are kept, the others run again", "[vk_backend][artcnn][no_device]") {
  const kirari::test::ScratchDir dir("artcnn-races");
  const std::filesystem::path file = dir.path() / "races.txt";
  CHECK_FALSE(read_artcnn_times(file, 7));
  for (std::uint64_t key = 0; key <= kArtcnnRacesKept; ++key)
    REQUIRE(write_artcnn_times(
        file, key, {.kernel_ms = 2.5, .graph_ms = 20.0 + static_cast<double>(key), .loss_db = 70.25}));
  CHECK_FALSE(read_artcnn_times(file, 0));  // the oldest one left
  REQUIRE(write_artcnn_times(file, 1, {.kernel_ms = 9.0, .graph_ms = 4.0, .loss_db = 70.25}));
  const auto again = read_artcnn_times(file, 1);
  REQUIRE(again);
  CHECK(again->graph_ms == 4.0);
  CHECK_FALSE(again->kernel_wins());
  const auto last = read_artcnn_times(file, kArtcnnRacesKept);
  REQUIRE(last);
  CHECK(last->kernel_ms == 2.5);
  CHECK(last->graph_ms == 20.0 + static_cast<double>(kArtcnnRacesKept));
  CHECK(last->loss_db == 70.25);
  CHECK(last->kernel_wins());

  for (const char* const bad : {"0000000000000007 ", "0000000000000007 1.5", "0000000000000007 1.5 x 60\n",
                                "0000000000000007 0 3 60\n", "0000000000000007 nan 3 60\n"}) {
    INFO(bad);
    std::ofstream(file, std::ios::binary | std::ios::trunc) << bad;
    CHECK_FALSE(read_artcnn_times(file, 7));
  }
}

}  // namespace
}  // namespace kirari::gpu::vk::test
