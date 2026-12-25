// What the kernel of ArtCNN does on a card (nets/artcnn/plan.h), without a card: the frame covered once by
// the strips and the pieces, the limits of the device, and the shared memory that the host counts against the
// one that each module declares.
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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

using artcnn::Form;
using artcnn::Frame;
using artcnn::Groups;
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
// One that has them, with sums in float16.
DeviceProfile with_matrices() {
  DeviceProfile card = radeon();
  card.family = GpuFamily::AmdRdna4;
  card.target.matrix_units = card.target.matrix_first = card.target.matrix_f16_acc = true;
  return card;
}

// The columns that the strips make, the first one six short of its width, the others ten (artcnn_group.glsl).
std::uint32_t covered(const Form& form, std::uint32_t strips) {
  return strips * (form.strip - 10) + 4;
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
  CHECK(modules == 12);
}

TEST_CASE("ArtCNN's kernel: strips and pieces cover the frame, and none is left over",
          "[vk_backend][artcnn][no_device]") {
  for (const std::uint32_t channels : {16U, 32U})
    for (const std::uint32_t units : {0U, 1U, 4U, 16U, 32U, 60U, 96U})
      for (const Frame frame : {Frame{1, 1}, Frame{2, 3}, Frame{480, 854}, Frame{540, 960}, Frame{719, 1279},
                                Frame{1080, 1920}, Frame{2160, 3840}}) {
        const std::vector<Form> forms = artcnn::forms(channels, frame, with_matrices(), false);
        REQUIRE(forms.size() == 2);
        for (const Form& form : forms) {
          CHECK(form.strip / 2 % form.subgroup == 0);
          CHECK(artcnn::shared_bytes(channels, form.strip) <= 32768);
          CHECK(!net::spirv::words(form.shader()).empty());
          const std::vector<std::uint32_t> heights = artcnn::heights(form, frame, units);
          REQUIRE_FALSE(heights.empty());
          for (const std::uint32_t rows : heights) {
            INFO(form.shader() << ", " << units << " units, " << frame.width << "×" << frame.height << " by "
                               << rows << " rows");
            const Groups groups = artcnn::groups_of(form, frame, rows);
            CHECK(rows % 2 == 0);
            CHECK(covered(form, groups.strips) >= frame.width);
            CHECK((groups.strips == 1 || covered(form, groups.strips - 1) < frame.width));
            CHECK(groups.pieces * rows >= frame.height);
            CHECK((groups.pieces - 1) * rows < frame.height);
          }
        }
      }
}

TEST_CASE("ArtCNN's kernel: the strip follows the shared memory, the subgroup the strip",
          "[vk_backend][artcnn][no_device]") {
  const Frame frame{1080, 1920};
  const auto strip = [&](std::uint32_t channels, const DeviceProfile& card) {
    const auto forms = artcnn::forms(channels, frame, card, false);
    return forms.empty() ? 0 : forms.back().strip;
  };
  // 32 KB: AMD's own driver, NVIDIA's; 64 KB: RADV.
  CHECK(strip(16, radeon()) == 128);
  CHECK(strip(32, radeon()) == 64);
  CHECK(strip(32, radeon(65536)) == 128);
  CHECK(strip(16, radeon(16384)) == 64);
  CHECK(strip(32, radeon(16384)) == 0);
  CHECK(artcnn::forms(16, frame, radeon(), false).back().subgroup == 64);
  CHECK(artcnn::forms(32, frame, radeon(), false).back().subgroup == 32);

  DeviceProfile card = radeon();
  card.target.max_workgroup_invocations = 100;
  CHECK(strip(16, card) == 64);
  card = radeon();
  card.target.f16_math = false;
  CHECK(strip(16, card) == 0);
  card = with_matrices();
  card.target.subgroup_min = card.target.subgroup_max = 0;  // no size can be required
  CHECK(strip(16, card) == 0);
  CHECK(artcnn::forms(48, frame, radeon(), false).empty());
}

// However many groups a unit takes at once, one of the heights must not leave most of the card idle at the
// end.
TEST_CASE("ArtCNN's kernel: the pieces fill the card", "[vk_backend][artcnn][no_device]") {
  for (const Frame frame : {Frame{720, 1280}, Frame{1080, 1920}, Frame{2160, 3840}})
    for (std::uint32_t units = 4; units <= 96; ++units) {
      const Form form = artcnn::forms(16, frame, radeon(), false).back();
      const std::vector<std::uint32_t> heights = artcnn::heights(form, frame, units);
      CHECK(heights.size() <= 4);
      for (std::uint32_t by_unit = 1; by_unit <= 4; ++by_unit) {
        const std::uint32_t at_once = by_unit * units;
        INFO(by_unit << " groups on each of " << units << " units, " << frame.width << "×" << frame.height);
        CHECK(std::ranges::any_of(heights, [&](std::uint32_t rows) {
          const Groups groups = artcnn::groups_of(form, frame, rows);
          const std::uint32_t all = groups.strips * groups.pieces, turns = (all + at_once - 1) / at_once;
          return rows >= 16 && 10 * all >= 8 * turns * at_once;
        }));
      }
    }
}

TEST_CASE("ArtCNN's kernel: the sums and the read-ahead that a card takes",
          "[vk_backend][artcnn][no_device]") {
  const auto lanes = [](const DeviceProfile& card, bool strict) {
    const auto forms = artcnn::forms(16, {1080, 1920}, card, strict);
    REQUIRE(forms.size() == 1);
    CHECK_FALSE(forms[0].tiles);
    return forms[0];
  };
  DeviceProfile card = radeon();
  CHECK(lanes(card, false).sums == Sums::Half);
  CHECK(lanes(card, true).sums == Sums::Float);
  CHECK(lanes(card, false).ahead == 3);
  card.target.f16_dot2 = true;
  CHECK(lanes(card, false).sums == Sums::Paired);
  CHECK(lanes(card, true).sums == Sums::Paired);
  card.target.f16_dot2_glsl = true;
  CHECK(lanes(card, false).sums == Sums::Float);
  card.family = GpuFamily::NvidiaTuring;
  CHECK(lanes(card, false).ahead == 0);
}

TEST_CASE("ArtCNN's kernel: the form of the matrix units comes first, where the card has them",
          "[vk_backend][artcnn][no_device]") {
  const auto forms = [](const DeviceProfile& card, bool strict) {
    auto out = artcnn::forms(16, {1080, 1920}, card, strict);
    REQUIRE_FALSE(out.empty());
    return out;
  };
  DeviceProfile card = with_matrices();
  REQUIRE(forms(card, false).size() == 2);
  const Form first = forms(card, false)[0];
  REQUIRE(first.tiles);
  CHECK(first.sums == Sums::Half);
  CHECK(first.subgroup == 32);
  CHECK(first.tiles->by_columns);
  CHECK(forms(card, true)[0].sums == Sums::Float);
  card.target.matrix_f16_acc = false;
  CHECK(forms(card, false)[0].sums == Sums::Float);
  CHECK(forms(card, false)[1].sums == Sums::Half);
  card.target.f16_dot2 = true;
  CHECK(forms(card, false)[0].sums == Sums::Paired);
  card.family = GpuFamily::NvidiaAda;
  CHECK_FALSE(forms(card, false)[0].tiles->by_columns);
  // A tile takes a subgroup of 32.
  card.target.subgroup_min = 64;
  CHECK_FALSE(forms(card, false).front().tiles);
  // Matrix units that nobody has identified: only where a check follows.
  card = with_matrices();
  card.target.matrix_first = false;
  CHECK(forms(card, false).size() == 2);
  CHECK_FALSE(forms(card, true).front().tiles);
}

TEST_CASE("ArtCNN's kernel: the key of its artifact says its frame, its pieces and its form",
          "[vk_backend][artcnn][no_device]") {
  const Form form = artcnn::forms(16, {1080, 1920}, with_matrices(), false).front();
  const ArtcnnKey key{.frame = {1080, 1920}, .rows = 54, .form = form.key()};
  CHECK(artcnn_artifact_key_parse(artcnn_artifact_key(key)) == key);
  const auto differs = [&](auto change) {
    Form other = form;
    change(other);
    return other.key() != form.key();
  };
  CHECK(differs([](Form& f) { f.sums = Sums::Float; }));
  CHECK(differs([](Form& f) { f.ahead = 0; }));
  CHECK(differs([](Form& f) { f.channels = 32; }));
  CHECK(differs([](Form& f) { f.strip = 64; }));
  CHECK(differs([](Form& f) { f.subgroup = 16; }));
  CHECK(differs([](Form& f) { f.tiles.reset(); }));
  CHECK(differs([](Form& f) { f.tiles->by_columns = false; }));
  CHECK(differs([](Form& f) { f.tiles->rows = 8; }));
  for (const char* const bad :
       {"", "artcnn-vk:", "artcnn-vk:1080", "artcnn-vk:1080x", "artcnn-vk:0x4:6:a", "artcnn-vk:-2x4:6:a",
        "artcnn-vk:4x4:7:a", "artcnn-vk:4x4:0:a", "artcnn-vk:4x4:6:", "artcnn-vk:4x4:a",
        "tfix-fused-vk:1080x1920", "00112233445566aa"})
    CHECK_FALSE(artcnn_artifact_key_parse(bad));
}

TEST_CASE("ArtCNN's races: the last ones are kept, the others run again", "[vk_backend][artcnn][no_device]") {
  const kirari::test::ScratchDir dir("artcnn-races");
  const std::filesystem::path file = dir.path() / "races.txt";
  CHECK_FALSE(read_artcnn_times(file, 7));
  const auto times = [](double graph_ms) {
    return ArtcnnTimes{.form = "artcnn_c16_f16:0:128:32",
                       .rows = 54,
                       .kernel_ms = 2.5,
                       .graph_ms = graph_ms,
                       .loss_db = 70.25};
  };
  for (std::uint64_t key = 0; key <= kArtcnnRacesKept; ++key)
    REQUIRE(write_artcnn_times(file, key, times(20.0 + static_cast<double>(key))));
  CHECK_FALSE(read_artcnn_times(file, 0));  // the oldest one left
  REQUIRE(write_artcnn_times(file, 1, times(2.25)));
  const auto again = read_artcnn_times(file, 1);
  REQUIRE(again);
  CHECK(*again == times(2.25));
  CHECK_FALSE(again->kernel_wins());
  const auto last = read_artcnn_times(file, kArtcnnRacesKept);
  REQUIRE(last);
  CHECK(*last == times(20.0 + static_cast<double>(kArtcnnRacesKept)));
  CHECK(last->kernel_wins());

  for (const char* const bad : {"0000000000000007 ", "0000000000000007 1.5",
                                "0000000000000007 1.5 x 60 54 a\n", "0000000000000007 0 3 60 54 a\n",
                                "0000000000000007 nan 3 60 54 a\n", "0000000000000007 1.5 3 60 0 a\n",
                                "0000000000000007 1.5 3 60 54\n", "0000000000000007 1.5 3 60 54 \n"}) {
    INFO(bad);
    std::ofstream(file, std::ios::binary | std::ios::trunc) << bad;
    CHECK_FALSE(read_artcnn_times(file, 7));
  }
}

}  // namespace
}  // namespace kirari::gpu::vk::test
