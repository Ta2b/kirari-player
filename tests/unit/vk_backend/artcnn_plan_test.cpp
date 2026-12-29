// What the kernels of ArtCNN do on a card (nets/artcnn/plan.h), without a card: the frame covered once by the
// strips and the pieces, the limits of the device, the shared memory that the host counts against the one
// that each module declares, and the weights of the matrix units, as many as their kernel reads.
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/binary_file.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/artcnn/engine.h"
#include "gpu/vulkan/backend/nets/artcnn/pack.h"
#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "gpu/vulkan/backend/nets/artcnn/race.h"
#include "kirari_vk_backend_spirv.h"
#include "onnx/artcnn_native.h"
#include "spirv_shared.h"

namespace kirari::gpu::vk::test {
namespace {

using artcnn::Form;
using artcnn::Frame;
using artcnn::Groups;
using artcnn::Sums;

// A Radeon; the shared memory is that of AMD's own driver unless said otherwise.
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

// A GeForce under NVIDIA's driver, with its matrix units.
DeviceProfile geforce(GpuFamily family) {
  DeviceProfile card;
  card.family = family;
  card.driver = DriverKind::NvidiaProprietary;
  card.matrix_thin = true;
  card.target.compute_units = 40;
  card.target.f16_storage = true;
  card.target.f16_math = true;
  card.target.subgroup_min = card.target.subgroup_max = 32;
  card.target.max_shared_memory = 49152;
  card.target.max_workgroup_invocations = 1024;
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
    if (!shader.name.starts_with("artcnn_") || shader.name.starts_with("artcnn_held_")) continue;
    ++modules;
    const bool matrices = shader.name.contains("matrix");
    for (const std::uint32_t strip : {64U, 128U, 256U}) {
      INFO(shader.name << ", " << strip << " columns");
      const Form form{.inputs = matrices ? 8U : 0U,
                      .channels = shader.name.starts_with("artcnn_c32") ? 32U : 16U,
                      .strip = strip};
      const auto declared = spirv_shared_bytes(shader.words, spec_constants(form.constants()));
      REQUIRE(declared);
      CHECK(*declared == form.shared_bytes());
    }
  }
  CHECK(modules == 10);
}

TEST_CASE("ArtCNN's kernel: strips and pieces cover the frame, and none is left over",
          "[vk_backend][artcnn][no_device]") {
  for (const std::uint32_t channels : {16U, 32U})
    for (const std::uint32_t units : {0U, 1U, 4U, 16U, 32U, 60U, 96U})
      for (const Frame frame : {Frame{1, 1}, Frame{2, 3}, Frame{480, 854}, Frame{540, 960}, Frame{719, 1279},
                                Frame{1080, 1920}, Frame{2160, 3840}}) {
        const std::vector<Form> forms = artcnn::forms(channels, frame, radeon(), false);
        REQUIRE(forms.size() == 1);
        for (const Form& form : forms) {
          CHECK(form.strip / 2 % form.subgroup == 0);
          CHECK(form.shared_bytes() <= 32768);
          CHECK(!net::spirv::words(form.shader()).empty());
          const std::vector<std::uint32_t> cuts = artcnn::cuts(form, frame, units);
          REQUIRE_FALSE(cuts.empty());
          for (const std::uint32_t rows : cuts) {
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
  card = radeon();
  card.target.subgroup_min = card.target.subgroup_max = 0;  // no size can be required
  CHECK(strip(16, card) == 0);
  CHECK(artcnn::forms(48, frame, radeon(), false).empty());
}

TEST_CASE("ArtCNN's kernel: the matrix units where they are offered, the lanes elsewhere",
          "[vk_backend][artcnn][no_device]") {
  const Frame frame{1080, 1920};
  const auto inputs = [](const DeviceProfile& card, const Frame& of, std::uint32_t channels = 16,
                         bool strict = false) {
    const std::vector<Form> forms = artcnn::forms(channels, of, card, strict);
    REQUIRE(forms.size() == 1);
    return forms[0].inputs;
  };
  // A product of sixteen inputs is only right on the cards after Turing, and only faster on Ada.
  CHECK(inputs(geforce(GpuFamily::NvidiaTuring), frame) == 8);
  CHECK(inputs(geforce(GpuFamily::NvidiaAmpere), frame) == 8);
  CHECK(inputs(geforce(GpuFamily::NvidiaAda), frame) == 16);
  CHECK(inputs(geforce(GpuFamily::NvidiaBlackwell), frame) == 8);

  const DeviceProfile card = geforce(GpuFamily::NvidiaTuring);
  for (const std::uint32_t channels : {16U, 32U}) {
    const Form form = artcnn::forms(channels, frame, card, false).front();
    const std::string name = "artcnn_c" + std::to_string(channels) + "_matrix";
    CHECK(form.shader() == name + "8");
    CHECK(Form{.inputs = 16, .channels = channels}.shader() == name + "16");
    CHECK(!net::spirv::words(name + "8").empty());
    CHECK(!net::spirv::words(name + "16").empty());
    CHECK(form.constants().empty());
    CHECK(form.lanes() == (channels == 32 ? 256U : 384U));
    // A group for each unit, whatever the frame.
    CHECK(artcnn::cuts(form, frame, card.target.compute_units) == std::vector<std::uint32_t>{40});
    const Groups groups = artcnn::groups_of(form, frame, 40);
    CHECK(groups.strips == 40);
    CHECK(groups.pieces == 1);
    const auto [small, cut] = artcnn::sample_of(form, {1079, 1920});
    CHECK(small == Frame{23, 130});
    CHECK(artcnn::forms(channels, small, card, false).front() == form);
    CHECK(cut == 5);
  }

  // The strips read pairs of columns of the frame.
  CHECK(inputs(card, {2, 64}) == 8);
  CHECK(inputs(card, {1, 64}) == 0);
  CHECK(inputs(card, {1080, 62}) == 0);
  CHECK(inputs(card, {1080, 1919}) == 0);
  CHECK(inputs(card, frame, 32) == 8);
  CHECK(inputs(card, frame, 16, true) == 0);
  const auto without = [&](auto change) {
    DeviceProfile less = card;
    change(less);
    return inputs(less, frame) == 0;
  };
  CHECK(without([](DeviceProfile& c) { c.target.compute_units = 0; }));
  CHECK(without([](DeviceProfile& c) { c.target.max_shared_memory = 32768; }));
  CHECK(without([](DeviceProfile& c) { c.target.max_workgroup_invocations = 256; }));
  CHECK(without([](DeviceProfile& c) { c.target.subgroup_min = c.target.subgroup_max = 16; }));
  CHECK(without([](DeviceProfile& c) { drop_matrices(c); }));
}

// However many groups a unit takes at once, one of the heights must not leave most of the card idle at the
// end.
TEST_CASE("ArtCNN's kernels: held weights where the driver keeps them in registers",
          "[vk_backend][artcnn][no_device]") {
  const Frame frame{1080, 1920};
  DeviceProfile card = geforce(GpuFamily::NvidiaTuring);
  card.matrix_thin = false;
  for (const std::uint32_t channels : {16U, 32U}) {
    card.target.resident = false;
    CHECK(std::ranges::none_of(artcnn::forms(channels, frame, card, false),
                               [](const Form& form) { return form.held.has_value(); }));
    card.target.resident = true;
    // Their sums are in float16.
    CHECK(std::ranges::none_of(artcnn::forms(channels, frame, card, true),
                               [](const Form& form) { return form.held.has_value(); }));
    const std::vector<Form> offered = artcnn::forms(channels, frame, card, false);
    REQUIRE(offered.size() == (channels == 16 ? 3 : 2));
    CHECK_FALSE(offered.front().held);
    const Form& form = offered[1];
    REQUIRE(form.held);
    std::uint32_t declared = form.held->wide.shared_bytes();
    for (const auto& [module, constants] :
         {std::pair{artcnn::kHeldHead, form.held->head_constants(channels)},
          std::pair{artcnn::kHeldTail, form.held->tail_constants(channels)}}) {
      const auto bytes = spirv_shared_bytes(net::spirv::words(module), spec_constants(constants));
      REQUIRE(bytes);
      declared = std::max(declared, static_cast<std::uint32_t>(*bytes));
    }
    CHECK(form.shared_bytes() == declared);
    // As many lanes as the pixels and the colours that they share.
    CHECK(form.held->tail_lanes(channels) >= (2 * form.held->band + 2) * form.held->step);
    for (const std::uint32_t cut : artcnn::cuts(form, frame, 40)) {
      const Groups groups = artcnn::groups_of(form, frame, cut);
      CHECK(cut % form.held->step == 0);
      CHECK(groups.strips * cut >= frame.width);
      CHECK((groups.strips - 1) * cut < frame.width);
      CHECK(groups.pieces * 2 * form.held->band >= frame.height);
    }
  }
}

TEST_CASE("ArtCNN's single kernel on held weights: its shared memory, its strips and its pieces",
          "[vk_backend][artcnn][no_device]") {
  const Form form{.channels = 16, .whole = artcnn::Whole{}};
  const auto bytes =
      spirv_shared_bytes(net::spirv::words(artcnn::kHeldWhole), spec_constants(form.constants()));
  REQUIRE(bytes);
  CHECK(form.shared_bytes() == *bytes);
  CHECK(form.shared_bytes() <= 32768);  // of a Radeon and of Apple's chips
  for (const Frame frame : {Frame{1080, 1920}, Frame{719, 1277}, Frame{3, 2}})
    for (const std::uint32_t cut : artcnn::cuts(form, frame, 40)) {
      const Groups groups = artcnn::groups_of(form, frame, cut);
      CHECK(cut % 4 == 0);
      CHECK(groups.strips * form.whole->leaving() >= frame.width);
      CHECK((groups.strips - 1) * form.whole->leaving() < frame.width);
      CHECK(groups.pieces * cut >= frame.height);
      CHECK((groups.pieces - 1) * cut < frame.height);
    }
}

TEST_CASE("ArtCNN's kernel: the pieces fill the card", "[vk_backend][artcnn][no_device]") {
  for (const Frame frame : {Frame{720, 1280}, Frame{1080, 1920}, Frame{2160, 3840}})
    for (std::uint32_t units = 4; units <= 96; ++units) {
      const Form form = artcnn::forms(16, frame, radeon(), false).back();
      const std::vector<std::uint32_t> heights = artcnn::cuts(form, frame, units);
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

TEST_CASE("ArtCNN's kernel: the key of its artifact says its frame, its cut and its form",
          "[vk_backend][artcnn][no_device]") {
  const Form form = artcnn::forms(16, {1080, 1920}, radeon(), false).front();
  const ArtcnnKey key{.frame = {1080, 1920}, .cut = 54, .form = form.key()};
  CHECK(artcnn_artifact_key_parse(artcnn_artifact_key(key)) == key);
  const auto differs = [&](auto change) {
    Form other = form;
    change(other);
    return other.key() != form.key();
  };
  CHECK(differs([](Form& f) { f.sums = Sums::Float; }));
  CHECK(differs([](Form& f) { f.inputs = 8; }));
  CHECK(differs([](Form& f) { f.ahead = 0; }));
  CHECK(differs([](Form& f) { f.channels = 32; }));
  CHECK(differs([](Form& f) { f.strip = 64; }));
  CHECK(differs([](Form& f) { f.subgroup = 16; }));
  for (const char* const bad :
       {"", "artcnn-vk:", "artcnn-vk:1080", "artcnn-vk:1080x", "artcnn-vk:0x4:6:a", "artcnn-vk:-2x4:6:a",
        "artcnn-vk:4x4:x:a", "artcnn-vk:4x4:0:a", "artcnn-vk:4x4:6:", "artcnn-vk:4x4:a",
        "tfix-fused-vk:1080x1920", "00112233445566aa"})
    CHECK_FALSE(artcnn_artifact_key_parse(bad));
}

TEST_CASE("ArtCNN's races: the last ones are kept, the others run again", "[vk_backend][artcnn][no_device]") {
  const kirari::test::ScratchDir dir("artcnn-races");
  const std::filesystem::path file = dir.path() / "races.txt";
  CHECK_FALSE(read_artcnn_times(file, 7));
  const auto times = [](double graph_ms) {
    return ArtcnnTimes{.form = "artcnn_c16_f16:0:128:32",
                       .cut = 54,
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

TEST_CASE("ArtCNN's kernel: as many matrices of weights as the matrix units read",
          "[vk_backend][artcnn][no_device]") {
  // Where the matrices end, after kLastCorners in artcnn_matrix_c16.comp and artcnn_matrix_c32.comp: sixteen
  // inputs by eight outputs in float16 each.
  struct Model {
    std::uint32_t channels;
    const char* file;
    std::size_t matrices;
  };
  constexpr std::size_t kWords = 64;
  for (const auto& [channels, file, matrices] :
       {Model{16, "2x_ArtCNN_C4F16_rgb_fp16.onnx", 196}, Model{32, "2x_ArtCNN_C4F32_rgb_fp16.onnx", 579}}) {
    INFO(file);
    const auto bytes =
        core::read_binary_file(std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) / file, 1U << 20U);
    REQUIRE(bytes);
    const auto net = onnx::artcnn_native(*bytes);
    REQUIRE(net);
    const Form form{.inputs = 8, .channels = channels, .strip = 64, .subgroup = 32};
    CHECK(artcnn::pack(*net, form).size() == matrices * kWords);
  }
}

}  // namespace
}  // namespace kirari::gpu::vk::test
