// The encoder of fused RIFE in one launch (nets/rife/encoder.h) against the interpreter on the same four
// layers, on random weights and images: several widths of strips, numbers of groups and layouts of the
// weights, through the emulated matrices on any device, and through its own on one that has them.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../lower/onnx_builder.h"
#include "../vk_compute/storage_image.h"
#include "backend_rig.h"
#include "fused_rig.h"
#include "gpu/vulkan/backend/nets/rife/encoder.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/nets/rife/glue.h"
#include "gpu/vulkan/backend/nets/rife/held.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "kernels/ref/half.h"
#include "lower/import.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "onnx/rife_split.h"
#include "test_models.h"

using kirari::lower::test::attr_float;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace kirari::gpu::vk::test {
namespace {

// As a file is loaded: only the shape of its input is known.
kirari::lower::Graph encoder_graph(std::int64_t h, std::int64_t w, float second_slope = 0.2F) {
  ModelBuilder m;
  m.input("x", {1, 3, h, w}, kirari::lower::onnx::kFloat16);
  std::string from = "x";
  for (int l = 0; l < 3; ++l) {
    const std::string n = std::to_string(l);
    add_weight(m, "w" + n, {16, l == 0 ? 3 : 16, 3, 3}, true, static_cast<std::size_t>(71 + l), 0.2F);
    add_weight(m, "b" + n, {16}, true, static_cast<std::size_t>(81 + l), 0.3F);
    const std::int64_t stride = l == 0 ? 2 : 1;
    m.node("Conv", {from, "w" + n, "b" + n}, {"c" + n},
           {attr_ints("pads", {1, 1, 1, 1}), attr_ints("strides", {stride, stride})});
    m.node("LeakyRelu", {"c" + n}, {"r" + n}, {attr_float("alpha", l == 1 ? second_slope : 0.2F)});
    from = "r" + n;
  }
  add_weight(m, "w3", {16, 4, 4, 4}, true, 74, 0.2F);
  add_weight(m, "b3", {4}, true, 84, 0.3F);
  m.node("ConvTranspose", {from, "w3", "b3"}, {"y"},
         {attr_ints("pads", {1, 1, 1, 1}), attr_ints("strides", {2, 2})});
  m.output("y", kirari::lower::onnx::kFloat16);
  return require_value(kirari::lower::load_onnx(m.bytes()));
}

// The colour codes and the encoding of a slot.
struct Slot {
  std::vector<std::uint32_t> colors;
  std::vector<double> encoding;  // four planes
};
// What the first block reads: the four pixels at the centre of each square of 8 × 8, side by side.
void check_first(NetRig& rig, const RifeTextures& textures, std::size_t slot,
                 const std::vector<std::byte>& colors, const std::vector<std::byte>& halves) {
  const auto width = static_cast<std::size_t>(textures.width());
  const std::size_t some_width = width / kRifeFirstSquare;
  const std::size_t some_height = static_cast<std::size_t>(textures.height()) / kRifeFirstSquare;
  const std::size_t first = textures.set().size() - 4 + (2 * slot);
  for (std::size_t kind = 0; kind < 2; ++kind) {
    const std::vector<std::byte>& whole = kind == 0 ? colors : halves;
    const std::size_t bytes = kind == 0 ? 4 : 8;
    const std::vector<std::byte> some = require_value(
        read_image(*rig.context, *rig.memory, textures.set().image(first + kind),
                   static_cast<std::uint32_t>(some_width), static_cast<std::uint32_t>(some_height), bytes));
    std::size_t wrong = 0;
    for (std::size_t y = 0; y < some_height; ++y) {
      for (std::size_t x = 0; x < some_width; ++x) {
        const std::size_t from = (((8 * (y / 2)) + 3 + (y % 2)) * width) + (8 * (x / 2)) + 3 + (x % 2);
        if (std::memcmp(some.data() + (((y * some_width) + x) * bytes), whole.data() + (from * bytes),
                        bytes) != 0)
          ++wrong;
      }
    }
    CHECK(wrong == 0);
  }
}
Slot read_slot(NetRig& rig, const RifeTextures& textures, std::size_t slot) {
  const auto width = static_cast<std::uint32_t>(textures.width());
  const auto height = static_cast<std::uint32_t>(textures.height());
  const std::size_t pixels = std::size_t{width} * height;
  Slot out;
  const std::vector<std::byte> colors =
      require_value(read_image(*rig.context, *rig.memory, textures.set().image(2 * slot), width, height, 4));
  out.colors.resize(pixels);
  std::memcpy(out.colors.data(), colors.data(), 4 * pixels);
  for (std::uint32_t& code : out.colors) code &= (1U << 30) - 1;  // two bits that the glues do not read
  const std::vector<std::byte> halves = require_value(
      read_image(*rig.context, *rig.memory, textures.set().image((2 * slot) + 1), width, height, 8));
  out.encoding.resize(4 * pixels);
  for (std::size_t p = 0; p < pixels; ++p) {
    for (std::size_t c = 0; c < 4; ++c) {
      std::uint16_t half = 0;
      std::memcpy(&half, halves.data() + (((p * 4) + c) * 2), 2);
      out.encoding[(c * pixels) + p] = static_cast<double>(kernels::ref::half_to_float(half));
    }
  }
  check_first(rig, textures, slot, colors, halves);
  return out;
}

struct Size {
  int height;
  int width;
};

// Colours below 0 and above 1 too: the codes hold them back, the layers do not.
kirari::lower::Value image_of(Size size) {
  return test_values(kirari::lower::DataType::F16, {1, 3, size.height, size.width}, 91, -0.1F, 1.1F);
}

std::vector<std::uint32_t> codes_of(const kirari::lower::Value& image) {
  const std::size_t pixels = image.f.size() / 3;
  std::vector<std::uint32_t> codes(pixels);
  for (std::size_t p = 0; p < pixels; ++p) {
    for (std::size_t c = 0; c < 3; ++c) {
      const float v = std::clamp(image.f[(c * pixels) + p], 0.0F, 1.0F) * 1023.0F;
      codes[p] |= static_cast<std::uint32_t>(std::nearbyint(v)) << (10 * c);
    }
  }
  return codes;
}

void check_encoder(NetRig& rig, Size size, const std::vector<RifeEncoderCut>& cuts) {
  kirari::lower::Graph graph = encoder_graph(size.height, size.width);
  const net::ConvEncoder encoder = require_value(net::read_encoder(graph));
  require_ok(kirari::lower::infer_shapes(graph));
  const kirari::lower::Value image = image_of(size);
  const std::array inputs{kirari::lower::NamedValue{.name = "x", .value = image}};
  const std::vector<kirari::lower::Value> reference = run_reference(graph, inputs);
  const std::vector<double> want(reference[0].f.begin(), reference[0].f.end());
  const std::vector<std::uint32_t> codes = codes_of(image);
  const Buffer planes = upload_half(rig, std::vector<double>(image.f.begin(), image.f.end()));
  const RifeTextures textures =
      require_value(RifeTextures::create(*rig.context, *rig.memory, size.height, size.width));
  for (const RifeEncoderCut& cut : cuts) {
    INFO(size.width << "×" << size.height << ", " << (cut.rows ? "rows, " : "") << form_name(cut.strips.form)
                    << ", " << cut.strips.teams << " teams of " << cut.split << " subgroups, "
                    << cut.strips.groups << " groups, weights in "
                    << (cut.strips.weights_columns ? "columns" : "rows"));
    const TakenWeights weights = uploaded(rig, rife_encoder_weights(encoder, cut), 4);
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_encode(*rig.pipelines, r, textures, 1, planes.view(), weights, cut);
    });
    const Slot got = read_slot(rig, textures, 1);
    CHECK(got.colors == codes);
    double worst = 0.0;
    const double score = psnr_of(got.encoding, want, worst);
    INFO("PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 60.0);
  }
}

TEST_CASE("Fused RIFE: the encoder in one launch follows its four layers", "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const net::MatrixForm form = matrix_forms(rig).front();
  // Strips of 59 features, or of 58 for the kernel in float16 sums: 48 + 1 corners in one, 132 + 1 in three,
  // 176 + 1 in exactly three of 59.
  const auto size = GENERATE(Size{64, 96}, Size{48, 264}, Size{40, 352});
  check_encoder(rig, size,
                {{.strips = {.teams = 4, .groups = 1, .form = form}},
                 {.strips = {.teams = 4, .groups = 7, .weights_columns = true, .form = form}},
                 {.strips = {.teams = 4, .groups = 5, .form = form}, .split = 2},
                 {.strips = {.teams = 2, .groups = 300, .form = form}},
                 {.strips = {.teams = 4, .groups = 1, .form = form}, .rows = true},
                 {.strips = {.teams = 4, .groups = 7, .weights_columns = true, .form = form}, .rows = true},
                 {.strips = {.teams = 2, .groups = 300, .form = form}, .rows = true}});
}

TEST_CASE("Fused RIFE: the encoder's last layer by held weights follows the ConvTranspose in double",
          "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  // Strips of eight corners: 48 + 1 in seven, the last one short; 63 + 1 in exactly eight.
  const auto size = GENERATE(Size{64, 96}, Size{40, 126});
  const net::ConvTail tail = require_value(net::read_tail(encoder_graph(size.height, size.width), 4));
  const int h = size.height / 2;
  const int w = size.width / 2;
  const kirari::lower::Value left = test_values(kirari::lower::DataType::F16, {h, w, kRifeHeldFeatures}, 92);
  const std::vector<double> f(left.f.begin(), left.f.end());
  const Buffer feature = upload_half(rig, f);
  const kirari::lower::Value image = image_of(size);
  const Buffer planes = upload_half(rig, std::vector<double>(image.f.begin(), image.f.end()));
  const RifeTextures textures =
      require_value(RifeTextures::create(*rig.context, *rig.memory, size.height, size.width));
  const TakenWeights weights = uploaded(rig, rife_held_encoding_weights(tail), kRifeHeldFeatures);
  for (const std::uint32_t groups : {1U, 7U, 1000U, rife_held_encoding_groups(rig.target)}) {
    INFO(size.width << "×" << size.height << ", " << groups << " groups");
    run_recorded(rig, [&](Recorder& r) {
      return record_rife_fused_encoding_held(*rig.pipelines, r, textures, 1, planes.view(), feature.view(),
                                             weights, groups);
    });
    const Slot got = read_slot(rig, textures, 1);
    CHECK(got.colors == codes_of(image));
    double worst = 0.0;
    const double score = psnr_of(got.encoding, conv_transpose_of(tail, f, h, w), worst);
    INFO("PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 60.0);
  }
}

TEST_CASE("Fused RIFE: the encoder on the device's matrices follows its four layers",
          "[vk_backend][rife_fused]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  std::vector<RifeEncoderCut> cuts;
  for (const net::MatrixForm form : matrix_forms(rig)) {
    if (form == net::MatrixForm::Emulated) continue;
    const net::Target target = target_in(rig, form);
    cuts.push_back(rife_encoder_cut(target));
    for (const std::uint32_t split : {1U, 2U})
      for (const std::uint32_t groups : {1U, 13U, 200U})
        for (const bool columns : {false, true})
          cuts.push_back(
              {.strips = {.teams = 8 / split, .groups = groups, .weights_columns = columns, .form = form},
               .split = split});
    if (!cuts.front().rows) continue;
    for (const std::uint32_t groups : {1U, 13U, 200U})
      cuts.push_back(
          {.strips = {.groups = groups, .weights_columns = groups == 13U, .form = form}, .rows = true});
  }
  if (cuts.empty()) SKIP("no 16 × 16 × 16 cooperative matrices with subgroups of 32");
  check_encoder(rig, GENERATE(Size{64, 96}, Size{544, 960}), cuts);
}

TEST_CASE("Fused RIFE: an encoder of another structure is refused", "[vk_backend][rife_fused][no_device]") {
  const kirari::lower::Graph graph = encoder_graph(32, 32);
  net::ConvEncoder encoder = require_value(net::read_encoder(graph));
  CHECK(require_value(rife_encoder_weights(encoder, {})).weights.size() == std::size_t{24} * 256);
  CHECK(require_value(rife_encoder_weights(encoder, {.rows = true})).weights.size() == std::size_t{25} * 256);
  // The kernel has one slope for the three layers.
  const net::ConvEncoder other = require_value(net::read_encoder(encoder_graph(32, 32, 0.1F)));
  require_refusal(rife_encoder_weights(other, {}), RefusalCode::ShapeInvalid);
  encoder.tail.out_channels = 3;
  require_refusal(rife_encoder_weights(encoder, {}), RefusalCode::ShapeInvalid);
  // A graph that stops at the last Conv.
  kirari::lower::Graph cut = graph;
  require_ok(net::drop_tail(cut));
  require_refusal(net::read_encoder(cut), RefusalCode::GraphInvalid);
}

TEST_CASE("Fused RIFE: the kernels by matrices take the layers of the models",
          "[vk_backend][rife_fused][no_device]") {
  const std::filesystem::path model =
      std::filesystem::path(KIRARI_RIFE_MODEL_DIR) / GENERATE("rife_v4.22_lite.onnx", "rife_v4.25.onnx");
  if (!std::filesystem::is_regular_file(model)) SKIP("model missing: " << model.string());
  const TempDir dir("kirari-rife-layers");
  const auto derived = onnx::derive_rife_fused(model, dir.path(), 64, 128, onnx::RifeFusedOutput::Motion);
  REQUIRE(derived);
  const auto manifest = require_value(onnx::load_rife_manifest(*derived));
  const auto graph_of = [&](std::size_t piece) {
    return require_value(kirari::lower::load_onnx_file(dir.path() / manifest.pieces[piece]));
  };
  CHECK(require_value(rife_encoder_weights(require_value(net::read_encoder(graph_of(0))), {})).bias.size() ==
        65);
  for (std::size_t piece = 1; piece < manifest.pieces.size(); ++piece)
    CHECK(rife_glue_weights(require_value(net::read_head(graph_of(piece))), false));
}

}  // namespace
}  // namespace kirari::gpu::vk::test
