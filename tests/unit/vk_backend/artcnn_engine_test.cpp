// ArtCNN by its own kernel (nets/artcnn/engine.h): the two shipped models (tools/upscale/models) through each
// of its modules, against the computation in f32 on the processor (onnx::artcnn_forward), on frames of one
// pixel to several strips and pieces, which have every border.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/binary_file.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/artcnn/engine.h"
#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "kernels/ref/half.h"
#include "net_rig.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk::test {
namespace {

using artcnn::Form;
using artcnn::Frame;
using artcnn::Sums;
using artcnn::Tiles;

std::filesystem::path model_file(std::uint32_t channels) {
  return std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) /
         (channels == 32 ? "2x_ArtCNN_C4F32_rgb_fp16.onnx" : "2x_ArtCNN_C4F16_rgb_fp16.onnx");
}

onnx::ArtcnnNative read_net(std::uint32_t channels) {
  const auto bytes = core::read_binary_file(model_file(channels), std::uintmax_t{1} << 20U);
  REQUIRE(bytes);
  return require_value(onnx::artcnn_native(*bytes));
}

// What the frame holds: a noise, the hardest for the float16; a bright flat, whose borders alone move.
enum class Content : std::uint8_t { Noise, Flat };

std::vector<std::uint16_t> frame_of(const Frame& frame, Content content) {
  std::vector<std::uint16_t> out(std::size_t{3} * frame.height * frame.width);
  std::uint64_t state = 7;
  for (std::uint16_t& v : out) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    v = kernels::ref::float_to_half(
        content == Content::Flat ? 0.8F : static_cast<float>(state >> 40U) / 16777216.0F);
  }
  return out;
}

struct Off {
  double db = 0.0;
  double worst = 0.0;
};
Off off(std::span<const float> made, std::span<const float> truth) {
  REQUIRE(made.size() == truth.size());
  Off out;
  double squares = 0.0;
  for (std::size_t i = 0; i < made.size(); ++i) {
    const double d = std::abs(double{made[i]} - double{truth[i]});
    if (!std::isfinite(d)) FAIL("value " << i << " not finite");
    squares += d * d;
    out.worst = std::max(out.worst, d);
  }
  out.db = 10.0 * std::log10(static_cast<double>(made.size()) / std::max(squares, 1e-12));
  return out;
}

std::vector<float> values_of(std::span<const std::byte> bytes) {
  std::vector<std::uint16_t> halves(bytes.size() / 2);
  std::memcpy(halves.data(), bytes.data(), halves.size() * 2);
  std::vector<float> out(halves.size());
  kernels::ref::halves_to_floats(halves, out);
  return out;
}

std::vector<float> on_processor(const onnx::ArtcnnNative& net, const Frame& frame,
                                std::span<const std::uint16_t> halves) {
  std::vector<float> rgb(halves.size());
  kernels::ref::halves_to_floats(halves, rgb);
  return onnx::artcnn_forward(net, rgb, static_cast<int>(frame.height), static_cast<int>(frame.width));
}

std::vector<float> on_device(NetRig& rig, const onnx::ArtcnnNative& net, const Form& form, const Frame& frame,
                             std::uint32_t rows, std::span<const std::uint16_t> halves) {
  const auto engine =
      require_value(ArtcnnEngine::create(*rig.context, *rig.memory, *rig.pipelines, net, form, frame, rows));
  const Buffer source =
      require_value(Buffer::create(*rig.context, *rig.memory, halves.size_bytes(), MemoryUse::Upload));
  std::memcpy(source.mapped(), halves.data(), halves.size_bytes());
  const Buffer enlarged =
      require_value(Buffer::create(*rig.context, *rig.memory, halves.size_bytes() * 4, MemoryUse::Readback));
  const auto recording = require_value(engine->record(source.view(), enlarged.view()));
  require_ok(rig.context->submit(*recording));
  // A software device compiles the kernel at its first run.
  require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::minutes(2)));
  return values_of({enlarged.mapped(), halves.size_bytes() * 4});
}

struct Case {
  std::uint32_t channels;
  std::uint32_t strip;
  std::uint32_t ahead;
  std::uint32_t rows;  // of a piece
  Frame frame;
};
// Two or three strips and pieces of odd sizes; a last column in each place that the kernel tells apart: 124
// and 44 columns end with the strip's second half of sixteen; one to a few pixels, where a pixel is on
// several borders at once.
constexpr std::array kCases{
    Case{16, 128, 3, 8, {21, 131}}, Case{16, 128, 3, 60, {9, 124}}, Case{16, 128, 3, 60, {1, 1}},
    Case{16, 128, 3, 60, {2, 3}},   Case{16, 128, 3, 60, {5, 7}},   Case{16, 64, 0, 12, {24, 113}},
    Case{32, 64, 0, 8, {17, 67}},   Case{32, 64, 0, 60, {6, 44}},   Case{32, 64, 0, 60, {3, 2}},
};

// worst: the largest difference. The PSNR of a few pixels says nothing more.
struct Bound {
  double db;
  double worst;
};
struct Bounds {
  Bound noise, flat;
};
constexpr Bounds kFloatSums{.noise = {.db = 66.0, .worst = 0.004}, .flat = {.db = 78.0, .worst = 0.0015}};
// A noise is what sums in float16 lose the most on: 70 to 73 dB on frames of films.
constexpr Bounds kHalfSums{.noise = {.db = 53.0, .worst = 0.02}, .flat = {.db = 66.0, .worst = 0.005}};
// The sums of a matrix product go through the shared memory, in float16, before their bias comes.
constexpr Bounds kTileFloatSums{.noise = {.db = 66.0, .worst = 0.004}, .flat = {.db = 74.0, .worst = 0.0015}};

void check(NetRig& rig, const Form& form, const Case& c, const Bounds& bounds) {
  const onnx::ArtcnnNative net = read_net(c.channels);
  for (const Content content : {Content::Noise, Content::Flat}) {
    const Bound& bound = content == Content::Noise ? bounds.noise : bounds.flat;
    const std::vector<std::uint16_t> halves = frame_of(c.frame, content);
    const Off gap =
        off(on_device(rig, net, form, c.frame, c.rows, halves), on_processor(net, c.frame, halves));
    INFO(form.key() << ", " << c.frame.width << "×" << c.frame.height << ", "
                    << (content == Content::Noise ? "noise" : "flat") << ": " << gap.db << " dB, "
                    << gap.worst << " at worst");
    CHECK(gap.worst <= bound.worst);
    if (c.frame.height * c.frame.width >= 100) CHECK(gap.db >= bound.db);
  }
}

void check_lanes(NetRig& rig, Sums sums, const Bounds& bounds) {
  for (const Case& c : kCases)
    check(rig,
          {.sums = sums,
           .ahead = c.ahead,
           .channels = c.channels,
           .strip = c.strip,
           .subgroup = std::min(rig.target.subgroup_max, c.strip / 2)},
          c, bounds);
}

// The largest product of float16 matrices, with these sums, that a subgroup of the device makes for the
// kernel. The backend only takes 16 × 16 × 16, which a software device does not have. Skips without any.
Tiles tiles_of(const NetRig& rig, VkComponentTypeKHR sums) {
  constexpr const char* kNone = "no product of float16 matrices by subgroup with these sums";
  if (!rig.context->caps().enabled.cooperative_matrix) SKIP(kNone);
  const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      rig.context->get_instance_proc_addr()(rig.context->instance(),
                                            "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  REQUIRE(query != nullptr);
  std::uint32_t count = 0;
  REQUIRE(query(rig.context->physical_device(), &count, nullptr) == VK_SUCCESS);
  std::vector<VkCooperativeMatrixPropertiesKHR> offered(
      count, VkCooperativeMatrixPropertiesKHR{.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  REQUIRE(query(rig.context->physical_device(), &count, offered.data()) == VK_SUCCESS);
  std::optional<Tiles> best;
  for (const VkCooperativeMatrixPropertiesKHR& p : offered) {
    const Tiles tiles{.rows = p.MSize, .inner = p.KSize, .cols = p.NSize};
    const bool takes = p.scope == VK_SCOPE_SUBGROUP_KHR && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == sums && p.ResultType == sums &&
                       p.saturatingAccumulation == VK_FALSE && 16 % p.KSize == 0 && 16 % p.NSize == 0 &&
                       p.KSize >= 8 && p.NSize >= 8 && 32 % p.MSize == 0 &&
                       tiles.subgroup() >= rig.target.subgroup_min &&
                       tiles.subgroup() <= rig.target.subgroup_max;
    if (takes && (!best || tiles.subgroup() > best->subgroup())) best = tiles;
  }
  if (!best) SKIP(kNone);
  return best.value_or(Tiles{});
}

void check_tiles(NetRig& rig, Sums sums, const Bounds& bounds) {
  Tiles tiles =
      tiles_of(rig, sums == Sums::Half ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR);
  for (std::size_t i = 0; i < kCases.size(); ++i) {
    const Case& c = kCases[i];
    tiles.by_columns = i % 2 != 0;
    check(rig,
          {.sums = sums,
           .tiles = tiles,
           .ahead = c.ahead,
           .channels = c.channels,
           .strip = c.strip,
           .subgroup = tiles.subgroup()},
          c, bounds);
  }
}

// Skips where the kernel cannot run.
NetRig make_rig() {
  NetRig rig = make_net_rig();
  DeviceProfile profile;
  profile.target = rig.target;
  if (artcnn::forms(32, {64, 64}, profile, true).empty())
    SKIP("no float16 computation, no required subgroup size or too little shared memory");
  return rig;
}

}  // namespace

TEST_CASE("ArtCNN's kernel: sums in float against the processor", "[vk_backend][artcnn][parity]") {
  NetRig rig = make_rig();
  check_lanes(rig, Sums::Float, kFloatSums);
}

TEST_CASE("ArtCNN's kernel: sums in float16 against the processor", "[vk_backend][artcnn][parity]") {
  NetRig rig = make_rig();
  check_lanes(rig, Sums::Half, kHalfSums);
}

TEST_CASE("ArtCNN's kernel: paired products against the processor", "[vk_backend][artcnn][parity]") {
  NetRig rig = make_rig();
  if (!rig.context->caps().enabled.mixed_float_dot) SKIP("no VK_VALVE_shader_mixed_float_dot_product");
  check_lanes(rig, Sums::Paired, kFloatSums);
}

TEST_CASE("ArtCNN's kernel: matrix products, sums in float, against the processor",
          "[vk_backend][artcnn][parity]") {
  NetRig rig = make_rig();
  check_tiles(rig, Sums::Float, kTileFloatSums);
}

TEST_CASE("ArtCNN's kernel: matrix products, sums in float16, against the processor",
          "[vk_backend][artcnn][parity]") {
  NetRig rig = make_rig();
  check_tiles(rig, Sums::Half, kHalfSums);
}

TEST_CASE("ArtCNN's kernel: matrix products, paired products at both ends, against the processor",
          "[vk_backend][artcnn][parity]") {
  NetRig rig = make_rig();
  if (!rig.context->caps().enabled.mixed_float_dot) SKIP("no VK_VALVE_shader_mixed_float_dot_product");
  check_tiles(rig, Sums::Paired, kTileFloatSums);
}

}  // namespace kirari::gpu::vk::test
