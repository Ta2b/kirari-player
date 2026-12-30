// ArtCNN by its own kernels (nets/artcnn/engine.h): the two shipped models (tools/upscale/models) through
// each of their modules, against the computation in f32 on the processor (onnx::artcnn_forward), on frames of
// one pixel to several strips and pieces, which have every border.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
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
                             std::uint32_t cut, std::span<const std::uint16_t> halves) {
  const auto engine =
      require_value(ArtcnnEngine::create(*rig.context, *rig.memory, *rig.pipelines, net, form, frame, cut));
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
// A noise is what sums in float16 lose the most on: 70 to 73 dB on frames of films. A flat of 44 × 6 comes
// the nearest to its bound: 67.2 dB and 0.0029 at worst under lavapipe, 64.7 dB and 0.0068 on an L4.
constexpr Bounds kHalfSums{.noise = {.db = 53.0, .worst = 0.02}, .flat = {.db = 63.0, .worst = 0.008}};

void check(NetRig& rig, const Form& form, const Frame& frame, std::uint32_t cut, const Bounds& bounds) {
  const onnx::ArtcnnNative net = read_net(form.channels);
  for (const Content content : {Content::Noise, Content::Flat}) {
    const Bound& bound = content == Content::Noise ? bounds.noise : bounds.flat;
    const std::vector<std::uint16_t> halves = frame_of(frame, content);
    const Off gap = off(on_device(rig, net, form, frame, cut, halves), on_processor(net, frame, halves));
    INFO(form.key() << ", " << frame.width << "×" << frame.height << ", cut " << cut << ", "
                    << (content == Content::Noise ? "noise" : "flat") << ": " << gap.db << " dB, "
                    << gap.worst << " at worst");
    CHECK(gap.worst <= bound.worst);
    if (frame.height * frame.width >= 100) CHECK(gap.db >= bound.db);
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
          c.frame, c.rows, bounds);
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

// One group of the last kernel to several, which start in the middle of a row and of a column; frames smaller
// than a group, where a pixel is on several borders at once.
TEST_CASE("ArtCNN's kernels: held weights against the processor", "[vk_backend][artcnn][parity]") {
  NetRig rig = make_rig();
  if (!rig.context->caps().enabled.buffer_device_address) SKIP("no buffer reached by address");
  DeviceProfile profile;
  profile.target = rig.target;
  profile.target.resident = true;
  struct Cut {
    Frame frame;
    std::uint32_t columns;
  };
  for (const std::uint32_t channels : {16U, 32U}) {
    const std::vector<Form> offered = artcnn::forms(channels, {1080, 1920}, profile, false);
    const auto held = std::ranges::find_if(offered, [](const Form& form) { return form.held.has_value(); });
    if (held == offered.end()) SKIP("groups or shared memory too small");
    for (const auto& [frame, columns] :
         {Cut{{40, 70}, 28}, Cut{{57, 131}, 60}, Cut{{29, 64}, 64}, Cut{{56, 33}, 12}, Cut{{1, 1}, 4},
          Cut{{2, 3}, 4}, Cut{{5, 7}, 8}, Cut{{3, 2}, 4}})
      check(rig, *held, frame, columns, kHalfSums);
  }
}

// Pieces and strips that start within the frame, or all have a side of it; frames smaller than a group.
TEST_CASE("ArtCNN's single kernel on held weights against the processor",
          "[vk_backend][artcnn][held_whole][parity]") {
  NetRig rig = make_rig();
  if (!rig.context->caps().enabled.buffer_device_address) SKIP("no buffer reached by address");
  const Form form{.channels = 16, .whole = artcnn::Whole{}};
  if (form.shared_bytes() > rig.target.max_shared_memory ||
      form.lanes() > rig.target.max_workgroup_invocations)
    SKIP("groups or shared memory too small");
  struct Cut {
    Frame frame;
    std::uint32_t rows;
  };
  for (const auto& [frame, rows] :
       {Cut{{40, 70}, 24}, Cut{{57, 131}, 60}, Cut{{29, 64}, 12}, Cut{{56, 28}, 8}, Cut{{1, 1}, 4},
        Cut{{2, 3}, 4}, Cut{{5, 7}, 8}, Cut{{3, 2}, 4}})
    check(rig, form, frame, rows, kHalfSums);
}

// One group to several, that start at the top of a strip or within one, and more groups than there are rows
// for; strips that all have a side of the frame, or none; as few rows as the kernel takes, where a row is on
// both borders.
TEST_CASE("ArtCNN's kernels: matrix units against the processor", "[vk_backend][artcnn][parity]") {
  NetRig rig = make_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  struct Cut {
    Frame frame;
    std::uint32_t groups;
  };
  for (const std::uint32_t channels : {16U, 32U}) {
    const std::vector<Form> offered = artcnn::forms(channels, {1080, 1920}, profile, false);
    if (offered.empty() || offered.front().inputs == 0) SKIP("no matrix units that these kernels can use");
    for (const auto& [frame, groups] :
         {Cut{{24, 130}, 5}, Cut{{23, 130}, 5}, Cut{{41, 64}, 1}, Cut{{2, 66}, 3}, Cut{{7, 118}, 40},
          Cut{{100, 200}, 7}, Cut{{181, 254}, profile.target.compute_units}})
      check(rig, offered.front(), frame, groups, kHalfSums);
  }
}

// Every form that the card holds at each of its cuts, whatever its family, a frame of 1920 × 1080 at a time.
TEST_CASE("ArtCNN: time of each kernel at 1920 × 1080", "[.artcnn_forms]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile = profile_device(*rig.context);
  if (std::getenv("KIRARI_AB_M") == nullptr) {
    profile.matrix_thin = false;
    profile.target.matrix_units = false;
    std::cout << "resident " << vk::take_resident(profile, true, true) << "\n";
  }
  constexpr Frame kFrame{1080, 1920};
  for (const std::uint32_t channels : {16U, 32U}) {
    const onnx::ArtcnnNative net = read_net(channels);
    const VkDeviceSize bytes = VkDeviceSize{3} * kFrame.height * kFrame.width * 2;
    const std::vector<std::uint16_t> halves = frame_of(kFrame, Content::Noise);
    const Buffer source = require_value(Buffer::create(*rig.context, *rig.memory, bytes, MemoryUse::Device));
    require_ok(upload(*rig.context, *rig.memory, source, 0, std::as_bytes(std::span(halves))));
    const Buffer enlarged =
        require_value(Buffer::create(*rig.context, *rig.memory, bytes * 4, MemoryUse::Device));
    for (const Form& form : artcnn::forms(channels, kFrame, profile, false)) {
      const auto check = check_artcnn(*rig.context, *rig.memory, *rig.pipelines, net, form, kFrame);
      std::cout << std::format(
          "== {}: {}\n", form.key(),
          check ? std::format("{:.1f} dB, {:.4f} at worst", check->db, check->worst) : check.error().detail);
      if (!check) continue;
      for (const std::uint32_t cut : artcnn::cuts(form, kFrame, profile.target.compute_units)) {
        const auto engine = require_value(
            ArtcnnEngine::create(*rig.context, *rig.memory, *rig.pipelines, net, form, kFrame, cut));
        std::vector<std::unique_ptr<Recording>> runs;
        for (int k = 0; k < 8; ++k)
          runs.push_back(require_value(engine->record(source.view(), enlarged.view())));
        double best = 1e9;
        for (int round = 0; round < 6; ++round) {
          const auto start = std::chrono::steady_clock::now();
          for (const auto& run : runs) require_ok(rig.context->submit(*run));
          require_ok(rig.context->wait_on_host(runs.back()->last_run(), std::chrono::minutes(1)));
          best = std::min(
              best,
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
                  8);
        }
        std::cout << std::format("   cut {:>5}: {:7.3f} ms\n", cut, best) << std::flush;
      }
    }
  }
}

}  // namespace kirari::gpu::vk::test
