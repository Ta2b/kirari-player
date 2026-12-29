// Times of the per-pixel stages around the networks (ingestion, copies, pair measurements, analysis, RIFE
// input), each alone on the queue at 1920 × 1080.
#include <chrono>
#include <cstdint>
#include <format>
#include <iostream>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
namespace k = kirari::kernels;

// Not a check: times to read, before and after a change to these kernels.
//   kirari_vk_backend_tests "[.stages_bench]"
TEST_CASE("KernelOps: times of the stages around the networks", "[.stages_bench]") {
  constexpr int kWide = 1920, kHigh = 1080, kPasses = 100;
  TempDir dir("stages-bench");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  const auto spent = [&](std::string_view name, auto&& pass) {
    const auto run = [&](int n) {
      for (int i = 0; i < n; ++i) pass(i);
      require_ok(backend->queue().flush());
      require_ok(backend->context().wait_on_host(backend->queue().last()));
    };
    run(10);
    const auto start = std::chrono::steady_clock::now();
    run(kPasses);
    const std::chrono::duration<double, std::milli> all = std::chrono::steady_clock::now() - start;
    std::cout << std::format("== {}: {:.3f} ms\n", name, all.count() / kPasses);
  };
  const auto a = rgb_tensor(*backend, kWide, kHigh, TensorType::F16);
  const auto b = rgb_tensor(*backend, kWide, kHigh, TensorType::F16);
  const auto small = rgb_tensor(*backend, 1280, 720, TensorType::F16);
  const auto input = rgb_tensor(*backend, kWide, 1088, TensorType::F16, 7);
  const ColorInfo color{
      .matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left};
  // A frame already uploaded: the times are those of the card.
  for (const k::Format format : {k::Format::Nv12, k::Format::P010}) {
    const DecodedFrame frame = host_frame(synthetic_yuv(format, kWide, kHigh, 1), color, 1);
    const std::string_view name = format == k::Format::Nv12 ? "NV12" : "P010";
    spent(std::format("ingestion {}", name), [&](int) { require_ok(ops.ingest(frame, {}, a->tensor())); });
    spent(std::format("ingestion {} to 720p", name),
          [&](int) { require_ok(ops.ingest(frame, {}, small->tensor())); });
  }
  spent("copy", [&](int) { require_ok(ops.resample(a->tensor(), k::Filter::Area, b->tensor())); });
  spent("pair measurements", [&](int) { REQUIRE(ops.scores_start(a->tensor(), b->tensor())); });
  spent("frame analysis", [&](int) { REQUIRE(ops.frame_stats_start(a->tensor(), k::FrameTransfer::Sdr)); });
  spent("RIFE input",
        [&](int) { require_ok(ops.rife_input(a->tensor(), b->tensor(), 0.5F, input->tensor())); });
  spent("RIFE input, instant", [&](int) { require_ok(ops.rife_time(input->tensor(), 0.5F)); });
  auto& own = dynamic_cast<vk::VulkanKernelOps&>(ops);
  const auto place = [&] { require_ok(ops.rife_frames(a->tensor(), b->tensor(), 0.5F, input->tensor())); };
  spent("RIFE input, frames in place", [&](int) { place(); });
  spent("RIFE input, frames in place, then one written", [&](int) {
    place();
    require_ok(own.write_image(input->tensor(), 1));
  });
}
