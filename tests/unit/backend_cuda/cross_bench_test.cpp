// Cross bench: RIFE 4.25, RIFE 4.22 lite, DistilDRBA (fused, motion variant) and normal TemporalFix (window,
// at half size and whole) at 1080p, in the Vulkan backend as the player opens it and in the CUDA backend, one
// after the other in the same process and under the same continuous load. Two profiled playbacks do not
// compare: the card sets its clock by the load there (DistilDRBA, RTX 4070 Ti, nsys: 2.3 GHz in Vulkan
// against 1.3 GHz in CUDA). Strict gate on both sides, like the player's default setting. Times to read,
// without a threshold: kirari_backend_cuda_tests "[.cross_bench]".
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "cross_parity.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/tfix_fused.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
#include "onnx/tfix_split.h"

namespace kirari::test::cross {
namespace {

namespace fs = std::filesystem;

constexpr int kBenchWidth = 1920;
constexpr int kBenchHeight = 1080;
constexpr int kWarmup = 12;
constexpr int kPasses = 120;
constexpr auto kFrames = static_cast<std::size_t>(kernels::kTfixFrames);

// A network's times, in ms per pass: on a new pair, and on an instant alone (the same pair at another
// instant, Engine::next_times_only) for interpolation.
struct Times {
  double full = 0.0;
  double times_only = 0.0;
};

const char* side_name(Side side) {
  return side == Side::Cuda ? "CUDA" : "Vulkan";
}

// Waits for all the work in flight on the current lane: Backend::drain only does it under CUDA; reading back
// a small tensor (KernelOps::read_tensor) also waits under Vulkan.
void settle(gpu::Backend& backend) {
  backend.drain();
  const auto probe = alloc(backend, 1, 8, 8);
  std::vector<std::byte> bytes(8 * 8 * 2);
  const auto read = backend.kernels()->read_tensor(probe->tensor(), bytes);
  INFO((read ? "" : read.error().detail));
  REQUIRE(read);
}

// The mean time of kPasses passes queued in a row, after kWarmup passes, the queues drained before and after.
double timed(gpu::Backend& backend, gpu::Engine& engine, std::span<const gpu::Tensor> inputs,
             std::span<gpu::Tensor> outputs, bool times_only) {
  const auto pass = [&] {
    if (times_only) engine.next_times_only();
    const auto ran = backend.enqueue(engine, inputs, outputs);
    INFO((ran ? "" : ran.error().detail));
    REQUIRE(ran);
  };
  for (int i = 0; i < kWarmup; ++i) pass();
  settle(backend);
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < kPasses; ++i) pass();
  settle(backend);
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
         kPasses;
}

std::unique_ptr<gpu::TensorBuffer> frame(gpu::Backend& backend, int index) {
  auto image = alloc(backend, kernels::kTfixImage, kBenchWidth, kBenchHeight);
  put(backend, image->tensor(), scene_frame(index, kBenchWidth, kBenchHeight));
  return image;
}

// --- Interpolation ---

// Fused RIFE, motion variant: one input (the two images and the time), the flow and the mask. The engine
// loads on the interpolation lane (like prepare_engine); lane: the lane of the passes, the interpolation one,
// or the main one as in the player, which keeps only one (chain_setup.cpp, one_lane).
Times rife_times(Side side, const fs::path& onnx, gpu::Lane lane) {
  const auto loaded = open_side(side, gpu::kStrictPrecision);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().rife_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(kBenchWidth, kBenchHeight);
  const auto manifest = onnx::derive_rife_fused(onnx, derived_dir(), g.padded_height, g.padded_width,
                                                onnx::RifeFusedOutput::Motion);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const auto engine =
      build_engine(backend, *manifest,
                   gpu::Shape{.dims = {1, kernels::kRifeInputChannels, g.padded_height, g.padded_width}},
                   gpu::Lane::Interpolate);
  const auto a = frame(backend, 0);
  const auto b = frame(backend, 1);
  const auto input = alloc(backend, kernels::kRifeInputChannels, g.padded_width, g.padded_height);
  const auto flow = alloc(backend, 4, g.padded_width, g.padded_height);
  const auto mask = alloc(backend, 1, g.padded_width, g.padded_height);
  backend.use_lane(lane);
  REQUIRE(backend.kernels()->rife_input(a->tensor(), b->tensor(), 0.5F, input->tensor()));
  const std::array inputs{input->tensor()};
  std::array outputs{flow->tensor(), mask->tensor()};
  const Times times{.full = timed(backend, *engine, inputs, outputs, false),
                    .times_only = timed(backend, *engine, inputs, outputs, true)};
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return times;
}

// Fused DistilDRBA, motion variant: the pairs (0, 1) and (1, 2) at t = 0.25.
Times drba_times(Side side, const fs::path& onnx, gpu::Lane lane) {
  const auto loaded = open_side(side, gpu::kStrictPrecision);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().drba_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(kBenchWidth, kBenchHeight);
  const auto manifest = onnx::derive_drba_fused(onnx, derived_dir(), g.padded_height, g.padded_width);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  const auto engine = build_engine(backend, *manifest, shape, gpu::Lane::Interpolate);
  std::vector<std::unique_ptr<gpu::TensorBuffer>> frames;
  for (int i = 0; i < 3; ++i) frames.push_back(frame(backend, i));
  const auto pair01 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const auto pair12 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const auto flow = alloc(backend, 4, g.padded_width, g.padded_height);
  const auto mask = alloc(backend, 1, g.padded_width, g.padded_height);
  backend.use_lane(lane);
  const kernels::DrbaCall call = kernels::drba_call(0.25F);
  gpu::KernelOps& ops = *backend.kernels();
  REQUIRE(ops.rife_input(frames[0]->tensor(), frames[1]->tensor(), call.u, pair01->tensor()));
  REQUIRE(ops.rife_input(frames[1]->tensor(), frames[2]->tensor(), call.u, pair12->tensor()));
  const std::array inputs{pair01->tensor(), pair12->tensor()};
  std::array outputs{flow->tensor(), mask->tensor()};
  const Times times{.full = timed(backend, *engine, inputs, outputs, false),
                    .times_only = timed(backend, *engine, inputs, outputs, true)};
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return times;
}

// --- TemporalFix ---

// The fused TemporalFix window over seven images encoded once, as the chain runs it
// (chain/run/upscale_temporal.cpp); full: the window, times_only: the encoder of one image.
Times tfix_times(Side side, const fs::path& onnx, bool half) {
  const auto loaded = open_side(side, gpu::kStrictPrecision);
  gpu::Backend& backend = *loaded->backend;
  backend.use_lane(gpu::Lane::Upscale);
  const int net_height = half ? kBenchHeight / 2 : kBenchHeight;
  const int net_width = half ? kBenchWidth / 2 : kBenchWidth;
  const auto derive = [&](onnx::TfixRole role) {
    auto manifest = onnx::derive_tfix_fused(onnx, derived_dir(), role, net_height, net_width, half);
    INFO((manifest ? "" : manifest.error().detail));
    REQUIRE(manifest);
    return *manifest;
  };
  const gpu::Shape image{.dims = {1, kernels::kTfixImage, kBenchHeight, kBenchWidth}};
  const auto encoder = build_engine(backend, derive(onnx::TfixRole::Encoder), image, gpu::Lane::Upscale);
  const auto window = build_engine(backend, derive(onnx::TfixRole::Window), image, gpu::Lane::Upscale);
  const int packed_planes = kernels::tfix_packed_planes(net_height, net_width, half);
  std::vector<std::unique_ptr<gpu::TensorBuffer>> frames;
  std::vector<std::unique_ptr<gpu::TensorBuffer>> packed;
  std::array<gpu::Tensor, 2 * kFrames> inputs;
  for (std::size_t k = 0; k < kFrames; ++k) {
    frames.push_back(frame(backend, static_cast<int>(k)));
    packed.push_back(alloc(backend, packed_planes, kBenchWidth, kBenchHeight));
    inputs[k] = frames[k]->tensor();
    inputs[kFrames + k] = packed[k]->tensor();
  }
  Times times;
  {
    const std::array encode_in{frames[0]->tensor()};
    std::array encode_out{packed[0]->tensor()};
    times.times_only = timed(backend, *encoder, encode_in, encode_out, false);
  }
  for (std::size_t k = 1; k < kFrames; ++k) {
    const std::array encode_in{frames[k]->tensor()};
    std::array encode_out{packed[k]->tensor()};
    REQUIRE(backend.enqueue(*encoder, encode_in, encode_out));
  }
  const auto out = alloc(backend, kernels::kTfixImage, kBenchWidth, kBenchHeight);
  std::array outputs{out->tensor()};
  times.full = timed(backend, *window, inputs, outputs, false);
  backend.drain();
  return times;
}

void print(const std::string& network, Side side, const Times& t, const char* second) {
  std::cout << std::format("== {} {}: {:.3f} ms per pass, {:.3f} ms {} ==\n", network, side_name(side),
                           t.full, t.times_only, second);
}

}  // namespace

TEST_CASE("Cross bench: RIFE, DistilDRBA and TemporalFix, Vulkan against CUDA at the same load",
          "[.cross_bench][backend_cuda][cuda]") {
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const fs::path models(KIRARI_RIFE_MODEL_DIR);
  for (const Side side : {Side::Vulkan, Side::Cuda}) {
    for (const auto& [lane, where] : {std::pair{gpu::Lane::Upscale, "main lane"},
                                      std::pair{gpu::Lane::Interpolate, "interpolation lane"}}) {
      for (const auto& [file, name] :
           {std::pair{"rife_v4.25.onnx", "RIFE 4.25"}, std::pair{"rife_v4.22_lite.onnx", "RIFE 4.22 lite"}}) {
        if (fs::is_regular_file(models / file))
          print(std::format("{}, {}", name, where), side, rife_times(side, models / file, lane),
                "at a single instant");
      }
      if (const fs::path drba = models / "distil_drba_v2_lite.onnx"; fs::is_regular_file(drba))
        print(std::format("DistilDRBA v2 lite, {}", where), side, drba_times(side, drba, lane),
              "at a single instant");
    }
    if (const fs::path tfix = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s2_v1_op18_fp16.onnx";
        fs::is_regular_file(tfix)) {
      print("TemporalFix normal, half size, window", side, tfix_times(side, tfix, true), "for the encoder");
      print("TemporalFix normal, full size, window", side, tfix_times(side, tfix, false), "for the encoder");
    }
  }
}

}  // namespace kirari::test::cross
