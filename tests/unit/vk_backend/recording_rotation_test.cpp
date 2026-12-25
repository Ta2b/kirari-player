// The recordings the engines keep against the tensors that rotate in playback: the least recently served
// leaves first, so a rotation longer than the bound never finds any again and each pass is recorded anew, at
// every frame. The rotations are those of the chain (chain/run): the working frames, one motion per output of
// a pair with strong motion (upscale_early.cpp), the slots of the ring.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/cadence.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/nets/tfix/fused_engine.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/destroyed_log.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"

namespace kirari::gpu::vk::test {
namespace {

constexpr std::size_t kSources = 1200;

// The slots of the ring that follows a display at hz (chain_shape.cpp, ring_depth).
constexpr std::uint32_t ring_of(std::uint64_t hz) {
  return hz <= 240 ? 8 : hz <= 360 ? 12 : 16;
}

// The tensors of one pass, each by its number.
using Tensors = std::array<std::uint32_t, 4>;

struct Set {
  std::array<BufferView, 4> io{};
  void retire(RetiredRecordings& /*retired*/) {}
};

// The passes whose recording had been made and is gone, with this many kept.
std::size_t recorded_again(const std::vector<Tensors>& passes, std::size_t kept) {
  const DestroyedLog log;
  RetiredRecordings retired;
  RecordingSets<Set> sets(log, kept);
  std::set<Tensors> seen;
  std::size_t again = 0;
  for (const Tensors& pass : passes) {
    auto made = std::make_unique<Set>();
    std::ranges::transform(pass, made->io.begin(),
                           [](std::uint32_t tensor) { return BufferView{.offset = tensor}; });
    if (sets.find(made->io) != nullptr) continue;
    sets.keep(std::move(made), retired);
    if (!seen.insert(pass).second) ++again;
  }
  return again;
}

// The outputs that a display at hz shows between a source frame at 24000/1001 and the next one.
std::size_t outputs_of(std::size_t source, std::uint64_t hz) {
  const auto before = [hz](std::uint64_t s) { return ((s * hz * 1001) + 23999) / 24000; };
  return std::min<std::size_t>(before(source + 1) - before(source), core::kMaxInstantsPerPair);
}

// A pair with strong motion at every source frame: the ingestion, the pair's own operations, then a warp per
// output from its own motion into the next slot.
std::vector<Tensors> warps(std::uint64_t hz) {
  std::vector<Tensors> passes;
  std::uint32_t slot = 0;
  for (std::uint32_t source = 0; source < kSources; ++source) {
    const std::uint32_t frames = source % 3;  // two working frames and the one read ahead
    passes.push_back({1, source % 12, frames, 0});
    passes.push_back({2, frames, source % 2, 0});
    passes.push_back({3, frames, 0, 0});
    for (std::uint32_t k = 0; k < outputs_of(source, hz); ++k) {
      passes.push_back({4, frames, k, slot});
      slot = (slot + 1) % ring_of(hz);
    }
  }
  return passes;
}

// The passes of the interpolation network of the same pairs: its input alternates, one motion per output.
std::vector<Tensors> motions(std::uint64_t hz) {
  std::vector<Tensors> passes;
  for (std::uint32_t source = 0; source < kSources; ++source)
    for (std::uint32_t k = 0; k < outputs_of(source, hz); ++k) passes.push_back({5, source % 2, k, 0});
  return passes;
}

// The windows of TemporalFix (upscale_temporal.cpp), whose buffers and output rotate at their own pace.
std::vector<Tensors> windows(std::uint32_t buffers, std::uint32_t frames) {
  std::vector<Tensors> passes;
  for (std::uint32_t source = 0; source < kSources; ++source)
    passes.push_back({6, source % buffers, source % frames, 0});
  return passes;
}

}  // namespace

TEST_CASE("Recordings: strong pairs find theirs again at every refresh rate",
          "[vk_backend][recordings][no_device]") {
  for (const std::uint64_t hz : {120U, 144U, 165U, 180U, 200U, 240U, 360U, 540U, 720U, 1000U}) {
    INFO(hz << " Hz");
    CHECK(recorded_again(warps(hz), VulkanKernelOps::kMaxRecordings) == 0);
    CHECK(recorded_again(motions(hz), net::NetEngine::kMaxRecordings) == 0);
    CHECK(recorded_again(motions(hz), RifeFusedEngine::kMaxSets) == 0);
  }
}

TEST_CASE("Recordings: the windows of TemporalFix find theirs again", "[vk_backend][recordings][no_device]") {
  // Nine buffers: under RIFE, three working frames; under DistilDRBA, four. Thirteen when held drawings are
  // smoothed, which reads further ahead.
  for (const auto& [buffers, frames] : {std::array{9U, 3U}, std::array{9U, 4U}, std::array{13U, 3U}}) {
    INFO(buffers << " buffers, " << frames << " working frames");
    CHECK(recorded_again(windows(buffers, frames), TfixFusedEngine::kMaxSteps) == 0);
    CHECK(recorded_again(windows(buffers, frames), net::NetEngine::kMaxRecordings) == 0);
  }
}

}  // namespace kirari::gpu::vk::test
