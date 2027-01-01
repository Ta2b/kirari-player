// GMFlow's transformer on the card (nets/gmflow/net.h), without a model: its six blocks at random weights,
// against the same ones in double (gmflow_reference.h), token by token. The launches are also cut for other
// cards than the one that runs the test: fewer SMs, and an L2 so small that the regions go by waves.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gmflow_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

using gmflow::Grid;
using gmflow::kModel;
using gmflow::Network;
using gmflow::Tokens;
using gpu::cuda::DeviceBuffer;
using gpu::cuda::GmflowTransformerNet;

std::vector<double> run(const GmflowTransformerNet& net, const Tokens& x) {
  std::vector<std::uint16_t> halves(x.v.size());
  std::ranges::transform(x.v, halves.begin(),
                         [](double v) { return kernels::ref::float_to_half(static_cast<float>(v)); });
  const std::size_t bytes = halves.size() * sizeof(std::uint16_t);
  DeviceBuffer in, out, scratch;
  REQUIRE(in.upload(halves.data(), bytes) == cudaSuccess);
  REQUIRE(out.allocate(bytes) == cudaSuccess);
  REQUIRE(scratch.allocate(net.scratch_bytes()) == cudaSuccess);
  // Twice: what an SM leaves to another must be cleared for the next launch.
  for (int i = 0; i < 2; ++i)
    REQUIRE(net.run(nullptr, in.as<void>(), out.as<void>(), scratch.as<void>()) == cudaSuccess);
  REQUIRE(cudaMemcpy(halves.data(), out.as<void>(), bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  std::vector<double> values(halves.size());
  std::ranges::transform(halves, values.begin(),
                         [](std::uint16_t h) { return static_cast<double>(kernels::ref::half_to_float(h)); });
  return values;
}

}  // namespace

TEST_CASE("Native GMFlow: six blocks at random weights against the same ones in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  // Queries, keys, cross-query projection and MLP weights use 8-bit Tensor Cores on sm_80+.
  constexpr double kNmse = 6e-4;
  Network network = gmflow::random_network({1, 4});
  // At the eighth, the whole image, or its quarters once shifted; at the quarter, windows of twelve tokens;
  // then windows of an odd height, those of 1080p at the quarter.
  for (const Grid& g : {Grid{2, 16, 24, 1}, Grid{4, 12, 16, 4}, Grid{2, 18, 20, 2}}) {
    const int scale = g.images == 2 ? 0 : 1;
    const std::string name = "gmflow." + std::to_string(g.height) + "x" + std::to_string(g.width);
    network.attention.splits[static_cast<std::size_t>(scale)] = g.splits;
    Tokens x(static_cast<std::size_t>(g.images * g.height * g.width), kModel);
    x.v = Draw(32).values(1, 1, static_cast<int>(x.v.size()), 1.5F).v;
    const Tokens want = gmflow::replay(network, g, x);

    std::string error;
    const auto net =
        GmflowTransformerNet::create(network.attention, network.mlp, scale, g.height, g.width, error);
    INFO(error);
    REQUIRE(net != nullptr);
    check_node(name, run(*net, x), want.v, kNmse);
    gpu::cuda::bands::Card card;
    REQUIRE(gpu::cuda::resident::read_card(card, error));
    card.sms = std::min(card.sms, 5);
    const auto fewer = gpu::cuda::make_resident_transformer(network.attention, network.mlp, scale, g.height,
                                                            g.width, card, error);
    REQUIRE(fewer != nullptr);
    check_node(name + ".fewer", run(*fewer, x), want.v, kNmse);
    card.cache = 2 << 20;
    const auto waves = gpu::cuda::make_resident_transformer(network.attention, network.mlp, scale, g.height,
                                                            g.width, card, error);
    REQUIRE(waves != nullptr);
    check_node(name + ".waves", run(*waves, x), want.v, kNmse);
  }
}

TEST_CASE("Native GMFlow: six blocks give the same bits twice when every SM has work",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  // The memory of the card then holds the warps up unevenly: a synchronization that lets one read too early
  // shows here, and not on the few tokens above.
  Network network = gmflow::random_network({1, 4});
  const Grid g{4, 48, 80, 8};
  network.attention.splits[1] = g.splits;
  Tokens x(static_cast<std::size_t>(g.images * g.height * g.width), kModel);
  x.v = Draw(33).values(1, 1, static_cast<int>(x.v.size()), 1.5F).v;
  std::string error;
  const auto net = GmflowTransformerNet::create(network.attention, network.mlp, 1, g.height, g.width, error);
  INFO(error);
  REQUIRE(net != nullptr);
  const std::vector<double> once = run(*net, x);
  for (int i = 0; i < 3; ++i) CHECK(run(*net, x) == once);
}

}  // namespace kirari::test
