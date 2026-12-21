// On-demand measurement: what the reduced precision variants cost on the real networks, in PSNR against the
// float computation, on the drawing of the end-to-end gate (tune/gate.h).
//   kirari_vk_backend_tests "[.sums]"
// On lavapipe: direct_f16p and winograd_f16p. On an RTX: coopmat_acc16 and c64_wino too, whose internal
// Tensor Core rounding can only be measured there.
#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "lower/graph.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

constexpr std::array<std::string_view, 4> kLow{"coopmat_acc16", "direct_f16p", "winograd_f16p", "c64_wino"};

// False when the model is missing: nothing measured.
bool measure(NetRig& rig, const std::string& name, const std::filesystem::path& onnx,
             const kirari::lower::Dims& shape) {
  if (!std::filesystem::exists(onnx)) return false;
  const vk::net::BuildRequest request{
      .onnx = onnx, .model_id = onnx.stem().string(), .model_sha256 = "", .input_shape = shape, .fp16 = true};
  const kirari::lower::Graph graph = require_value(vk::net::prepare_graph(request, rig.target));
  const auto reference = require_value(vk::net::reference_choices(graph, rig.target));
  std::vector<std::vector<vk::net::KernelChoice>> sets{reference};
  std::vector<std::string> labels{"reference kernels"};
  for (const std::string_view variant : kLow) {
    std::vector<vk::net::KernelChoice> low = reference;
    std::size_t layers = 0;
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      const auto options = require_value(vk::net::candidates(graph, k, rig.target));
      const auto found = std::ranges::find(options, variant, &vk::net::KernelChoice::variant);
      if (found == options.end()) continue;
      low[k] = *found;
      ++layers;
    }
    if (layers == 0) continue;
    sets.push_back(std::move(low));
    labels.push_back(std::format("{} out of {} layers", variant, layers));
  }
  const auto fidelity = require_value(
      vk::net::network_fidelity(*rig.context, *rig.memory, *rig.pipelines, graph, sets, rig.target));
  for (std::size_t k = 0; k < labels.size(); ++k) {
    std::cout << std::format("{} {}: {}: {:.2f} dB ({:+.2f})\n", name, kirari::lower::format_dims(shape),
                             labels[k], fidelity.db[k], fidelity.db[k] - fidelity.db[0]);
  }
  CHECK(fidelity.db[0] > 55.0);
  return true;
}

}  // namespace

TEST_CASE("Measurement: reduced precision against the float computation on the real networks", "[.sums]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const std::filesystem::path rife(KIRARI_RIFE_MODEL_DIR);
  // The models present are measured first; a missing one then skips the case instead of passing it empty.
  std::string missing;
  const auto run = [&](const std::string& name, const std::filesystem::path& onnx,
                       kirari::lower::Dims shape) {
    if (!measure(rig, name, onnx, shape))
      missing += std::format("{}{} ({})", missing.empty() ? "" : ", ", name, onnx.string());
  };
  run("SPAN b5f48", KIRARI_SPAN_MODEL, {1, 3, 360, 640});
  run("RIFE 4.25", rife / "rife_v4.25.onnx", {1, 11, 384, 640});
  run("RIFE 4.22 lite", rife / "rife_v4.22_lite.onnx", {1, 11, 384, 640});
  if (!missing.empty()) SKIP("model missing: " << missing);
}
