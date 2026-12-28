// On-demand measurement: SPAN at 1080p on a card with matrices, by its plain matrix kernels, then with
// Winograd on matrices for the 3 × 3 (net/conv_matrix_wino.h), layer after layer and in waves
// (tune/wave_choice.h).
//   kirari_vk_backend_tests "[.span_waves_bench]"
#include <algorithm>
#include <filesystem>
#include <format>
#include <iostream>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/wave_choice.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

TEST_CASE("SPAN: time of an image at 1080p by its kernels and in waves", "[.span_waves_bench]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.matrix_units) SKIP("no cooperative matrices");
  vk::DeviceProfile profile = vk::profile_device(*rig.context);
  // As the backend: the kernels of NVIDIA's matrices, or those of the others.
  if (!vk::take_relay(profile)) (void)vk::take_matrix_wino(profile, true);
  const std::filesystem::path performance(KIRARI_SPAN_MODEL);
  const std::filesystem::path balanced =
      performance.parent_path() / "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx";
  std::size_t measured = 0;
  for (const std::filesystem::path& onnx : {performance, balanced}) {
    if (!std::filesystem::exists(onnx)) continue;
    const vk::net::BuildRequest request{.onnx = onnx,
                                        .model_id = onnx.stem().string(),
                                        .model_sha256 = "",
                                        .input_shape = {1, 3, 1080, 1920},
                                        .fp16 = true};
    const kirari::lower::Graph graph = require_value(vk::net::prepare_graph(request, profile.target));
    for (const bool teams : {false, true}) {
      vk::net::Target target = profile.target;
      target.matrix_teams = teams;
      std::cout << (teams ? "teams: " : "alone: ");
      const std::vector<vk::net::KernelChoice> plain =
          require_value(vk::net::default_choices(graph, rig.target));
      std::vector<vk::net::WaveTrial> trials = require_value(vk::net::wave_trials(graph, plain, target));
      REQUIRE(trials.size() > 1);
      std::erase_if(trials, [](const auto& t) { return t.waves == 4 || t.waves == 6 || t.waves > 9; });
      // The kernels of the waves, layer after layer.
      vk::net::WaveTrial whole{.waves = 1, .choices = trials.back().choices, .program = {}};
      whole.program = require_value(vk::net::lower(graph, whole.choices, target));
      trials.insert(trials.begin() + 1, std::move(whole));
      const vk::net::WaveChoice choice = require_value(vk::net::choose_waves(
          *rig.context, *rig.memory, *rig.pipelines, graph, target, std::move(trials), false, {}));
      std::cout << std::format("{} on {}: {}\n", request.model_id, rig.context->caps().device_name,
                               vk::net::waves_line(choice));
    }
    ++measured;
  }
  if (measured == 0) SKIP("model missing: " << performance.string());
}
