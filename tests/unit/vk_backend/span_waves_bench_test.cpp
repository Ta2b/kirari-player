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
    const std::vector<vk::net::KernelChoice> plain =
        require_value(vk::net::default_choices(graph, rig.target));
    std::vector<vk::net::WaveTrial> trials =
        require_value(vk::net::wave_trials(graph, plain, profile.target));
    REQUIRE(trials.size() > 1);
    // The kernels of the waves, layer after layer.
    vk::net::WaveTrial whole{.waves = 1, .choices = trials.back().choices, .program = {}};
    whole.program = require_value(vk::net::lower(graph, whole.choices, profile.target));
    trials.insert(trials.begin() + 1, std::move(whole));
    const vk::net::WaveChoice choice = require_value(vk::net::choose_waves(
        *rig.context, *rig.memory, *rig.pipelines, graph, profile.target, std::move(trials), false, {}));
    std::cout << std::format("{} on {}: {}\n", request.model_id, rig.context->caps().device_name,
                             vk::net::waves_line(choice));
    ++measured;
  }
  if (measured == 0) SKIP("model missing: " << performance.string());
}

// LAB
#include "lower/memory_plan.h"
#include "backend_rig.h"
#include "onnx/gmfss_fusion_pieces.h"
TEST_CASE("lab grid dump", "[.grid_dump]") {
  TempDir dir("kirari-grid-dump");
  const std::filesystem::path f = dir.path() / "fusion.onnx";
  std::filesystem::copy_file(std::filesystem::path("/root/kirari/models/rife/gmfss_fortuna_union_fusion.onnx"), f);
  const auto manifest = kirari::onnx::derive_gmfss_fusion_pieces(f, 384, 640);
  REQUIRE(manifest);
  std::filesystem::path grid;
  for (const auto& e : std::filesystem::recursive_directory_iterator(dir.path())) {
    std::cout << e.path().filename().string() << "\n";
    if (e.path().filename().string().ends_with("-grid.onnx")) grid = e.path();
  }
  vk::net::Target t{.f16_storage = true, .f16_math = true, .matrix_units = true, .matrix_first = true,
                    .matrix_f16_acc = true};
  t.matrix_wino = t.matrix_columns_held = t.matrix_window = true;
  t.subgroup_size = t.subgroup_min = t.subgroup_max = 32;
  t.max_shared_memory = 65536;
  t.max_workgroup_invocations = 1024;
  t.compute_units = 64;
  for (const bool paired : {true}) {
    vk::net::BuildRequest request{.onnx = grid, .model_id = "grid", .model_sha256 = "",
                                  .input_shape = {1, 3, 384, 640}, .fp16 = true, .nhwc_input = true};
    request.branches = paired;
    const kirari::lower::Graph graph = require_value(vk::net::prepare_graph(request, t));
    const auto choices = require_value(vk::net::default_choices(graph, t));
    const auto program = require_value(vk::net::lower(graph, choices, t));
    std::cout << "== paired " << paired << "\n";
    for (const auto& d : program.dispatches) {
      const auto& n = graph.nodes[d.node];
      std::cout << d.node << " " << choices[d.node].variant;
      for (auto v : choices[d.node].tuning) std::cout << "," << v;
      std::cout << " g" << d.groups[0] << "x" << d.groups[1];
      for (const auto& b : d.bindings)
        if (b.kind == vk::net::BindingKind::Tensor) {
          const auto& x = graph.tensors[b.index];
          std::cout << " t" << b.index << "[" << x.dims[1] << "," << x.dims[2] << "]";
        }
      if (n.op == kirari::lower::OpKind::Conv) {
        const auto& e = std::get<kirari::lower::ConvAttrs>(n.attrs).epilogue;
        std::cout << " res" << e.residual << " act" << int(e.act) << " a" << e.alpha;
      }
      for (const auto& b : d.bindings) if (b.kind == vk::net::BindingKind::Ring) std::cout << " r" << b.index;
      std::cout << " |";
      for (auto o : n.outputs) std::cout << " >t" << o;
      std::cout << "\n";
    }
    for (const auto& g : program.together) std::cout << "together " << g.first << "-" << g.last << "\n";
    const auto trials = require_value(vk::net::wave_trials(graph, choices, t));
    std::cout << "wave trials " << trials.size() << "\n";
    for (const auto& w : trials) {
      std::cout << "waves " << w.waves << " dispatches " << w.program.dispatches.size() << " rings";
      for (auto b : w.program.rings) std::cout << " " << b / 1e6;
      std::cout << " arena " << require_value(kirari::lower::plan_memory(graph, 256, w.program.aliases, w.program.together)).arena_bytes / 1e6 << "\n";
      std::vector<int> count(graph.nodes.size());
      for (const auto& d : w.program.dispatches) ++count[d.node];
      for (auto c : count) std::cout << c << " ";
      std::cout << "\n";
    }
  }
}
