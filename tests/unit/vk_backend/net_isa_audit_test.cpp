// Hidden audit of the machine code of Kirari's networks (reading_models.h: SPAN, ArtCNN, TemporalFix s2, RIFE
// 4.25 and 4.22 lite, DistilDRBA v2 lite): each pipeline that playback would create on the device, compiled
// without running anything, with its compiler's statistics (VK_KHR_pipeline_executable_properties: registers,
// spills, shared and scratch memory, waves per SIMD). Under Mesa's drm-shim, it reads what ACO makes of our
// shaders for an absent AMD card (RDNA 2, 3, 3.5 and 4); recipe and summary in tools/vk/isa_audit.py.
//
// Two settings, like the player: "Check kernels" unchecked (the artifact as the backend builds it without
// running anything) and checked (the deduced choice then the lowering trial, float16 sums allowed outside the
// strict gate; the check against the direct kernel is assumed to pass, nothing runs). One "AUDIT|" line per
// distinct pipeline. "[.isa_audit_candidates]" also compiles each candidate of the layers with at least 2^12
// output pixels (the body of DistilDRBA at 1080p, 120 × 68, included), one "CAND|" line each.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "kernels/spec/tfix_fused.h"
#include "kirari_vk_backend_spirv.h"
#include "net_rig.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
#include "onnx/tfix_split.h"
#include "reading_models.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
namespace lw = kirari::lower;

// --- Compiler statistics ---

std::string statistics(const VkContext& context, VkPipeline pipeline) {
  const auto get = context.instance_functions().vkGetDeviceProcAddr(context.device(),
                                                                    "vkGetPipelineExecutableStatisticsKHR");
  const auto fn = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(get);
  if (fn == nullptr) return {};
  const VkPipelineExecutableInfoKHR info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipeline, .executableIndex = 0};
  std::uint32_t count = 0;
  if (fn(context.device(), &info, &count, nullptr) != VK_SUCCESS) return {};
  std::vector<VkPipelineExecutableStatisticKHR> values(
      count, VkPipelineExecutableStatisticKHR{.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
  if (fn(context.device(), &info, &count, values.data()) != VK_SUCCESS) return {};
  std::string line;
  for (const VkPipelineExecutableStatisticKHR& v : values) {
    line += std::format("|{}=", v.name);
    switch (v.format) {
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
        line += v.value.b32 ? "1" : "0";
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
        line += std::to_string(v.value.i64);
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        line += std::to_string(v.value.u64);
        break;
      default:
        line += std::format("{:g}", v.value.f64);
        break;
    }
  }
  return line;
}

// --- "Verification checked" choices without running anything ---

// Like Autotuner::input_channels and pointwise_channels: a 1 × 1 only counts its channels for the tiled conv.
std::pair<std::uint32_t, std::uint32_t> input_channels(const lw::Graph& graph, std::size_t node) {
  const lw::Node& n = graph.nodes[node];
  const auto* conv = std::get_if<lw::ConvAttrs>(&n.attrs);
  const lw::Dims& in = graph.tensors[n.inputs[0]].dims;
  const lw::Dims* weights = n.inputs.size() > 1 ? &graph.tensors[n.inputs[1]].dims : nullptr;
  const bool pointwise = weights != nullptr && weights->size() == 4 && (*weights)[2] * (*weights)[3] == 1;
  const std::uint32_t channels = conv != nullptr && in.size() == 4 && conv->group > 0
                                     ? static_cast<std::uint32_t>(in[1] / conv->group)
                                     : 0;
  return pointwise ? std::pair{0U, channels} : std::pair{channels, 0U};
}

// What Autotuner::choose returns without a table or cache (AMD, Intel), verification checked and passed: the
// lowering trial, otherwise the deduced choice; under the strict gate, among the float sums and
// coopmat_acc16.
std::vector<net::KernelChoice> checked_choices(const lw::Graph& graph, const net::Target& target,
                                               bool strict) {
  const net::Target tried = net::lowering_recipe_target(target, {.strict = strict, .verify = true});
  std::vector<net::KernelChoice> out;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    std::vector<net::KernelChoice> all = require_value(net::candidates(graph, k, target));
    std::vector<net::KernelChoice> kept;
    if (strict) {
      for (const net::KernelChoice& c : all)
        if (!net::low_precision(c) || c.variant == "coopmat_acc16") kept.push_back(c);
    }
    const std::vector<net::KernelChoice>& cands = kept.empty() ? all : kept;
    if (cands.size() == 1) {
      out.push_back(cands.front());
      continue;
    }
    const lw::Dims& o = graph.tensors[graph.nodes[k].outputs[0]].dims;
    const std::uint64_t pixels =
        o.size() == 4 ? static_cast<std::uint64_t>(std::max<std::int64_t>(0, o[0] * o[2] * o[3])) : 0;
    // Like Autotuner::default_choice: the outputs of a Conv before a fused DepthToSpace.
    const lw::Node& n = graph.nodes[k];
    const lw::Dims* w =
        n.op == lw::OpKind::Conv && n.inputs.size() > 1 ? &graph.tensors[n.inputs[1]].dims : nullptr;
    const std::int64_t out_channels = w != nullptr && w->size() == 4 ? (*w)[0] : o.size() == 4 ? o[1] : 0;
    const auto outputs = static_cast<std::uint32_t>(std::max<std::int64_t>(0, out_channels));
    const auto [channels, pointwise] = input_channels(graph, k);
    const net::KernelChoice& deduced =
        net::deduced_choice(target, cands, pixels, channels, outputs, pointwise);
    out.push_back(net::recipe_choice(tried, deduced, cands, pixels));
  }
  return out;
}

}  // namespace

TEST_CASE("Machine code audit of the playback networks", "[.isa_audit]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const DeviceProfile device = profile_device(*rig.context);
  const bool matrices = GENERATE(true, false);
  // Tiles of eight rows alone (Intel's XMX): matrices too, through the coopmat_m8 variant.
  if (matrices && !device.target.matrix_units && device.matrix_m8_lanes == 0)
    SKIP("device without cooperative matrices");
  TempDir dir("kirari-isa-audit");
  const std::vector<ReadingModel> list = reading_models(dir.path() / "derived");
  if (list.empty()) SKIP("no model under " << KIRARI_RIFE_MODEL_DIR);

  // Verification unchecked: the backend builds without running anything (neither comparison nor gate).
  auto created = VulkanBackend::create(BackendInit{.cache_dir = dir.path() / "cache",
                                                   .log =
                                                       [](BackendLogLevel level, std::string_view line) {
                                                         if (level >= BackendLogLevel::Warn)
                                                           std::cout << line << '\n';
                                                       },
                                                   .trials = matrices ? 0U : kTrialVkNoMatrix,
                                                   .kernel_check = false},
                                       {.autotune = true});
  if (!created) SKIP("no backend: " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  std::map<std::string, std::pair<std::string, bool>> labels;  // piece id → network, strict gate
  for (const ReadingModel& m : list) {
    const auto sha = require_value(core::sha256_file(m.onnx));
    const ModelSpec spec{
        .id = m.onnx.stem().string(), .onnx_path = m.onnx, .sha256 = sha, .precision = TensorType::F16};
    Progress progress;
    auto artifact = backend->build(spec, {.min = m.shape, .opt = m.shape, .max = m.shape}, progress);
    if (!artifact) FAIL(m.label << ": " << artifact.error().detail);
    for (const auto& e : fs::directory_iterator(dir.path() / "cache" / "vulkan")) {
      if (e.path().extension() != ".ajpvk") continue;
      const auto data = require_value(net::deserialize(require_value(net::read_file(e.path()))));
      labels.try_emplace(data.model_id, m.label, m.strict);
    }
  }

  // Like the player (VulkanBackend::take_trials): without matrices first, then its default recipes; without
  // them, the checked choice lost cN_wino on NVIDIA and the paired float16 products under RADV.
  DeviceProfile played = device;
  if (!matrices) drop_matrices(played);
  take_lowering_recipes(played);
  (void)take_f16_dot2(played, rig.context->caps().enabled.mixed_float_dot);
  (void)take_resident(played, rig.context->caps().subgroup_shuffle);
  (void)take_lane_wino(played);
  (void)take_matrix_wino(played);
  const net::Target& target = played.target;
  for (const auto& e : fs::directory_iterator(dir.path() / "cache" / "vulkan")) {
    if (e.path().extension() != ".ajpvk") continue;
    const net::ArtifactData data = require_value(net::deserialize(require_value(net::read_file(e.path()))));
    const auto [label, strict] = labels.at(data.model_id);
    for (const bool checked : {false, true}) {
      std::vector<net::Dispatch> dispatches = data.dispatches;
      if (checked) {
        const std::vector<net::KernelChoice> choices = checked_choices(data.graph, target, strict);
        dispatches = require_value(net::lower(data.graph, choices, target)).dispatches;
      }
      // One pipeline per shader, constants and subgroup; the number of dispatches that take it.
      std::map<std::tuple<std::string, std::vector<std::uint32_t>, std::uint32_t>,
               std::pair<int, std::uint64_t>>
          seen;
      for (const net::Dispatch& d : dispatches) {
        auto& [count, groups] = seen[{d.shader, d.constants, d.subgroup}];
        ++count;
        groups += static_cast<std::uint64_t>(d.groups[0]) * d.groups[1] * d.groups[2];
      }
      for (const net::Dispatch& d : dispatches) {
        const auto key = std::make_tuple(d.shader, d.constants, d.subgroup);
        const auto found = seen.find(key);
        if (found == seen.end()) continue;
        const auto pipeline =
            require_value(rig.pipelines->get({.shader = d.shader,
                                              .constants = d.constants,
                                              .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                              .push_bytes = static_cast<std::uint32_t>(d.push.size() * 4),
                                              .spirv = net::spirv::words(d.shader),
                                              .subgroup_size = d.subgroup}));
        std::string spec;
        for (const std::uint32_t c : d.constants) spec += std::format("{},", c);
        std::cout << std::format("AUDIT|{}|{}|{}|{}|{}|{}|[{}]|sg={}|n={}|groups={}{}\n",
                                 rig.context->caps().device_name, matrices ? "matrices" : "without",
                                 checked ? "checked" : "unchecked", label, data.model_id, d.shader, spec,
                                 d.subgroup, found->second.first, found->second.second,
                                 statistics(*rig.context, pipeline->handle()))
                  << std::flush;  // after the driver's own output (tools/vk/split_msl.py)
        seen.erase(found);
      }
    }
  }
}

}  // namespace kirari::gpu::vk::test

namespace kirari::gpu::vk::test {

// For each distinct layer with at least 2^12 output pixels, each candidate compiled: what the compiler would
// make of the other choice, to tune the deduced choice of a family without measuring it. One "CAND|" line per
// candidate.
TEST_CASE("Machine code audit: all the candidates of the large layers", "[.isa_audit_candidates]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  // The player's candidates: its default recipes (twins with weights by tiles, paired float16 products), like
  // VulkanBackend::take_trials.
  DeviceProfile device = profile_device(*rig.context);
  take_lowering_recipes(device);
  (void)take_f16_dot2(device, rig.context->caps().enabled.mixed_float_dot);
  (void)take_resident(device, rig.context->caps().subgroup_shuffle);
  (void)take_lane_wino(device);
  (void)take_matrix_wino(device);
  TempDir dir("kirari-isa-audit-candidates");
  const std::vector<ReadingModel> list = reading_models(dir.path() / "derived");
  if (list.empty()) SKIP("no model under " << KIRARI_RIFE_MODEL_DIR);
  auto created = VulkanBackend::create(
      BackendInit{.cache_dir = dir.path() / "cache", .log = {}, .kernel_check = false}, {.autotune = true});
  if (!created) SKIP("no backend: " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  std::map<std::string, std::string> labels;
  for (const ReadingModel& m : list) {
    const ModelSpec spec{.id = m.onnx.stem().string(),
                         .onnx_path = m.onnx,
                         .sha256 = require_value(core::sha256_file(m.onnx)),
                         .precision = TensorType::F16};
    Progress progress;
    if (auto artifact = backend->build(spec, {.min = m.shape, .opt = m.shape, .max = m.shape}, progress);
        !artifact)
      FAIL(m.label << ": " << artifact.error().detail);
    for (const auto& e : fs::directory_iterator(dir.path() / "cache" / "vulkan")) {
      if (e.path().extension() != ".ajpvk") continue;
      labels.try_emplace(require_value(net::deserialize(require_value(net::read_file(e.path())))).model_id,
                         m.label);
    }
  }
  std::map<std::uint64_t, bool> done;  // layers already seen (net::layer_signature: shapes, kernel, stride)
  for (const auto& e : fs::directory_iterator(dir.path() / "cache" / "vulkan")) {
    if (e.path().extension() != ".ajpvk") continue;
    const net::ArtifactData data = require_value(net::deserialize(require_value(net::read_file(e.path()))));
    for (std::size_t k = 0; k < data.graph.nodes.size(); ++k) {
      const lw::Dims& o = data.graph.tensors[data.graph.nodes[k].outputs[0]].dims;
      if (o.size() != 4 || o[0] * o[2] * o[3] < (1 << 12)) continue;
      const std::vector<net::KernelChoice> cands =
          require_value(net::candidates(data.graph, k, device.target));
      if (cands.size() < 2) continue;
      const lw::Dims& in = data.graph.tensors[data.graph.nodes[k].inputs[0]].dims;
      const std::string signature =
          std::format("{}x{}x{}→{}x{}x{} {}", in.size() > 1 ? in[1] : 0, in.size() > 2 ? in[2] : 0,
                      in.size() > 3 ? in[3] : 0, o[1], o[2], o[3], data.graph.nodes[k].name);
      if (done[net::layer_signature(data.graph, k)]) continue;
      done[net::layer_signature(data.graph, k)] = true;
      for (const net::KernelChoice& c : cands) {
        std::vector<net::KernelChoice> choices = data.choices;
        choices[k] = c;
        const auto program = net::lower(data.graph, choices, device.target);
        if (!program) continue;
        std::string tuning;
        for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
        for (const net::Dispatch& d : program->dispatches) {
          if (d.node != k) continue;
          const auto pipeline =
              rig.pipelines->get({.shader = d.shader,
                                  .constants = d.constants,
                                  .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                  .push_bytes = static_cast<std::uint32_t>(d.push.size() * 4),
                                  .spirv = net::spirv::words(d.shader),
                                  .subgroup_size = d.subgroup});
          if (!pipeline) continue;
          std::cout << std::format("CAND|{}|{}|{}|{}|{}|[{}]|{}|groups={}{}\n",
                                   rig.context->caps().device_name, labels.at(data.model_id), signature,
                                   c.variant, net::low_precision(c) ? "f16" : "f32", tuning, d.shader,
                                   static_cast<std::uint64_t>(d.groups[0]) * d.groups[1] * d.groups[2],
                                   statistics(*rig.context, (*pipeline)->handle()));
        }
      }
    }
  }
}

}  // namespace kirari::gpu::vk::test
