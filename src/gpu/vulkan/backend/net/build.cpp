// Build and reload of the Vulkan engine's networks; the contract is in build.h.
#include "gpu/vulkan/backend/net/build.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <format>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/file_sync.h"
#include "core/fnv1a.h"
#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/conv_separable.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/hoist.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/two_nodes.h"
#include "kernels/spec/rife.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/ops.h"
#include "lower/passes.h"
#include "lower/shape.h"

namespace kirari::gpu::vk::net {
namespace {

// Without matrices, the phases of a ConvTranspose on an input of at least 128 × 128 pixels: 4 direct 2 × 2
// Convs do 2.25 times fewer products than the single 3 × 3 Conv, which Winograd takes. On a small input,
// their dispatches and the copy of the phases cost more (RIFE 4.25 at 1080p, --vk-no-matrix, RTX 4070 Ti:
// block 4, 272 × 480, 2.16 ms as one Conv against 1.42 in phases; block 0, 34 × 60, 0.40 against 0.71).
constexpr std::int64_t kPhasesMinPixelsWithoutMatrices = std::int64_t{128} * 128;
constexpr std::int64_t kInputNhwcMinChannelsWithoutMatrices = 64;  // Nhwc16 copy of an input, without
                                                                   // matrices

// --- Passes specific to RIFE ---

// The whole of RIFE in FP16 is not faithful enough on difficult shots. The outputs of the RIFE form (image or
// motion) keep the player's FP16 contract, but the computation is promoted before any pass: no weight × beta
// must be rounded again to half precision before the float computation.
bool rife_full_precision(const lower::Graph& graph, const std::string& model_id, bool fp16) {
  if (!fp16 || !model_id.starts_with("rife_") || graph.inputs.size() != 1 || graph.outputs.empty())
    return false;
  const lower::Tensor& input = graph.tensors[graph.inputs.front()];
  return input.type == lower::DataType::F16 && input.dims.size() == 4 &&
         kernels::is_rife_input_planes(input.dims[1]) &&
         std::ranges::all_of(graph.outputs, [&](lower::TensorId id) {
           return graph.tensors[id].type == lower::DataType::F16;
         });
}

void promote_rife(lower::Graph& graph) {
  for (lower::Tensor& t : graph.tensors) {
    if (t.type == lower::DataType::F16) t.type = lower::DataType::F32;
    if (t.value.type == lower::DataType::F16) t.value.type = lower::DataType::F32;
  }
  for (lower::Node& node : graph.nodes) {
    if (auto* cast = std::get_if<lower::CastAttrs>(&node.attrs); cast && cast->to == lower::DataType::F16)
      cast->to = lower::DataType::F32;
  }
}

// Only after the float passes: convert at the engine's boundaries, never between two layers. The name and
// type of the interfaces stay those of the ONNX that the player received.
void restore_rife_interface(lower::Graph& graph) {
  for (const lower::TensorId id : graph.inputs) {
    const lower::Tensor original = graph.tensors[id];
    const std::string name = original.name + "/rife32";
    const lower::TensorId inner =
        lower::add_tensor(graph, lower::Tensor{.name = name,
                                               .kind = lower::TensorKind::Activation,
                                               .type = lower::DataType::F32,
                                               .dims = original.dims,
                                               .known = original.known,
                                               .layout = original.layout});
    graph.tensors[id].type = lower::DataType::F16;
    lower::replace_uses(graph, id, inner);
    graph.nodes.insert(graph.nodes.begin(), lower::Node{.name = name,
                                                        .op = lower::OpKind::Cast,
                                                        .attrs = lower::CastAttrs{.to = lower::DataType::F32},
                                                        .inputs = {id},
                                                        .outputs = {inner}});
  }
  for (const lower::TensorId id : graph.outputs) {
    const lower::Tensor original = graph.tensors[id];
    const std::string name = original.name + "/rife32";
    const lower::TensorId inner =
        lower::add_tensor(graph, lower::Tensor{.name = name,
                                               .kind = lower::TensorKind::Activation,
                                               .type = lower::DataType::F32,
                                               .dims = original.dims,
                                               .known = original.known,
                                               .layout = original.layout});
    graph.tensors[id].type = lower::DataType::F16;
    lower::replace_uses(graph, id, inner);
    for (lower::Node& node : graph.nodes) std::ranges::replace(node.outputs, id, inner);
    graph.nodes.push_back(lower::Node{.name = name,
                                      .op = lower::OpKind::Cast,
                                      .attrs = lower::CastAttrs{.to = lower::DataType::F16},
                                      .inputs = {inner},
                                      .outputs = {id}});
  }
}

// ArtCNN (tools/upscale/wrap_luma_rgb.py): FP16 interfaces, FP32 computation in the file (the ArtCNN network
// is FP32). The engine computes it in FP16: in FP32, neither float16 nor cooperative matrices, 18.8 ms per 3
// × 3 at 1080p on an RTX 4070 Ti. A precision loss for speed, neither measured against FP32 nor with its
// gain: announced (ArtifactData::half_storage, PrecisionNotice::half_storage).
bool artcnn_half(const lower::Graph& graph, const std::string& model_id, bool fp16) {
  const auto half = [&](lower::TensorId id) { return graph.tensors[id].type == lower::DataType::F16; };
  return fp16 && model_id.contains("ArtCNN") && !graph.inputs.empty() &&
         std::ranges::all_of(graph.inputs, half) && std::ranges::all_of(graph.outputs, half);
}

// The activations and the weights of the Convs in float16, the Casts to float turned back to float16 (they
// become identity Casts, which fold_float_casts removes); the other constants (Resize scales, Clip bounds,
// luma weights) keep their type, which the kernels read as is.
void demote_to_half(lower::Graph& graph) {
  std::vector<bool> weight(graph.tensors.size(), false);
  for (const lower::Node& node : graph.nodes) {
    if (node.op != lower::OpKind::Conv) continue;
    for (const lower::TensorId id : node.inputs)
      if (id != lower::kNoTensor && graph.tensors[id].kind == lower::TensorKind::Constant) weight[id] = true;
  }
  for (lower::TensorId id = 0; id < graph.tensors.size(); ++id) {
    lower::Tensor& t = graph.tensors[id];
    if (t.type != lower::DataType::F32 || (t.kind != lower::TensorKind::Activation && !weight[id])) continue;
    t.type = lower::DataType::F16;
    if (weight[id]) t.value.type = lower::DataType::F16;
  }
  for (lower::Node& node : graph.nodes) {
    if (auto* cast = std::get_if<lower::CastAttrs>(&node.attrs); cast && cast->to == lower::DataType::F32)
      cast->to = lower::DataType::F16;
  }
}

// Each output of the graph comes from a node: an input or a constant returned as is has no kernel.
std::expected<void, Refusal> check_interface(const lower::Graph& graph) {
  const std::vector<std::size_t> producer = lower::producers(graph);
  for (const lower::TensorId id : graph.outputs) {
    if (producer[id] == lower::kNoNode) {
      return refuse(RefusalCode::GraphInvalid,
                    std::format("output {}: no node computes it", graph.tensors[id].name));
    }
  }
  if (graph.nodes.empty()) return refuse(RefusalCode::GraphInvalid, "graph without a node");
  return {};
}

// An input takes the requested shape; several (DistilDRBA) keep the model's, which the player freezes
// before the build (derived_model.h), except a free height and width, taken from the requested shape: the
// seven images of TemporalFix and their features (temporal_fix_model.h) follow the work size, with their
// own channels.
std::expected<std::vector<lower::InputShape>, Refusal> input_shapes(const lower::Graph& graph,
                                                                    const BuildRequest& request) {
  std::vector<lower::InputShape> shapes;
  for (const lower::TensorId id : graph.inputs) {
    const lower::Tensor& input = graph.tensors[id];
    if (graph.inputs.size() == 1) {
      shapes.push_back({.name = input.name, .dims = request.input_shape});
      break;
    }
    lower::Dims dims = input.dims;
    if (dims.size() == 4 && request.input_shape.size() == 4) {
      for (const std::size_t k : {std::size_t{2}, std::size_t{3}})
        if (dims[k] < 0) dims[k] = request.input_shape[k];
    }
    if (std::ranges::any_of(dims, [](std::int64_t d) { return d < 0; })) {
      return refuse(RefusalCode::InputMismatch,
                    std::format("{}: input {} with free dimensions ({}), a network with several inputs "
                                "must be frozen",
                                request.model_id, input.name, lower::format_dims(input.dims)));
    }
    shapes.push_back({.name = input.name, .dims = std::move(dims)});
  }
  return shapes;
}

}  // namespace

// --- Graph preparation ---

std::expected<void, Refusal> engine_passes(lower::Graph& graph, const std::string& model_id, bool fp16,
                                           const Target& target, bool fold_casts, bool nhwc_input,
                                           bool nhwc_any_width, bool nhwc_output) {
  const bool guarded_rife = rife_full_precision(graph, model_id, fp16);
  if (guarded_rife) {
    if (!target.f16_storage)
      return refuse(RefusalCode::FeatureUnavailable, "RIFE: 16-bit storage at the interfaces unavailable");
    promote_rife(graph);
  } else if (artcnn_half(graph, model_id, fp16)) {
    demote_to_half(graph);
  }
  // The grid of the GridSamples in float (DistilDRBA of the first exports), before constant folding rounds
  // its base through its Cast, and GMFlow's sums of positions. The types they changed are checked again here,
  // before the Convs are lowered.
  if (lower::promote_grid_chains(graph) + lower::promote_position_sums(graph) > 0) {
    if (auto ok = lower::infer_shapes(graph); !ok) return std::unexpected(ok.error());
  }
  // The ConvTransposes become Convs (at most 16 tiles of 16 channels, net/lower_conv.cpp): one per phase when
  // it pays off, without matrices only on a large input (kPhasesMinPixelsWithoutMatrices); otherwise a single
  // 3 × 3, which Winograd takes, or the kernel of net/conv_window.h (Target::matrix_window). An input that
  // only Convs read is copied into Nhwc16, the layout they require (the first Conv of a DistilDRBA block).
  const lower::OptimizeOptions options{
      .transpose_conv_channels = 256,
      .transpose_phases = true,
      .transpose_phases_min_pixels = target.matrix_units ? 0 : kPhasesMinPixelsWithoutMatrices,
      .transpose_whole = target.matrix_window,
      // Without matrices, the copy only for 64 channels or more, where the Conv by tiles pays for it
      // (DistilDRBA at 1080p, RTX 4070 Ti with --vk-no-matrix: heads of blocks 1 and 2, 0.174 → 0.022 + 0.084
      // ms and 0.459 → 0.128 + 0.253 ms); the inputs of TemporalFix and RIFE, narrower, lost with it (0.3 ms
      // each).
      .input_nhwc = true,
      .input_nhwc_min_channels = target.matrix_units || nhwc_any_width || (nhwc_input && target.nvidia_tiles)
                                     ? 0
                                     : kInputNhwcMinChannelsWithoutMatrices,
      // The caller writes the input in Nhwc16 instead of having it copied: from 64 channels on, and at any
      // width on NVIDIA's driver, whose tiled conv takes the narrow layers too (Target::nvidia_tiles).
      // Elsewhere a narrower one stays in planes, which the direct kernel reads.
      .input_nhwc_external = nhwc_input,
      .output_nhwc_external = nhwc_output,
      .float16 = fp16};
  // Symmetric INT8 Q/DQ fusion runs before optimize() so folded weights participate in bias/activation
  // fusion and Nhwc16 layout propagation sees native I8 convolutions directly.
  (void)lower::fuse_int8_convs(graph);
  if (auto ok = lower::optimize(graph, options); !ok) return std::unexpected(ok.error());
  const bool has_f16 = std::ranges::any_of(
      graph.tensors, [](const lower::Tensor& t) { return t.type == lower::DataType::F16; });
  if (!fp16) {
    // Everything in float: a float16 constant keeps its values (already representable).
    for (lower::Tensor& t : graph.tensors) {
      if (t.type == lower::DataType::F16) t.type = lower::DataType::F32;
      if (t.value.type == lower::DataType::F16) t.value.type = lower::DataType::F32;
    }
  } else if (has_f16 && !target.f16_storage) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{} in float16: the device lacks 16-bit storage", model_id));
  }
  // The kernels read and write each tensor in its type: the Casts they would do by themselves disappear,
  // those that an FP16 model keeps around Resize for example.
  if (fold_casts && lower::fold_float_casts(graph) > 0) (void)lower::eliminate_dead_code(graph);
  // The reductions moved up ahead of the Concats and Splits that precede them (net/hoist.h).
  if (hoist_downscales(graph) > 0) (void)lower::eliminate_dead_code(graph);
  if (guarded_rife) {
    if (auto ok = check_interface(graph); !ok) return ok;
    restore_rife_interface(graph);
    if (auto ok = lower::validate(graph); !ok) return ok;
  }
  // What depends on no image (GMFlow's window masks, TemporalFix's grids) runs once, when the network is
  // loaded (net/engine.h).
  (void)lower::constant_nodes_first(graph);
  return check_interface(graph);
}

std::expected<lower::Graph, Refusal> prepare_graph(const BuildRequest& request, const Target& target) {
  auto imported = lower::load_onnx_file(request.onnx);
  if (!imported) return std::unexpected(imported.error());
  lower::Graph graph = std::move(*imported);
  if (graph.inputs.empty())
    return refuse(RefusalCode::InputMismatch, std::format("{}: no input", request.model_id));
  const auto shapes = input_shapes(graph, request);
  if (!shapes) return std::unexpected(shapes.error());
  if (auto ok = lower::infer_shapes(graph, *shapes); !ok) return std::unexpected(ok.error());
  const bool split = request.head_channels > 0;
  if (split) {
    if (auto ok = split_head(graph, request.head_channels, request.head_fixed, request.nhwc_input); !ok)
      return std::unexpected(ok.error());
  }
  if (request.head_dropped) {
    if (auto ok = drop_head(graph); !ok) return std::unexpected(ok.error());
  }
  if (request.output_channels > 0) {
    if (auto ok = keep_output_channels(graph, request.output_channels); !ok)
      return std::unexpected(ok.error());
  }
  if (request.tail_dropped) {
    if (auto ok = drop_tail(graph); !ok) return std::unexpected(ok.error());
  }
  if (request.output_phase_group > 0) {
    if (auto ok = output_by_phase(graph, request.output_phase_group); !ok) return std::unexpected(ok.error());
  }
  const bool nhwc_output =
      request.nhwc_output || request.output_phase_group > 0 || (split && request.head_fixed);
  if (auto ok = engine_passes(graph, request.model_id, request.fp16, target, true, request.nhwc_input,
                              split || request.head_dropped, nhwc_output);
      !ok)
    return std::unexpected(ok.error());
  if (split && !request.head_fixed) fixed_part_as_nhwc(graph);
  if (request.paired_branches) (void)lower::pair_branches(graph);
  return graph;
}

// --- Construction ---

std::vector<ShaderHash> shader_hashes(std::span<const Dispatch> dispatches) {
  std::set<std::string> names;
  for (const Dispatch& d : dispatches) names.insert(d.shader);
  std::vector<ShaderHash> out;
  out.reserve(names.size());
  for (const std::string& name : names)
    out.push_back({.shader = name, .hash = spirv_hash(spirv::words(name))});
  return out;
}

float layers_share(const Autotuner* tuner) {
  return tuner != nullptr && tuner->only_checks() ? 0.55F : 0.95F;
}

std::expected<ArtifactData, Refusal> build_network(const BuildRequest& request, const DeviceProfile& profile,
                                                   Autotuner* tuner, const BuildReport& report,
                                                   const std::stop_token& stop) {
  const auto progress = [&](float fraction, const std::string& stage) {
    if (report) report(fraction, stage);
  };
  progress(0.0F, "import");
  auto graph = prepare_graph(request, profile.target);
  if (!graph) return std::unexpected(graph.error());
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "build stopped");

  const std::string scope =
      std::format("{}:{}:{}:{}", request.model_id, request.model_sha256,
                  lower::format_dims(request.input_shape), request.fp16 ? "fp16" : "fp32");
  // The bar advances with the time each layer takes, not with the number of nodes: only the first layer of a
  // signature is measured (the following ones take its choice at once), and its measurement costs roughly its
  // candidates × its output elements. Advancing per node left the bar still on the first layers, then made it
  // jump, and the countdown of the preparation screen could not follow it.
  std::vector<std::vector<KernelChoice>> options(graph->nodes.size());
  std::vector<double> weights(graph->nodes.size(), 0.0);
  std::set<std::uint64_t> seen;
  for (std::size_t k = 0; k < graph->nodes.size(); ++k) {
    auto found = candidates(*graph, k, profile.target);
    if (!found) return std::unexpected(found.error());
    options[k] = std::move(*found);
    if (tuner == nullptr || options[k].size() == 1 || !seen.insert(layer_signature(*graph, k)).second)
      continue;
    const lower::Tensor& y = graph->tensors[graph->nodes[k].outputs[0]];
    weights[k] = static_cast<double>(options[k].size()) *
                 static_cast<double>(std::max<std::size_t>(1, y.known ? lower::element_count(y.dims) : 1));
  }
  constexpr float kImported = 0.05F;
  constexpr float kPipelinesShare = 0.3F;
  float prepared = kImported;
  if (tuner != nullptr) {
    const auto report_pipelines = [&](std::size_t made, std::size_t missing) {
      prepared = kImported + (kPipelinesShare * static_cast<float>(made) / static_cast<float>(missing));
      progress(prepared, std::format("pipelines: {} / {}", made, missing));
    };
    tuner->prepare(*graph, options, scope, {.stop = stop, .report = report_pipelines});
  }
  const float chosen = layers_share(tuner);
  const double total = std::max(std::accumulate(weights.begin(), weights.end(), 0.0), 1.0);
  double done = 0.0;
  std::vector<KernelChoice> choices;
  choices.reserve(graph->nodes.size());
  for (std::size_t k = 0; k < graph->nodes.size(); ++k) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "build stopped");
    if (tuner == nullptr || options[k].size() == 1) {
      choices.push_back(options[k].front());
    } else {
      auto best = tuner->choose(*graph, k, options[k], scope, stop);
      if (!best) return std::unexpected(best.error());
      choices.push_back(std::move(*best));
    }
    done += weights[k];
    progress(prepared + ((chosen - prepared) * static_cast<float>(done / total)),
             std::format("kernels: {} / {}", k + 1, graph->nodes.size()));
  }
  if (!request.strict) detail::end_separable_layers(*graph, profile.target, options, choices);
  auto program = lower(*graph, choices, profile.target);
  if (!program) return std::unexpected(program.error());
  // The interfaces stay in float16 after demote_to_half: the same test says the graph was demoted.
  const bool half_storage = artcnn_half(*graph, request.model_id, request.fp16);
  ArtifactData data{.lowering = kLoweringVersion,
                    .model_id = request.model_id,
                    .model_sha256 = request.model_sha256,
                    .device_key = profile.key,
                    .fp16 = request.fp16,
                    .strict = request.strict,
                    .half_storage = half_storage,
                    .graph = std::move(*graph),
                    .choices = std::move(choices),
                    .dispatches = std::move(program->dispatches),
                    .shaders = {}};
  data.shaders = shader_hashes(data.dispatches);
  progress(chosen, "lowered");
  return data;
}

// --- Artifact check ---

std::expected<void, Refusal> check_artifact(const ArtifactData& data, const DeviceProfile& profile) {
  if (data.lowering != kLoweringVersion) {
    return refuse(RefusalCode::FormatVersion,
                  std::format("lowering artifact {}, {} expected", data.lowering, kLoweringVersion));
  }
  if (data.device_key != profile.key) {
    return refuse(RefusalCode::DeviceMismatch,
                  std::format("artifact built for {}, device {}", data.device_key, profile.key));
  }
  for (const ShaderHash& h : data.shaders) {
    if (spirv_hash(spirv::words(h.shader)) != h.hash) {
      return refuse(RefusalCode::FormatVersion, std::format("shader {} changed since the build", h.shader));
    }
  }
  if (auto ok = lower::validate(data.graph); !ok) return std::unexpected(ok.error());
  if (data.choices.size() != data.graph.nodes.size()) {
    return refuse(RefusalCode::FormatVersion,
                  std::format("{} choices for {} nodes", data.choices.size(), data.graph.nodes.size()));
  }
  lower::GraphIndex nodes(data.graph);
  for (std::size_t k = 0; k < data.choices.size(); ++k) {
    auto options = candidates(data.graph, k, profile.target);
    if (!options) return std::unexpected(options.error());
    // Chosen on the whole network, hence outside the candidates of a node.
    if (auto taken = detail::two_nodes(data.graph, nodes, k, profile.target))
      options->push_back(std::move(taken->choice));
    if (std::ranges::find(*options, data.choices[k]) == options->end()) {
      return refuse(RefusalCode::FormatVersion,
                    std::format("node {}: variant {} no longer offered", k, data.choices[k].variant));
    }
  }
  return {};
}

std::uint64_t artifact_key(const BuildRequest& request, const DeviceProfile& profile) {
  const std::string text = std::format(
      "{}|{}|{}|{}|{}|{}|{}{}{}{}{}{}{}{}{}{}{}{}", request.model_id, request.model_sha256,
      lower::format_dims(request.input_shape), request.fp16, profile.key, kLoweringVersion, kArtifactVersion,
      request.strict ? "|strict" : "", request.float_sums ? "|float_sums" : "",
      request.unchecked ? "|unchecked" : "", request.nhwc_input ? "|nhwc_in" : "",
      request.head_channels > 0
          ? std::format("|head{}{}", request.head_channels, request.head_fixed ? "f" : "t")
          : std::string(),
      request.head_dropped ? "|nohead" : "",
      request.output_channels > 0 ? std::format("|outputs{}", request.output_channels) : std::string(),
      request.tail_dropped ? "|notail" : "",
      request.output_phase_group > 0 ? std::format("|phases{}", request.output_phase_group) : std::string(),
      request.nhwc_output ? "|nhwc_out" : "", request.paired_branches ? "|paired" : "");
  return core::fnv1a(std::as_bytes(std::span(text)));
}

// --- Files ---

std::expected<void, Refusal> write_file(const std::filesystem::path& path, std::span<const std::byte> bytes) {
  // The project's atomic write: a temporary with a name specific to this writer (the player and an export
  // compiling the same network do not mix their bytes), written to disk before the rename.
  if (auto done = core::write_atomic(path, bytes); !done)
    return refuse(RefusalCode::CacheIo, done.error().detail);
  return {};
}

int purge_stale_temporaries(const std::filesystem::path& folder, std::chrono::seconds older_than) {
  std::error_code error;
  int removed = 0;
  const auto limit = std::filesystem::file_time_type::clock::now() - older_than;
  for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
    if (!it->is_regular_file(error)) continue;
    const std::string name = core::to_utf8(it->path().filename());
    // ".<name>.<instant>-<thread>.tmp" of core::write_atomic, "<name>.tmp-<n>-<n>" of earlier versions.
    const bool temporary = (name.starts_with('.') && name.ends_with(".tmp")) || name.contains(".tmp-");
    if (!temporary) continue;
    const auto written = it->last_write_time(error);
    if (error || written > limit) continue;  // recent: another writer may be working on it
    if (std::filesystem::remove(it->path(), error)) ++removed;
  }
  return removed;
}

Purged purge_stale_artifacts(const std::filesystem::path& folder, const DeviceProfile& profile) {
  // "10de:2782:NVIDIA:": the card and the driver's name, without its version or the trial suffixes.
  const std::size_t driver_at = profile.key.find(profile.driver_build);
  if (profile.driver_build.empty() || driver_at == std::string::npos) return {};
  const std::string card = profile.key.substr(0, driver_at);
  Purged purged;
  std::error_code error;
  for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
    if (!it->is_regular_file(error) || it->path().extension() != ".ajpvk") continue;
    std::array<std::byte, 4096> head{};
    std::ifstream in(it->path(), std::ios::binary);
    in.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
    const auto stamp = read_stamp(
        std::span(head).first(static_cast<std::size_t>(std::max<std::streamsize>(in.gcount(), 0))));
    in.close();
    if (!stamp) continue;  // not an artifact of the engine: nothing to judge
    const bool this_card = stamp->device_key.starts_with(card);
    const bool stale =
        stamp->version != kArtifactVersion ||
        (this_card &&
         (!std::string_view(stamp->device_key).substr(card.size()).starts_with(profile.driver_build) ||
          stamp->lowering != kLoweringVersion));
    if (!stale) continue;
    const std::uintmax_t size = it->file_size(error);
    if (std::filesystem::remove(it->path(), error)) {
      ++purged.files;
      purged.bytes += error ? 0 : size;
    }
    error.clear();
  }
  return purged;
}

namespace {

// "<network>-<16 hexadecimal digits>.ajpvk": the network's name; empty for another file.
std::string artifact_network(const std::filesystem::path& path) {
  if (path.extension() != ".ajpvk") return {};
  const std::string stem = core::to_utf8(path.stem());
  constexpr std::size_t kKeyDigits = 16;
  if (stem.size() < kKeyDigits + 2 || stem[stem.size() - kKeyDigits - 1] != '-') return {};
  const std::string_view key = std::string_view(stem).substr(stem.size() - kKeyDigits);
  if (!std::ranges::all_of(key, [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; }))
    return {};
  return stem.substr(0, stem.size() - kKeyDigits - 1);
}

}  // namespace

Purged purge_unused_artifacts(const std::filesystem::path& folder, std::size_t keep,
                              std::chrono::hours unused_for) {
  struct Served {
    std::filesystem::path path;
    std::filesystem::file_time_type when;
    std::uintmax_t bytes = 0;
  };
  std::map<std::string, std::vector<Served>, std::less<>> networks;
  std::error_code error;
  for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
    std::error_code unread;
    if (!it->is_regular_file(unread)) continue;
    std::string network = artifact_network(it->path());
    if (network.empty()) continue;
    const auto when = it->last_write_time(unread);
    if (unread) continue;
    const std::uintmax_t bytes = it->file_size(unread);
    networks[std::move(network)].push_back(
        Served{.path = it->path(), .when = when, .bytes = unread ? 0 : bytes});
  }
  const auto oldest = std::filesystem::file_time_type::clock::now() - unused_for;
  Purged purged;
  for (auto& [network, files] : networks) {
    std::ranges::sort(files, [](const Served& a, const Served& b) { return a.when > b.when; });
    for (std::size_t k = 0; k < files.size(); ++k) {
      if (k < keep && files[k].when >= oldest) continue;
      std::error_code gone;
      if (std::filesystem::remove(files[k].path, gone)) {
        ++purged.files;
        purged.bytes += files[k].bytes;
      }
    }
  }
  return purged;
}

void touch_artifact(const std::filesystem::path& path) {
  std::error_code ignored;
  std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ignored);
}

std::expected<std::vector<std::byte>, Refusal> read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return refuse(RefusalCode::CacheIo, std::format("{} unreadable", core::to_utf8(path)));
  const std::streamsize size = in.tellg();
  in.seekg(0);
  std::vector<std::byte> bytes(static_cast<std::size_t>(std::max<std::streamsize>(size, 0)));
  in.read(reinterpret_cast<char*>(bytes.data()), size);
  if (!in) return refuse(RefusalCode::CacheIo, std::format("{}: incomplete read", core::to_utf8(path)));
  return bytes;
}

}  // namespace kirari::gpu::vk::net
