// GMFSS cut in pieces in the Vulkan backend: its pair (onnx/gmfss_pair_pieces.h) and its fusion
// (onnx/gmfss_fusion_pieces.h). "Building" a manifest builds each network that it names as an .ajpvk
// artifact, at its fixed shape; "loading" loads them and joins them by our kernels (nets/gmfss/pair_engine.h,
// fusion_engine.h), with what these read in the whole graph. Any refusal here makes the player go back to the
// whole graphs (chain_gmfss.cpp).
#include "gpu/vulkan/backend/backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/gmfss/fusion_engine.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_motion.h"
#include "gpu/vulkan/backend/nets/gmfss/ifnet.h"
#include "gpu/vulkan/backend/nets/gmfss/neuflow_motion.h"
#include "gpu/vulkan/backend/nets/gmfss/pair_engine.h"
#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/backend/nets/rife/held.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"
#include "lower/import.h"
#include "lower/onnx_model.h"
#include "onnx/derived_files.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_fusion_pieces.h"
#include "onnx/gmfss_pair_pieces.h"
#include "onnx/neuflow_pieces.h"

namespace kirari::gpu::vk {
namespace {

// A network of a cut, and which of its tensors go by pixel where the build takes them so: those that our
// kernels write for it, or read from it.
struct GmfssNetwork {
  onnx::SplitPiece piece;
  bool input_by_pixel = false;
  bool output_by_pixel = false;
  bool paired_branches = false;  // BuildRequest::paired_branches
  // A block of the IFNet: the layers that our kernels take from it, and BuildRequest::float_sums, for float16
  // sums in its first blocks leave 43 dB of its image, below the 57 of its reference kernels.
  std::optional<IfnetLayers> ours = std::nullopt;
};

// An engine to build, from the manifest of its cut.
struct GmfssPlan {
  std::string_view kind;  // of its key
  std::string_view name;
  Shape asked;  // the one that the stage gives
  onnx::GmfssPiecesManifest manifest;
  std::vector<GmfssNetwork> networks;
};

// The whole graph that a manifest names, its first file.
std::expected<std::vector<std::byte>, Refusal> whole_graph(const std::filesystem::path& manifest_path,
                                                           const onnx::GmfssPiecesManifest& manifest) {
  return onnx::read_gmfss_piece(manifest_path.parent_path(), manifest.pieces[0], manifest.digests[0]);
}

// The networks of a cut of the pair, in its order.
std::vector<GmfssNetwork> pair_networks(bool neuflow, int h, int w) {
  if (neuflow) {
    using enum onnx::NeuflowPiece;
    return {{.piece = onnx::neuflow_piece(Encode, h, w), .output_by_pixel = true},
            {.piece = onnx::neuflow_piece(Backbone, h, w)},
            {.piece = onnx::neuflow_piece(Coarse, h, w), .output_by_pixel = true},
            {.piece = onnx::neuflow_piece(Refine, h, w), .input_by_pixel = true, .output_by_pixel = true},
            {.piece = onnx::neuflow_piece(Mask, h, w), .input_by_pixel = true},
            {.piece = onnx::neuflow_piece(Metric, h, w), .input_by_pixel = true}};
  }
  using enum onnx::GmfssPiece;
  return {{.piece = onnx::gmfss_piece(Encode, h, w), .output_by_pixel = true},
          {.piece = onnx::gmfss_piece(Backbone, h, w), .output_by_pixel = true},
          {.piece = onnx::gmfss_piece(Mask, h, w), .input_by_pixel = true},
          {.piece = onnx::gmfss_piece(Metric, h, w), .input_by_pixel = true}};
}

std::expected<GmfssPlan, Refusal> pair_plan(const std::filesystem::path& path) {
  const bool neuflow = onnx::is_manifest_of(onnx::kNeuflowPairCut, path);
  auto manifest = onnx::load_gmfss_pieces(neuflow ? onnx::kNeuflowPairCut : onnx::kGmfssPairCut, path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height, w = manifest->width;
  // The two images are at twice the fusion's size.
  return GmfssPlan{
      .kind = neuflow ? kNeuflowPairKind : kGmfssPairKind,
      .name = "GMFSS pair",
      .asked = {.dims = {1, kernels::kGmfssFramePlanes, 2 * std::int64_t{h}, 2 * std::int64_t{w}}},
      .manifest = std::move(*manifest),
      .networks = pair_networks(neuflow, h, w)};
}

std::expected<onnx::GmfssFusionTensors, Refusal> fusion_names(const std::filesystem::path& path,
                                                              const onnx::GmfssPiecesManifest& manifest) {
  auto bytes = whole_graph(path, manifest);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  return onnx::gmfss_fusion_tensors(*bytes, manifest.height, manifest.width);
}

// The blocks of the IFNet, in the order of the cut.
constexpr std::array kIfnetPieces{onnx::GmfssFusionPiece::Block0, onnx::GmfssFusionPiece::Block1,
                                  onnx::GmfssFusionPiece::Block2, onnx::GmfssFusionPiece::Block3};

std::expected<GmfssPlan, Refusal> fusion_plan(const std::filesystem::path& path, IfnetLayers ours) {
  auto manifest = onnx::load_gmfss_pieces(onnx::kGmfssFusionCut, path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const auto names = fusion_names(path, *manifest);
  if (!names) return std::unexpected(names.error());
  const int h = manifest->height, w = manifest->width;
  std::vector<GmfssNetwork> networks;
  networks.reserve(kIfnetPieces.size() + 1);
  for (const onnx::GmfssFusionPiece block : kIfnetPieces)
    networks.push_back({.piece = onnx::gmfss_piece(block, *names, h, w), .ours = ours});
  networks.push_back({.piece = onnx::gmfss_piece(onnx::GmfssFusionPiece::Grid, *names, h, w),
                      .input_by_pixel = true,
                      .paired_branches = true});
  return GmfssPlan{.kind = kGmfssFusionKind,
                   .name = "GMFSS fusion",
                   .asked = {.dims = {1, kernels::kGmfssImagePlanes, h, w}},
                   .manifest = std::move(*manifest),
                   .networks = std::move(networks)};
}

}  // namespace

// --- Building ---

std::expected<Artifact, Refusal> VulkanBackend::build_gmfss(const ModelSpec& model, const ShapeSet& shapes,
                                                            Progress& progress) {
  const bool pair = !onnx::is_manifest_of(onnx::kGmfssFusionCut, model.onnx_path);
  const auto plan =
      pair ? pair_plan(model.onnx_path)
           : fusion_plan(model.onnx_path,
                         ifnet_layers(rife_held_target(profile_.target, options_.strict_precision)));
  if (!plan) return std::unexpected(plan.error());
  if (!(shapes.min == plan->asked) || !(shapes.opt == plan->asked) || !(shapes.max == plan->asked))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("{} in pieces: fixed shape 1×{}×{}×{} expected", plan->name,
                              plan->asked.dims[1], plan->asked.dims[2], plan->asked.dims[3]));
  if (!profile_.target.f16_math)
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{} in pieces: float16 compute missing", plan->name));
  GmfssPiecesKey key{.height = plan->manifest.height, .width = plan->manifest.width, .artifacts = {}};
  const std::filesystem::path folder = model.onnx_path.parent_path();
  PrecisionNotice reduced;
  bool reused = true;
  const std::size_t count = plan->networks.size();
  for (std::size_t i = 0; i < count; ++i) {
    // The whole graph is the manifest's first file.
    const std::filesystem::path onnx = folder / core::path_from_utf8(plan->manifest.pieces[1 + i]);
    auto sha = core::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec network{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    Shape input;
    std::ranges::copy(plan->networks[i].piece.inputs[0].dims, input.dims.begin());
    Progress part{.report =
                      [&](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(count),
                                        std::format("{} {}/{}: {}", plan->name, i + 1, count, stage));
                      },
                  .stop = progress.stop};
    auto request = request_for(network, ShapeSet{.min = input, .opt = input, .max = input});
    if (!request) return std::unexpected(std::move(request.error()));
    const GmfssNetwork& how = plan->networks[i];
    request->nhwc_input = how.input_by_pixel;
    request->nhwc_output = how.output_by_pixel;
    request->paired_branches = how.paired_branches;
    if (how.ours) {
      request->float_sums = true;
      ask_ifnet_block(*request, *how.ours);
    }
    auto built = build_request(network, *request, part);
    if (!built)
      return refuse(built.error().code,
                    std::format("{}, {}: {}", plan->name, how.piece.name, built.error().detail));
    key.artifacts.push_back(core::to_utf8(built->path));
    // The engine announces what its pieces announce, and comes from the cache only if they all do.
    reduced = net::merge_notices(reduced, built->reduced);
    reused = reused && built->reused;
  }
  return Artifact{.cache_key = gmfss_pieces_key(plan->kind, key),
                  .path = model.onnx_path,
                  .reused = reused,
                  .reduced = reduced};
}

// --- Loading ---

std::optional<std::expected<std::unique_ptr<Engine>, Refusal>> VulkanBackend::load_gmfss(
    const Artifact& artifact) {
  auto pair = gmfss_pieces_key_parse(kGmfssPairKind, onnx::kGmfssPieces, artifact.cache_key);
  if (!pair) pair = gmfss_pieces_key_parse(kNeuflowPairKind, onnx::kNeuflowPieces, artifact.cache_key);
  const auto fusion = gmfss_pieces_key_parse(kGmfssFusionKind, onnx::kGmfssFusionPieces, artifact.cache_key);
  if (!pair && !fusion) return std::nullopt;
  const std::string_view name = pair ? "GMFSS pair" : "GMFSS fusion";
  const GmfssPiecesKey& key = pair ? *pair : *fusion;
  const auto started = std::chrono::steady_clock::now();
  auto engine = pair ? load_gmfss_pair(artifact, key) : load_gmfss_fusion(artifact, key);
  if (!engine) return std::unexpected(std::move(engine.error()));
  save_pipelines();
  const auto ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  log(BackendLogLevel::Info,
      std::format("{} in pieces loaded: {}×{}, {:.0f} ms", name, key.width, key.height, ms));
  return engine;
}

std::expected<std::unique_ptr<GmfssMotion>, Refusal> VulkanBackend::load_gmflow(
    const std::filesystem::path& manifest_path, const onnx::GmfssPiecesManifest& manifest,
    std::vector<std::unique_ptr<VulkanEngine>>& pieces, bool metric_by_pixel) {
  auto bytes = whole_graph(manifest_path, manifest);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  const auto model = lower::onnx::read_onnx(*bytes);
  if (!model) return refuse(RefusalCode::ModelUnreadable, model.error().detail);
  const auto net = read_gmflow(onnx::OnnxView(*model));
  if (!net) return std::unexpected(net.error());
  return GmflowMotion::create(*context_, *memory_, *pipelines_, profile_,
                              {.backbone = std::move(pieces[1]), .mask = std::move(pieces[2])}, *net,
                              manifest.height, manifest.width, metric_by_pixel);
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_gmfss_pair(const Artifact& artifact,
                                                                               const GmfssPiecesKey& key) {
  const auto plan = pair_plan(artifact.path);
  if (!plan) return std::unexpected(plan.error());
  if (key.height != plan->manifest.height || key.width != plan->manifest.width ||
      key.artifacts.size() != plan->networks.size())
    return refuse(RefusalCode::ShapeInvalid, "GMFSS pair in pieces: artifact of another pair");
  auto pieces = load_pieces(key.artifacts);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  for (std::size_t i = 0; i < pieces->size(); ++i)
    if (auto ok = check_gmfss_piece((*pieces)[i]->net().graph(), plan->networks[i].piece); !ok)
      return std::unexpected(std::move(ok.error()));
  // The first and the last network are those of every pair (onnx::GmfssPiece, onnx::NeuflowPiece).
  GmfssPairEngine::Networks around{.encode = std::move(pieces->front()), .metric = std::move(pieces->back())};
  const lower::Graph& metric = around.metric->net().graph();
  const bool metric_by_pixel = gmfss_by_pixel(metric, metric.inputs[0]);
  auto motion = [&]() -> std::expected<std::unique_ptr<GmfssMotion>, Refusal> {
    if (plan->kind == kGmfssPairKind)
      return load_gmflow(artifact.path, plan->manifest, *pieces, metric_by_pixel);
    return NeuflowMotion::create(*context_, *memory_, *pipelines_,
                                 {.backbone = std::move((*pieces)[1]),
                                  .coarse = std::move((*pieces)[2]),
                                  .refine = std::move((*pieces)[3]),
                                  .mask = std::move((*pieces)[4])},
                                 key.height, key.width, metric_by_pixel);
  }();
  if (!motion) return std::unexpected(std::move(motion.error()));
  auto engine = GmfssPairEngine::create(*context_, *memory_, *pipelines_, key.height, key.width,
                                        std::move(around), std::move(*motion));
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info, std::format("GMFSS pair in pieces: {}", (*engine)->motion().kernels()));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_gmfss_fusion(const Artifact& artifact,
                                                                                 const GmfssPiecesKey& key) {
  auto manifest = onnx::load_gmfss_pieces(onnx::kGmfssFusionCut, artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (key.height != manifest->height || key.width != manifest->width)
    return refuse(RefusalCode::ShapeInvalid, "GMFSS fusion in pieces: artifact of another size");
  auto names = fusion_names(artifact.path, *manifest);
  if (!names) return std::unexpected(std::move(names.error()));
  auto pieces = load_pieces(key.artifacts);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  const net::Target target = rife_held_target(profile_.target, options_.strict_precision);
  GmfssFusionEngine::Networks networks{
      .ifnet = {}, .grid = std::move(pieces->back()), .names = std::move(*names)};
  for (std::size_t i = 0; i < networks.ifnet.size(); ++i) {
    // The whole graph is the manifest's first file.
    const auto graph =
        lower::load_onnx_file(artifact.path.parent_path() / core::path_from_utf8(manifest->pieces[1 + i]));
    if (!graph) return std::unexpected(graph.error());
    auto block = GmfssIfnet::read_block(std::move((*pieces)[i]), *graph, ifnet_layers(target));
    if (!block) return std::unexpected(std::move(block.error()));
    networks.ifnet[i] = std::move(*block);
  }
  auto engine = GmfssFusionEngine::create(*context_, *memory_, *pipelines_, target, key, std::move(networks));
  if (!engine) return std::unexpected(std::move(engine.error()));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
