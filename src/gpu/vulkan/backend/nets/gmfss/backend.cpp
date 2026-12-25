// GMFSS cut in pieces in the Vulkan backend: its pair (onnx/gmfss_pair_pieces.h) and its fusion
// (onnx/gmfss_fusion_pieces.h). "Building" a manifest builds each network that it names as an .ajpvk
// artifact, at its fixed shape; "loading" loads them and joins them by our kernels (nets/gmfss/pair_engine.h,
// fusion_engine.h), with what these read in the whole graph. Any refusal here makes the player go back to the
// whole graphs (chain_gmfss.cpp).
#include "gpu/vulkan/backend/backend.h"

#include <algorithm>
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
#include "gpu/vulkan/backend/nets/gmfss/pair_engine.h"
#include "gpu/vulkan/backend/nets/gmfss/pieces.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"
#include "lower/onnx_model.h"
#include "onnx/derived_files.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_fusion_pieces.h"
#include "onnx/gmfss_pair_pieces.h"

namespace kirari::gpu::vk {
namespace {

// A network of a cut, and which of its tensors go by pixel where the build takes them so: those that our
// kernels write for it, or read from it.
struct GmfssNetwork {
  onnx::SplitPiece piece;
  bool input_by_pixel = false;
  bool output_by_pixel = false;
  // BuildRequest::float_sums: float16 sums in the first blocks of the middle image's network leave 43 dB of
  // it, below the 57 of its reference kernels.
  bool float_sums = false;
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

std::expected<GmfssPlan, Refusal> pair_plan(const std::filesystem::path& path) {
  using onnx::GmfssPiece;
  auto manifest = onnx::load_gmfss_pieces(onnx::kGmfssPairCut, path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height, w = manifest->width;
  // The two images are at twice the fusion's size.
  return GmfssPlan{
      .kind = kGmfssPairKind,
      .name = "GMFSS pair",
      .asked = {.dims = {1, kernels::kGmfssFramePlanes, 2 * std::int64_t{h}, 2 * std::int64_t{w}}},
      .manifest = std::move(*manifest),
      .networks = {{.piece = onnx::gmfss_piece(GmfssPiece::Encode, h, w), .output_by_pixel = true},
                   {.piece = onnx::gmfss_piece(GmfssPiece::Backbone, h, w), .output_by_pixel = true},
                   {.piece = onnx::gmfss_piece(GmfssPiece::Mask, h, w), .input_by_pixel = true},
                   {.piece = onnx::gmfss_piece(GmfssPiece::Metric, h, w), .input_by_pixel = true}}};
}

std::expected<onnx::GmfssFusionTensors, Refusal> fusion_names(const std::filesystem::path& path,
                                                              const onnx::GmfssPiecesManifest& manifest) {
  auto bytes = whole_graph(path, manifest);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  return onnx::gmfss_fusion_tensors(*bytes);
}

std::expected<GmfssPlan, Refusal> fusion_plan(const std::filesystem::path& path) {
  using onnx::GmfssFusionPiece;
  auto manifest = onnx::load_gmfss_pieces(onnx::kGmfssFusionCut, path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const auto names = fusion_names(path, *manifest);
  if (!names) return std::unexpected(names.error());
  const int h = manifest->height, w = manifest->width;
  return GmfssPlan{
      .kind = kGmfssFusionKind,
      .name = "GMFSS fusion",
      .asked = {.dims = {1, kernels::kGmfssImagePlanes, h, w}},
      .manifest = std::move(*manifest),
      .networks = {
          {.piece = onnx::gmfss_piece(GmfssFusionPiece::Middle, *names, h, w), .float_sums = true},
          {.piece = onnx::gmfss_piece(GmfssFusionPiece::Grid, *names, h, w), .input_by_pixel = true}}};
}

}  // namespace

// --- Building ---

std::expected<Artifact, Refusal> VulkanBackend::build_gmfss(const ModelSpec& model, const ShapeSet& shapes,
                                                            Progress& progress) {
  const bool pair = onnx::is_manifest_of(onnx::kGmfssPairCut, model.onnx_path);
  const auto plan = pair ? pair_plan(model.onnx_path) : fusion_plan(model.onnx_path);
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
    request->float_sums = plan->networks[i].float_sums;
    request->nhwc_input = plan->networks[i].input_by_pixel;
    request->nhwc_output = plan->networks[i].output_by_pixel;
    auto built = build_request(network, *request, part);
    if (!built) return std::unexpected(std::move(built.error()));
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
  const auto pair = gmfss_pieces_key_parse(kGmfssPairKind, onnx::kGmfssPieces, artifact.cache_key);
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

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_gmfss_pair(const Artifact& artifact,
                                                                               const GmfssPiecesKey& key) {
  auto manifest = onnx::load_gmfss_pieces(onnx::kGmfssPairCut, artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (key.height != manifest->height || key.width != manifest->width)
    return refuse(RefusalCode::ShapeInvalid, "GMFSS pair in pieces: artifact of another size");
  auto bytes = whole_graph(artifact.path, *manifest);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  const auto model = lower::onnx::read_onnx(*bytes);
  if (!model) return refuse(RefusalCode::ModelUnreadable, model.error().detail);
  const auto net = read_gmflow(onnx::OnnxView(*model));
  if (!net) return std::unexpected(net.error());
  auto pieces = load_pieces(key.artifacts);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  auto engine =
      GmfssPairEngine::create(*context_, *memory_, *pipelines_, profile_, key, std::move(*pieces), *net);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info, std::format("GMFSS pair in pieces: GMFlow {}", (*engine)->flow_kernels()));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_gmfss_fusion(const Artifact& artifact,
                                                                                 const GmfssPiecesKey& key) {
  auto manifest = onnx::load_gmfss_pieces(onnx::kGmfssFusionCut, artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (key.height != manifest->height || key.width != manifest->width)
    return refuse(RefusalCode::ShapeInvalid, "GMFSS fusion in pieces: artifact of another size");
  const auto names = fusion_names(artifact.path, *manifest);
  if (!names) return std::unexpected(names.error());
  auto pieces = load_pieces(key.artifacts);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  auto engine = GmfssFusionEngine::create(*context_, *memory_, *pipelines_, key, *names, std::move(*pieces));
  if (!engine) return std::unexpected(std::move(engine.error()));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
