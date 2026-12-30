// Fused TemporalFix in the Vulkan backend (kernels/spec/tfix_fused.h): "building" a ".tfixfused" manifest
// builds each of the pieces it names as an .ajpvk artifact, at its fixed shape; "loading" loads them and
// joins them through the glue kernels (nets/tfix/fused_engine.h). Any refusal here makes the stage fall back
// to the graph with the encoder cache (chain_temporal.cpp): the original ONNX is never touched.
#include "gpu/vulkan/backend/backend.h"

#include <format>

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/conv_separable.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/tfix/encoder.h"
#include "gpu/vulkan/backend/nets/tfix/entry.h"
#include "gpu/vulkan/backend/nets/tfix/fused_engine.h"
#include "gpu/vulkan/backend/nets/tfix/head.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk {
namespace {

// The layers that kernels may compute, from the pieces of an engine.
std::expected<TfixFusedLayers, Refusal> read_tfix_layers(const onnx::TfixFusedManifest& manifest,
                                                         const std::filesystem::path& folder) {
  TfixFusedLayers layers;
  const bool window = manifest.role == onnx::TfixRole::Window;
  for (std::size_t i = window ? 1 : 0; i < manifest.pieces.size(); ++i) {
    auto graph = lower::load_onnx_file(folder / core::path_from_utf8(manifest.pieces[i]));
    if (!graph) return std::unexpected(std::move(graph.error()));
    if (!window) {
      // What the Resize after the encoder read of it is still there.
      (void)lower::eliminate_dead_code(*graph);
      lower::compact(*graph);
      auto encoder = net::read_traits(*graph);
      if (!encoder) return std::unexpected(std::move(encoder.error()));
      layers.encoder = std::move(*encoder);
    } else if (i <= kTfixEntries) {
      auto entry = net::read_head(*graph);
      if (!entry) return std::unexpected(std::move(entry.error()));
      layers.entries[i - 1] = std::move(*entry);
    } else {
      auto head = net::read_confidence(*graph);
      if (!head) return std::unexpected(std::move(head.error()));
      layers.head = std::move(*head);
    }
  }
  return layers;
}

}  // namespace

std::expected<Artifact, Refusal> VulkanBackend::build_tfix_fused(const ModelSpec& model,
                                                                 const ShapeSet& shapes, Progress& progress) {
  auto manifest = onnx::load_tfix_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const std::int64_t scale = manifest->half ? 2 : 1;
  // The stage asks for the shape of a work image.
  const Shape expected{.dims = {1, kernels::kTfixImage, h * scale, w * scale}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused TemporalFix: fixed shape 1×3×{}×{} expected", h * scale, w * scale));
  const bool window = manifest->role == onnx::TfixRole::Window;
  TfixFusedKey key{.window = window, .height = h, .width = w, .half = manifest->half, .artifacts = {}};
  const std::filesystem::path folder = model.onnx_path.parent_path();
  // The encoder; or the head, and the first Conv of blocks 1 and 2 with their input: by kernels of the engine
  // where they run.
  bool own_last = false;  // the last piece, not built
  if (const auto layers = read_tfix_layers(*manifest, folder)) {
    const net::Target& target = profile_.target;
    own_last = window ? tfix_head_cut(target, layers->head).has_value()
                      : tfix_encoder_cut(target, layers->encoder).has_value();
    key.own_entries = window && tfix_entry_cut(target, 1, layers->entries[0]).has_value() &&
                      tfix_entry_cut(target, 2, layers->entries[1]).has_value();
  }
  const std::size_t count = manifest->pieces.size() - (own_last ? 1U : 0U);
  PrecisionNotice reduced;
  bool reused = true;
  for (std::size_t i = 0; i < count; ++i) {
    const std::filesystem::path onnx = folder / core::path_from_utf8(manifest->pieces[i]);
    auto sha = core::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    const TfixPieceDims dims = tfix_piece_dims(window, static_cast<int>(i), h, w);
    const Shape input{.dims = dims.input};
    Progress part{.report =
                      [&progress, i, count](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(count),
                                        std::format("fused TemporalFix {}/{}: {}", i + 1, count, stage));
                      },
                  .stop = progress.stop};
    auto request = request_for(piece, ShapeSet{.min = input, .opt = input, .max = input});
    if (!request) return std::unexpected(std::move(request.error()));
    // Strict gate: TemporalFix precedes SPAN, which magnifies a drift. Except, unless the setting asks for
    // precision, where the kernels that add up in float16 are the fast ones: the blocks of a window on
    // the matrices of net::detail::separable_layers, whose separable layers take one launch
    // (net_conv_separable_f16.comp), as under CUDA, which brings a block from 80 to 68 dB of the float
    // computation and the image, on real frames, from 76.8 to 76.6 (L4); and every piece without matrices,
    // for the weights kept in registers (net/conv_held_wino.h, net/conv_held_stride.h).
    const net::Target& target = profile_.target;
    const bool half_sums =
        target.matrix_units ? window && net::detail::separable_layers(target) : target.resident;
    request->strict = options_.strict_precision || !half_sums;
    // The blocks and the head of the window read their input in Nhwc16 where the build decides so (with
    // matrices, or on NVIDIA's driver), written that way by tfix_fused_first, _glue and _conf instead of
    // being copied.
    request->nhwc_input = window;
    request->head_dropped = key.own_entries && i >= 1 && i <= kTfixEntries;
    auto built = build_request(piece, *request, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.artifacts.push_back(core::to_utf8(built->path));
    // The engine announces what its pieces announce, and comes from the cache only if they all do.
    reduced = net::merge_notices(reduced, built->reduced);
    reused = reused && built->reused;
  }
  return Artifact{.cache_key = tfix_fused_artifact_key(key),
                  .path = model.onnx_path,
                  .reused = reused,
                  .reduced = reduced};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_tfix_fused(const Artifact& artifact) {
  const std::optional<TfixFusedKey> key = tfix_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "fused TemporalFix: unreadable artifact key");
  auto loaded_pieces = load_pieces(key->artifacts);
  if (!loaded_pieces) return std::unexpected(std::move(loaded_pieces.error()));
  std::vector<std::unique_ptr<VulkanEngine>> pieces = std::move(*loaded_pieces);
  TfixFusedLayers layers;
  if (key->own_encoder() || key->own_head() || key->own_entries) {
    auto manifest = onnx::load_tfix_manifest(artifact.path);
    if (!manifest) return std::unexpected(std::move(manifest.error()));
    auto read = read_tfix_layers(*manifest, artifact.path.parent_path());
    if (!read) return std::unexpected(std::move(read.error()));
    layers = std::move(*read);
  }
  auto engine = TfixFusedEngine::create(*context_, *memory_, *pipelines_, *tfix_frames_, *key,
                                        std::move(pieces), layers, profile_.target);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("fused TemporalFix loaded: {}, network {}×{}{}", key->window ? "window" : "encoder",
                  key->width, key->height, key->half ? ", half size" : ""));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
