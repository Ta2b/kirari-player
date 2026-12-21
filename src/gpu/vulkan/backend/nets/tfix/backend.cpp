// Fused TemporalFix in the Vulkan backend (kernels/spec/tfix_fused.h): "building" a ".tfixfused" manifest
// builds each of the pieces it names as an .ajpvk artifact, at its fixed shape; "loading" loads them and
// joins them through the glue kernels (nets/tfix/fused_engine.h). Any refusal here makes the stage fall back
// to the graph with the encoder cache (chain_temporal.cpp): the original ONNX is never touched.
#include "gpu/vulkan/backend/backend.h"

#include <format>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/tfix/fused_engine.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/refuse.h"
#include "onnx/sha256.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk {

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
  const std::size_t count = manifest->pieces.size();
  PrecisionNotice reduced;
  bool reused = true;
  for (std::size_t i = 0; i < count; ++i) {
    const std::filesystem::path onnx = folder / core::path_from_utf8(manifest->pieces[i]);
    auto sha = onnx::sha256_file_known(onnx);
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
    // Strict gate whatever the "Speed over precision" setting, like RIFE and DRBA: TemporalFix precedes SPAN,
    // which magnifies a drift.
    request->strict = true;
    // The blocks and the head of the window read their input in Nhwc16 where the build decides so (with
    // matrices), written that way by tfix_fused_first, _glue and _conf instead of being copied.
    request->nhwc_input = window;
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
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (const std::string& path : key->artifacts) {
    auto loaded = load(Artifact{.cache_key = {}, .path = core::path_from_utf8(path)});
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    auto* piece = dynamic_cast<VulkanEngine*>(loaded->get());
    if (piece == nullptr)
      return refuse(RefusalCode::GraphInvalid, "fused TemporalFix: piece from another engine");
    pieces.emplace_back(piece);
    [[maybe_unused]] auto* released = loaded->release();  // the piece now belongs to pieces
  }
  auto engine = TfixFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces));
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("fused TemporalFix loaded: {}, network {}×{}{}", key->window ? "window" : "encoder",
                  key->width, key->height, key->half ? ", half size" : ""));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
