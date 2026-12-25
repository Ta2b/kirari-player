// GMFSS's pair in pieces in the Vulkan backend (onnx/gmfss_pair_pieces.h): "building" a ".gmfsspieces"
// manifest builds each network it names as an .ajpvk artifact, at its fixed shape; "loading" loads them,
// reads the weights of our kernels in the whole pair and joins them (nets/gmfss/pair_engine.h). Any refusal
// here makes the player go back to the whole graph (chain_gmfss.cpp).
#include "gpu/vulkan/backend/backend.h"

#include <chrono>
#include <format>

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/gmfss/pair_engine.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/onnx_model.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pair_pieces.h"

namespace kirari::gpu::vk {

std::expected<Artifact, Refusal> VulkanBackend::build_gmfss_pair(const ModelSpec& model,
                                                                 const ShapeSet& shapes, Progress& progress) {
  auto manifest = onnx::load_gmfss_pieces_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  // The stage asks for the shape of frames: the two images at twice the fusion's size.
  const Shape expected{.dims = {1, 6, 2 * std::int64_t{h}, 2 * std::int64_t{w}}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("GMFSS pair in pieces: fixed shape 1×6×{}×{} expected", 2 * h, 2 * w));
  if (!profile_.target.f16_math)
    return refuse(RefusalCode::FeatureUnavailable, "GMFSS pair in pieces: float16 compute missing");
  GmfssPairKey key{.height = h, .width = w, .artifacts = {}};
  const std::filesystem::path folder = model.onnx_path.parent_path();
  PrecisionNotice reduced;
  bool reused = true;
  for (std::size_t i = 0; i < onnx::kGmfssPieces; ++i) {
    // The whole pair is the manifest's first file.
    const std::filesystem::path onnx = folder / core::path_from_utf8(manifest->pieces[1 + i]);
    auto sha = core::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    const auto kind = static_cast<onnx::GmfssPiece>(i);
    const onnx::SplitPiece cut = onnx::gmfss_piece(kind, h, w);
    Shape input;
    std::ranges::copy(cut.inputs[0].dims, input.dims.begin());
    Progress part{.report =
                      [&progress, i](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report(
                            (static_cast<float>(i) + fraction) / static_cast<float>(onnx::kGmfssPieces),
                            std::format("GMFSS pair {}/{}: {}", i + 1, onnx::kGmfssPieces, stage));
                      },
                  .stop = progress.stop};
    auto request = request_for(piece, ShapeSet{.min = input, .opt = input, .max = input});
    if (!request) return std::unexpected(std::move(request.error()));
    // Strict gate, like RIFE and DistilDRBA: the splats and the fusion follow.
    request->strict = true;
    // Our kernels write the inputs of the mask and of the MetricNet by pixel where the build takes them so.
    request->nhwc_input = kind != onnx::GmfssPiece::Encode;
    auto built = build_request(piece, *request, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.artifacts.push_back(core::to_utf8(built->path));
    // The engine announces what its pieces announce, and comes from the cache only if they all do.
    reduced = net::merge_notices(reduced, built->reduced);
    reused = reused && built->reused;
  }
  return Artifact{.cache_key = gmfss_pair_artifact_key(key),
                  .path = model.onnx_path,
                  .reused = reused,
                  .reduced = reduced};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_gmfss_pair(const Artifact& artifact) {
  const std::optional<GmfssPairKey> key = gmfss_pair_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "GMFSS pair in pieces: unreadable artifact key");
  auto manifest = onnx::load_gmfss_pieces_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (key->height != manifest->height || key->width != manifest->width)
    return refuse(RefusalCode::ShapeInvalid, "GMFSS pair in pieces: artifact of another size");
  const auto started = std::chrono::steady_clock::now();
  auto bytes = onnx::read_gmfss_piece(artifact.path.parent_path(), manifest->pieces[0], manifest->digests[0]);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  const auto model = lower::onnx::read_onnx(*bytes);
  if (!model) return refuse(RefusalCode::ModelUnreadable, model.error().detail);
  const auto net = read_gmflow(onnx::OnnxView(*model));
  if (!net) return std::unexpected(net.error());
  auto pieces = load_pieces(key->artifacts);
  if (!pieces) return std::unexpected(std::move(pieces.error()));
  auto engine =
      GmfssPairEngine::create(*context_, *memory_, *pipelines_, profile_, *key, std::move(*pieces), *net);
  if (!engine) return std::unexpected(std::move(engine.error()));
  save_pipelines();
  const auto ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  log(BackendLogLevel::Info, std::format("GMFSS pair in pieces loaded: fusion {}×{}, GMFlow {}, {:.0f} ms",
                                         key->width, key->height, (*engine)->flow_kernels(), ms));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
