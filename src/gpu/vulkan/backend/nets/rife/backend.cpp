// Fused RIFE in the Vulkan backend (kernels/spec/rife_fused.h): "building" a ".rifefused" manifest builds
// each of the pieces it names as an .ajpvk artifact, at its fixed shape; "loading" loads them and joins them
// through the glue kernels (nets/rife/fused_engine.h). Any refusal here makes the chain fall back to the
// whole RIFE (chain_setup.cpp): the original ONNX is never touched.
#include "gpu/vulkan/backend/backend.h"

#include <format>

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/import.h"
#include "onnx/rife_split.h"

namespace kirari::gpu::vk {
namespace {

// The device as the engine sees it: the kernels that hold their weights sum in float16, which the strict
// setting refuses (nets/rife/held.h).
net::Target target_of(const net::Target& device, const BackendOptions& options) {
  net::Target target = device;
  target.resident = target.resident && !options.strict_precision;
  return target;
}

}  // namespace

std::expected<Artifact, Refusal> VulkanBackend::build_rife_fused(const ModelSpec& model,
                                                                 const ShapeSet& shapes, Progress& progress) {
  auto manifest = onnx::load_rife_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: fixed shape 1×11×{}×{} expected", h, w));
  }
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const std::size_t count = manifest->pieces.size();
  const bool matrix_glue = fused_glue_matrix_subgroup(profile_.target) != 0;
  RifeFusedKey key{.height = h,
                   .width = w,
                   .motion = manifest->output == onnx::RifeFusedOutput::Motion,
                   .warp = manifest->output == onnx::RifeFusedOutput::ImageCubic
                               ? kernels::RifeWarp::CatmullRom
                               : kernels::RifeWarp::Bilinear,
                   .plan = manifest->plan,
                   // The end computes the final ConvTranspose: through matrices on the cards that have them
                   // (fused_glue_matrix_subgroup), in FMA without matrices (−0.23 ms); in FMA, it lost with
                   // matrices (RTX 4070 Ti: +0.13 ms), hence the ConvTranspose then kept in the last piece
                   // when the glues do not take them.
                   .fused_tail = !profile_.target.matrix_units || matrix_glue};
  // With the matrix end, a kernel also makes the final ConvTranspose of the other blocks (nets/rife/ends.h),
  // in one dispatch instead of the four Convs per phase of their piece, their glue their first Conv
  // (nets/rife/glue.h), and another one the encoder (nets/rife/encoder.h).
  key.matrix_blocks = matrix_glue;
  // Without matrices, on the cards whose registers hold the weights of the ends (nets/rife/held.h).
  key.fused_ends = matrix_glue || rife_holds_weights(target_of(profile_.target, options_));
  PrecisionNotice reduced;
  bool reused = true;
  for (std::size_t i = 1 - key.first_block(); i < count; ++i) {
    const std::filesystem::path onnx = folder / core::path_from_utf8(manifest->pieces[i]);  // names in UTF-8
    auto sha = core::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    Shape input{.dims = {1, 3, h, w}};  // the encoder, one image at a time (fusion3)
    if (i > 0) {
      const kernels::FusedDims x = kernels::rife_fused_x(manifest->plan, static_cast<int>(i) - 1, h, w);
      input = {.dims = {1, x.channels, x.height, x.width}};
    }
    auto request = request_for(piece, ShapeSet{.min = input, .opt = input, .max = input});
    if (!request) return std::unexpected(std::move(request.error()));
    // FP16 tensors whatever the setting; the gate, strict or not, is the setting's (tune/gate.h).
    request->strict = options_.strict_precision;
    // The blocks read X_k in Nhwc16, written that way by the glues (rife_fused_entry and _glue, XHWC).
    request->nhwc_input = i > 0;
    request->head_dropped =
        i > 0 && rife_glue_conv_block(manifest->plan, static_cast<int>(i) - 1, key.matrix_blocks);
    const bool last = i == count - 1;
    if (last ? key.fused_tail : key.fused_ends) {
      // The final ConvTranspose, computed by the kernel of what follows it. F read in Nhwc16: four 16-byte
      // reads per point instead of 32 2-byte reads on planes.
      request->tail_dropped = true;
      request->nhwc_output = true;
    } else if (last) {
      request->output_channels = kRifeLastYChannels;
    } else if (i > 0) {
      request->output_phase_group = kRifeYPhaseGroup;  // Y stored as the glue reads it
    }
    Progress part{.report =
                      [&progress, i, count](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(count),
                                        std::format("fused RIFE {}/{}: {}", i + 1, count, stage));
                      },
                  .stop = progress.stop};
    auto built = build_request(piece, *request, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.artifacts.push_back(core::to_utf8(built->path));
    // The engine announces what its pieces announce, and comes from the cache only if they all do.
    reduced = net::merge_notices(reduced, built->reduced);
    reused = reused && built->reused;
  }
  return Artifact{.cache_key = rife_fused_artifact_key(key),
                  .path = model.onnx_path,
                  .reused = reused,
                  .reduced = reduced};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_rife_fused(const Artifact& artifact) {
  const std::optional<RifeFusedKey> key = rife_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "fused RIFE: unreadable artifact key");
  auto loaded_pieces = load_pieces(key->artifacts);
  if (!loaded_pieces) return std::unexpected(std::move(loaded_pieces.error()));
  std::vector<std::unique_ptr<VulkanEngine>> pieces = std::move(*loaded_pieces);
  // The layers that the engine computes itself, read from the ONNX of their piece (the artifact's manifest).
  auto manifest = onnx::load_rife_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (manifest->pieces.size() != static_cast<std::size_t>(key->plan.blocks) + 1)
    return refuse(RefusalCode::InputMismatch, "fused RIFE: manifest and artifact differ");
  const auto graph_of = [&](std::size_t piece) {
    return lower::load_onnx_file(artifact.path.parent_path() / core::path_from_utf8(manifest->pieces[piece]));
  };
  RifeFusedLayers layers;
  if (key->matrix_blocks) {
    auto graph = graph_of(0);
    if (!graph) return std::unexpected(std::move(graph.error()));
    auto read = net::read_encoder(*graph);
    if (!read) return std::unexpected(std::move(read.error()));
    layers.encoder = std::move(*read);
  } else if (key->fused_ends) {
    auto graph = graph_of(0);
    if (!graph) return std::unexpected(std::move(graph.error()));
    auto read = net::read_tail(*graph, kernels::kFusedEncodePlanes);
    if (!read) return std::unexpected(std::move(read.error()));
    layers.encoder_tail = std::move(*read);
  }
  for (int k = 0; k < key->plan.blocks; ++k) {
    const bool last = k == key->plan.blocks - 1;
    const bool reads_tail = last ? key->fused_tail : key->fused_ends;
    const bool head = rife_glue_conv_block(key->plan, k, key->matrix_blocks);
    if (!head && !reads_tail) continue;
    auto graph = graph_of(static_cast<std::size_t>(k) + 1);
    if (!graph) return std::unexpected(std::move(graph.error()));
    if (head) {
      auto read = net::read_head(*graph);
      if (!read) return std::unexpected(std::move(read.error()));
      layers.heads.push_back(std::move(*read));
    }
    if (reads_tail) {
      auto read = net::read_tail(*graph, last ? kRifeLastYChannels : kernels::kFusedOutChannels);
      if (!read) return std::unexpected(std::move(read.error()));
      if (last)
        layers.tail = std::move(*read);
      else
        layers.block_tails.push_back(std::move(*read));
    }
  }
  auto engine = RifeFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces), layers,
                                        target_of(profile_.target, options_));
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("fused RIFE loaded: {}×{}, {} blocks, output {}", key->width, key->height, key->plan.blocks,
                  key->motion
                      ? "flow and mask"
                      : (key->warp == kernels::RifeWarp::CatmullRom ? "frame (Catmull-Rom warp)" : "frame")));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
