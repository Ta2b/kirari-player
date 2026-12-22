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
  RifeFusedKey key{
      .height = h,
      .width = w,
      .motion = manifest->output == onnx::RifeFusedOutput::Motion,
      .warp = manifest->output == onnx::RifeFusedOutput::ImageCubic ? kernels::RifeWarp::CatmullRom
                                                                    : kernels::RifeWarp::Bilinear,
      .plan = manifest->plan,
      // The end computes the final ConvTranspose: through matrices on the cards that have them
      // (rife_fused_finish_matrix_subgroup), in FMA without matrices (−0.23 ms); in FMA, it lost with
      // matrices (RTX 4070 Ti: +0.13 ms), hence the ConvTranspose then kept in the last piece when the
      // subgroups do not suit.
      .fused_tail = !profile_.target.matrix_units || rife_fused_finish_matrix_subgroup(profile_.target) != 0};
  // With the matrix end, the final ConvTranspose of the other blocks is also done by phases and matrices
  // (rife_fused_project_matrix), in one dispatch instead of the four Convs per phase of their piece.
  key.matrix_blocks = profile_.target.matrix_units && rife_fused_finish_matrix_subgroup(profile_.target) != 0;
  PrecisionNotice reduced;
  bool reused = true;
  for (std::size_t i = 0; i < count; ++i) {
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
    // FP16 tensors and strict gate, whatever the "Speed over precision" setting: only the variants with float
    // sums and coopmat_acc16 (float16 sums) are measured, which the end-to-end gate sends back to their float
    // tile if they lose (tune/gate.h).
    request->strict = true;
    // The blocks read X_k in Nhwc16, written that way by the glues (rife_fused_entry and _glue, XHWC).
    request->nhwc_input = i > 0;
    request->head_dropped =
        i > 0 && rife_glue_conv_block(manifest->plan, static_cast<int>(i) - 1, key.matrix_blocks);
    if (i == count - 1 && key.fused_tail) {
      request->tail_dropped = true;  // the final ConvTranspose, computed by the end
      // F read by the matrix end in Nhwc16: four 16-byte reads per point instead of 32 2-byte reads on
      // planes.
      request->nhwc_output =
          profile_.target.matrix_units && rife_fused_finish_matrix_subgroup(profile_.target) != 0;
    } else if (i == count - 1) {
      request->output_channels = kRifeLastYChannels;
    } else if (i > 0 && key.matrix_blocks) {
      request->tail_dropped = true;  // the final ConvTranspose, done separately by phases
      request->nhwc_output = true;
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
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (const std::string& path : key->artifacts) {
    auto loaded = load(Artifact{.cache_key = {}, .path = core::path_from_utf8(path)});
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    auto* piece = dynamic_cast<VulkanEngine*>(loaded->get());
    if (piece == nullptr) return refuse(RefusalCode::GraphInvalid, "fused RIFE: piece from another engine");
    pieces.emplace_back(piece);
    [[maybe_unused]] auto* released = loaded->release();  // the piece now belongs to pieces
  }
  // The heads that the glue computes and the tail that the end computes, read from the ONNX of their block
  // (the artifact's manifest).
  auto manifest = onnx::load_rife_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (manifest->pieces.size() != key->artifacts.size())
    return refuse(RefusalCode::InputMismatch, "fused RIFE: manifest and artifact differ");
  const auto block_graph = [&](int k) {
    return lower::load_onnx_file(artifact.path.parent_path() /
                                 core::path_from_utf8(manifest->pieces[static_cast<std::size_t>(k) + 1]));
  };
  std::vector<net::ConvHead> heads;
  std::optional<net::ConvTail> tail;
  std::vector<net::ConvTail> block_tails;
  for (int k = 0; k < key->plan.blocks; ++k) {
    const bool last = k == key->plan.blocks - 1;
    const bool reads_tail = last ? key->fused_tail : key->matrix_blocks;
    const bool head = rife_glue_conv_block(key->plan, k, key->matrix_blocks);
    if (!head && !reads_tail) continue;
    auto graph = block_graph(k);
    if (!graph) return std::unexpected(std::move(graph.error()));
    if (head) {
      auto read = net::read_head(*graph);
      if (!read) return std::unexpected(std::move(read.error()));
      heads.push_back(std::move(*read));
    }
    if (reads_tail) {
      auto read = net::read_tail(*graph, last ? kRifeLastYChannels : kernels::kFusedOutChannels);
      if (!read) return std::unexpected(std::move(read.error()));
      if (last)
        tail = std::move(*read);
      else
        block_tails.push_back(std::move(*read));
    }
  }
  const std::uint32_t matrix_subgroup =
      profile_.target.matrix_units ? rife_fused_finish_matrix_subgroup(profile_.target) : 0;
  if (key->matrix_blocks && matrix_subgroup == 0)
    return refuse(RefusalCode::GraphInvalid, "fused RIFE: block tails without the end by matrices");
  auto engine = RifeFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces), heads,
                                        tail, matrix_subgroup, block_tails);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("fused RIFE loaded: {}×{}, {} blocks, output {}", key->width, key->height, key->plan.blocks,
                  key->motion
                      ? "flow and mask"
                      : (key->warp == kernels::RifeWarp::CatmullRom ? "frame (Catmull-Rom warp)" : "frame")));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
