// Fused DistilDRBA in the Vulkan backend (kernels/spec/drba_fused.h): "building" a ".drbafused" manifest
// builds each of the four pieces it names as an .ajpvk artifact, at its fixed shape; "loading" loads them and
// joins them through the glue kernels (nets/drba/fused_engine.h). Any refusal here makes the chain fall back
// to the whole DistilDRBA (chain_setup.cpp): the original ONNX is never touched.
#include "gpu/vulkan/backend/backend.h"

#include <format>

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/import.h"
#include "onnx/drba_split.h"

namespace kirari::gpu::vk {

bool drba_tail_float16(bool matrix_units, const BackendOptions& options) {
  return matrix_units && !options.strict_precision && !options.drba_tail_strict;
}

std::expected<Artifact, Refusal> VulkanBackend::build_drba_fused(const ModelSpec& model,
                                                                 const ShapeSet& shapes, Progress& progress) {
  auto manifest = onnx::load_drba_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kDrbaFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: fixed shape 1×7×{}×{} expected", h, w));
  }
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const std::size_t count = manifest->pieces.size();
  const int t = manifest->plan.tail;
  // On a card with matrices, the glue computes the head of block 2 (drba_fused_glue_conv_matrix.comp) and the
  // projection its tail (drba_fused_project_matrix.comp): its piece goes from the output of this head to the
  // input of the tail, and its fixed part is not built.
  const bool glue_conv =
      profile_.target.matrix_units && rife_fused_finish_matrix_subgroup(profile_.target) != 0;
  DrbaFusedKey key{.height = h, .width = w, .plan = manifest->plan, .glue_conv = glue_conv};
  // The encoder, the remainder of blocks 0 to 2 (without the fixed channels of their head), then the fixed
  // parts of these heads (net/head_split.h), in the order of DrbaFusedKey::artifacts.
  const std::size_t jobs = 2 * count - (glue_conv ? 2 : 1);
  PrecisionNotice reduced;
  bool reused = true;
  for (std::size_t job = 0; job < jobs; ++job) {
    const std::size_t i = job < count ? job : job - count + 1;
    const bool fixed = job >= count;
    const bool dropped = glue_conv && i == kernels::kDrbaFusedBlocks;
    const std::filesystem::path onnx = folder / core::path_from_utf8(manifest->pieces[i]);  // names in UTF-8
    auto sha = core::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    Shape input{.dims = {3, 3, h / t, w / t}};
    if (i > 0) {
      const kernels::DrbaFusedDims x = kernels::drba_fused_x(manifest->plan, static_cast<int>(i) - 1, h, w);
      input = {.dims = {1, x.channels, x.height, x.width}};
    }
    Progress part{.report =
                      [&progress, job, jobs](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(job) + fraction) / static_cast<float>(jobs),
                                        std::format("fused DistilDRBA {}/{}: {}", job + 1, jobs, stage));
                      },
                  .stop = progress.stop};
    auto request = request_for(piece, ShapeSet{.min = input, .opt = input, .max = input});
    if (!request) return std::unexpected(std::move(request.error()));
    // Like fused RIFE (nets/rife/backend.cpp): FP16 and float sums, strict gate. Except block 2 on a card
    // with matrices when "Speed over precision" is checked, summed in float16 like the tail of the native
    // CUDA DistilDRBA (nets/drba/tail.cuh): its Convs in c96_wino_f16, 26-27 µs instead of 32-33, the window
    // 0.998 → 0.930 ms (RTX 4070 Ti, 1080p, bench [.drba_fused_bench]) for 0.02 dB less against the float
    // interpreter (62.22 → 62.20 dB at tau 0.5); its loss and gain are announced with the engine's
    // (merge_notices). Unchecked, the setting asks for precision: block 2 stays under the strict gate.
    // Without matrices, nothing to gain (3.26 ms with the strict gate, 3.24 with the tail allowed).
    const bool tail16 = drba_tail_float16(profile_.target.matrix_units, options_);
    request->strict = !(tail16 && i == kernels::kDrbaFusedBlocks && !fixed);
    // The heads of blocks 1 and 2 read X_k in Nhwc16, written that way by their glue (drba_fused_glue.comp,
    // XHWC): without the 109-channel copy that the lowering added (net/build.cpp).
    request->nhwc_input = i >= 2;
    if (dropped) {
      request->head_dropped = true;
    } else if (i > 0) {
      request->head_channels = kernels::kDrbaFusedFixedChannels;
      request->head_fixed = fixed;
    }
    // The last block only computes the flow and the mask, which the end reads: 20 channels out of 52. With
    // matrices, its ConvTranspose is the projection, by phases like CUDA (nets/drba/tail.cuh): on the 120 ×
    // 68 grid of 1080p, the 3 × 3 Conv with 80 outputs that replaced it only launched 64 groups.
    if (dropped) {
      request->tail_dropped = true;
      request->nhwc_output = true;
    } else if (i == kernels::kDrbaFusedBlocks && !fixed) {
      request->output_channels = kernels::kDrbaFusedReadChannels;
    }
    auto built = build_request(piece, *request, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.artifacts.push_back(core::to_utf8(built->path));
    // The engine announces what its pieces announce, and comes from the cache only if they all do.
    reduced = net::merge_notices(reduced, built->reduced);
    reused = reused && built->reused;
  }
  return Artifact{.cache_key = drba_fused_artifact_key(key),
                  .path = model.onnx_path,
                  .reused = reused,
                  .reduced = reduced};
}

namespace {

// The head and the tail of block 2, read from its ONNX, which the manifest names.
std::expected<std::pair<net::ConvHead, net::ConvTail>, Refusal> last_block_ends(
    const std::filesystem::path& manifest_path) {
  auto manifest = onnx::load_drba_manifest(manifest_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (manifest->pieces.size() != kernels::kDrbaFusedBlocks + 1)
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: manifest without four pieces");
  auto graph =
      lower::load_onnx_file(manifest_path.parent_path() / core::path_from_utf8(manifest->pieces.back()));
  if (!graph) return std::unexpected(std::move(graph.error()));
  auto head = net::read_head(*graph);
  if (!head) return std::unexpected(std::move(head.error()));
  auto tail = net::read_tail(*graph, kernels::kDrbaFusedReadChannels);
  if (!tail) return std::unexpected(std::move(tail.error()));
  return std::pair{std::move(*head), std::move(*tail)};
}

}  // namespace

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_drba_fused(const Artifact& artifact) {
  const std::optional<DrbaFusedKey> key = drba_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "fused DistilDRBA: unreadable artifact key");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (const std::string& path : key->artifacts) {
    auto loaded = load(Artifact{.cache_key = {}, .path = core::path_from_utf8(path)});
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    auto* piece = dynamic_cast<VulkanEngine*>(loaded->get());
    if (piece == nullptr)
      return refuse(RefusalCode::GraphInvalid, "fused DistilDRBA: piece from another engine");
    pieces.emplace_back(piece);
    [[maybe_unused]] auto* released = loaded->release();  // the piece now belongs to pieces
  }
  std::optional<net::ConvHead> head;
  std::optional<net::ConvTail> tail;
  if (key->glue_conv) {
    auto read = last_block_ends(artifact.path);
    if (!read) return std::unexpected(std::move(read.error()));
    head = std::move(read->first);
    tail = std::move(read->second);
  }
  auto engine = DrbaFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces), head, tail,
                                        rife_fused_finish_matrix_subgroup(profile_.target));
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("fused DistilDRBA loaded: {}×{}, reduction {}{}", key->width, key->height, key->plan.tail,
                  key->glue_conv ? ", head and tail of block 2 by matrices" : ""));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
