// Fused DistilDRBA in the Vulkan backend (kernels/spec/drba_fused.h): "building" a ".drbafused" manifest
// builds each of the four pieces it names as an .ajpvk artifact, at its fixed shape; "loading" loads them and
// joins them through the glue kernels (nets/drba/fused_engine.h). Any refusal here makes the chain fall back
// to the whole DistilDRBA (chain_setup.cpp): the original ONNX is never touched.
#include "gpu/vulkan/backend/backend.h"

#include <format>
#include <optional>
#include <vector>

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

DrbaHalfSums drba_half_sums(const net::Target& target, const BackendOptions& options) {
  if (options.strict_precision) return DrbaHalfSums::None;
  if (target.matrix_units) return options.drba_tail_strict ? DrbaHalfSums::None : DrbaHalfSums::Tail;
  return target.resident ? DrbaHalfSums::Everywhere : DrbaHalfSums::None;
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
  // On a card with matrices, the glue computes the head of block 2 (drba_fused_glue_conv_matrix.comp), whose
  // fixed part is not built, and separate kernels the final ConvTranspose of each block
  // (rife_fused_tables_matrix.comp, drba_fused_project_matrix.comp): its piece stops before it.
  const bool matrices = fused_glue_matrix_subgroup(profile_.target) != 0;
  DrbaFusedKey key{.height = h, .width = w, .matrices = matrices};
  // The encoder, the remainder of blocks 0 to 2 (without the fixed channels of their head), then the fixed
  // parts of these heads (net/head_split.h), in the order of DrbaFusedKey::artifacts.
  const std::size_t jobs = 2 * count - (matrices ? 2 : 1);
  PrecisionNotice reduced;
  bool reused = true;
  for (std::size_t job = 0; job < jobs; ++job) {
    const std::size_t i = job < count ? job : job - count + 1;
    const bool fixed = job >= count;
    const bool last = i == kernels::kDrbaFusedBlocks;
    const std::filesystem::path onnx = folder / core::path_from_utf8(manifest->pieces[i]);  // names in UTF-8
    auto sha = core::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    // The encoder, one image at a time (fusion3).
    Shape input{.dims = {1, 3, h / kernels::kDrbaFusedReduce, w / kernels::kDrbaFusedReduce}};
    if (i > 0) {
      const kernels::DrbaFusedDims x = kernels::drba_fused_x(static_cast<int>(i) - 1, h, w);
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
    // FP16 tensors and float sums, strict gate, but where drba_half_sums allows float16 ones, whose loss and
    // gain are announced with the engine's (merge_notices). Block 2 on a card with matrices: its Convs in
    // c96_wino_f16, 26-27 µs instead of 32-33, the window 0.998 → 0.930 ms (RTX 4070 Ti, 1080p, bench
    // [.drba_fused_bench]) for 0.02 dB less against the float interpreter (62.22 → 62.20 dB at tau 0.5).
    // Every piece where the kernels that keep their weights in registers exist: 73.7 dB against the exact
    // network on sixteen instants of real pictures, 74.3 under the strict gate. Elsewhere, nothing to gain.
    const DrbaHalfSums halves = drba_half_sums(profile_.target, options_);
    request->strict = halves == DrbaHalfSums::None || (halves == DrbaHalfSums::Tail && (!last || fixed));
    // The heads of blocks 1 and 2 read X_k in Nhwc16, written that way by their glue (drba_fused_glue.comp):
    // without the 109-channel copy that the lowering added (net/build.cpp).
    request->nhwc_input = i >= 2;
    if (matrices && last) {
      request->head_dropped = true;
    } else if (i > 0) {
      request->head_channels = kernels::kDrbaFusedFixedChannels;
      request->head_fixed = fixed;
    }
    // Without matrices, each block writes Y stored by phase, as the kernel after it reads it
    // (rife_fused_tables.comp, drba_fused_finish.comp); the last one only computes the flow and the mask,
    // which the end reads: 20 channels out of 52.
    if (i > 0 && !fixed) {
      if (matrices) {
        request->tail_dropped = true;
        request->nhwc_output = true;
      } else if (last) {
        request->output_channels = kernels::kDrbaFusedReadChannels;
        request->output_phase_group = kernels::kDrbaFusedReadChannels / 4;
      } else {
        request->output_phase_group = kRifeYPhaseGroup;
      }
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

// What the pieces leave to the glues on a card with matrices, read from the ONNX of the blocks, which the
// manifest names: the head of block 2, and the final ConvTranspose of each block.
struct BlockEnds {
  net::ConvHead head;
  std::vector<net::ConvTail> tails;
};

std::expected<BlockEnds, Refusal> block_ends(const std::filesystem::path& manifest_path) {
  auto manifest = onnx::load_drba_manifest(manifest_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (manifest->pieces.size() != kernels::kDrbaFusedBlocks + 1)
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: manifest without four pieces");
  BlockEnds ends;
  for (std::size_t i = 1; i <= kernels::kDrbaFusedBlocks; ++i) {
    const bool last = i == kernels::kDrbaFusedBlocks;
    auto graph =
        lower::load_onnx_file(manifest_path.parent_path() / core::path_from_utf8(manifest->pieces[i]));
    if (!graph) return std::unexpected(std::move(graph.error()));
    auto tail =
        net::read_tail(*graph, last ? kernels::kDrbaFusedReadChannels : kernels::kDrbaFusedOutChannels);
    if (!tail) return std::unexpected(std::move(tail.error()));
    ends.tails.push_back(std::move(*tail));
    if (!last) continue;
    auto head = net::read_head(*graph);
    if (!head) return std::unexpected(std::move(head.error()));
    ends.head = std::move(*head);
  }
  return ends;
}

}  // namespace

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_drba_fused(const Artifact& artifact) {
  const std::optional<DrbaFusedKey> key = drba_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "fused DistilDRBA: unreadable artifact key");
  auto loaded_pieces = load_pieces(key->artifacts);
  if (!loaded_pieces) return std::unexpected(std::move(loaded_pieces.error()));
  std::vector<std::unique_ptr<VulkanEngine>> pieces = std::move(*loaded_pieces);
  std::optional<net::ConvHead> head;
  std::vector<net::ConvTail> tails;
  if (key->matrices) {
    auto read = block_ends(artifact.path);
    if (!read) return std::unexpected(std::move(read.error()));
    head = std::move(read->head);
    tails = std::move(read->tails);
  }
  auto engine = DrbaFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces), head,
                                        tails, profile_.target);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info, std::format("fused DistilDRBA loaded: {}×{}{}", key->width, key->height,
                                         key->matrices ? ", ends of the blocks by matrices" : ""));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
