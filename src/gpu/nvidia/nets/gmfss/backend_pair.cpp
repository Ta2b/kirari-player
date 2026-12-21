// GMFSS's pair in the CUDA backend (onnx/gmfss_pair_split.h, docs/engines.md): "building" a ".gmfsspair"
// manifest returns an artifact without building anything; "loading" reads GMFlow, the FeatureNet and the
// MetricNet of the whole pair it names back into our kernels. A refusal here sends GMFSS to Vulkan.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <string_view>
#include <utility>

#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/sched/graphs.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pair_native.h"
#include "onnx/gmfss_pair_split.h"

namespace kirari::gpu::cuda {
namespace {

constexpr char kGmfssCudaTag[] = "cuda-fixe-v1";

}  // namespace

std::expected<Artifact, Refusal> CudaBackend::build_gmfss_pair(const ModelSpec& model, const ShapeSet& shapes,
                                                               Progress& progress) {
  auto manifest = onnx::load_gmfss_pair_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  // The stage asks for the shape of frames: the two images at twice the fusion's size.
  const Shape expected{.dims = {1, 6, 2 * std::int64_t{h}, 2 * std::int64_t{w}}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("native GMFSS: fixed shape 1×6×{}×{} expected, requested {}", 2 * h, 2 * w,
                              shape_text(shapes)));
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "GMFSS cancelled");
  const GmfssFusedKey key{.height = h, .width = w, .engines = {kGmfssCudaTag, model.sha256}};
  return Artifact{.cache_key = gmfss_pair_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load_gmfss_pair(const Artifact& artifact) {
  const std::optional<GmfssFusedKey> key = gmfss_pair_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "native GMFSS: unreadable artifact key");
  if (key->engines[0] != kGmfssCudaTag)
    return refuse(RefusalCode::FormatUnsupported, "GMFSS: artifact of a retired engine");
  auto manifest = onnx::load_gmfss_pair_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const auto started = std::chrono::steady_clock::now();
  if (key->height != manifest->height || key->width != manifest->width)
    return refuse(RefusalCode::ShapeInvalid, "CUDA GMFSS pair: artifact size inconsistent");
  auto bytes = onnx::read_gmfss_piece(artifact.path.parent_path(), manifest->pieces[0], manifest->digests[0]);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto nets = onnx::gmfss_pair_nets(*bytes);
  if (!nets) return std::unexpected(std::move(nets.error()));
  FusedScratch loading;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                           "CUDA GMFSS pair: loading lane");
      !ok)
    return std::unexpected(std::move(ok.error()));
  auto direct = GmfssPairEngine::load_direct(*bytes, *nets, manifest->height, manifest->width, loading.stream,
                                             gmfss_feature_reuse_, gmflow_fast_, manifest->motion_height,
                                             manifest->motion_width);
  if (!direct) return std::unexpected(std::move(direct.error()));
  if (!(*direct)->fast_refused().empty())
    log(BackendLogLevel::Warn,
        std::format("direct CUDA GMFSS: fast GMFlow refused ({}), ordinary GMFlow instead",
                    (*direct)->fast_refused()));
  const auto ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  log(BackendLogLevel::Info, manifest->motion_height > 0
                                 ? std::format("direct CUDA GMFSS: pair, motion at {}x{}, {:.3f} ms",
                                               manifest->motion_width, manifest->motion_height, ms)
                                 : std::format("direct CUDA GMFSS: pair, {:.3f} ms", ms));
  // The f16 sums of fast GMFlow (sm 8.9 only, nets/gmflow/pair_flow_net.cpp) are said with their measure.
  if (gmflow_fast_ && properties_.major == 8 && properties_.minor == 9)
    log(BackendLogLevel::Info,
        "direct CUDA GMFSS: fast GMFlow, f16 sums at the quarter to gain speed (69.6 dB "
        "against the f32 sums, -10 % on the pair, RTX 4070 Ti)");
  return std::unique_ptr<Engine>(std::move(*direct));
}

std::expected<void, Refusal> CudaBackend::enqueue_gmfss_pair(GmfssPairEngine& engine,
                                                             std::span<const Tensor> inputs,
                                                             std::span<Tensor> outputs) {
  const std::span<const Tensor> reuse = engine.take_right_features();
  if (auto ok = bind(); !ok) return ok;
  std::array<Tensor, 1 + onnx::kGmfssFeatureLevels> reads;
  std::array<Tensor, GmfssPairEngine::kOutputs> writes;
  std::span<const Tensor> ordered = inputs;
  std::span<const Tensor> written = outputs;
  bool aliased = false;
  if (inputs.size() == 1 && !reuse.empty()) {
    reads[0] = inputs.front();
    std::ranges::copy(reuse, reads.begin() + 1);
    ordered = reads;
  }
  if (!reuse.empty() && outputs.size() == writes.size()) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      if (!engine.feature_already_bound(i, outputs[i], reuse)) writes[count++] = outputs[i];
    }
    aliased = count < outputs.size();
    written = std::span(writes).first(count);
  }
  if (auto ok = order_engine(&engine, ordered, written, false); !ok) return ok;
  const Shape shape = inputs.empty() ? Shape{} : inputs[0].shape;
  const char* mode = reuse.empty() ? "CUDA direct" : "CUDA direct, A reused";
  const char* access = aliased ? " without a copy" : "";
  GpuTiming& timing = stage_named("GMFSS pair {}{} {}×{}", mode, access, shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  auto queued = engine.enqueue(stream_, inputs, outputs, reuse);
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn, "GMFSS pair: " + notice);
  return queued;
}

}  // namespace kirari::gpu::cuda
