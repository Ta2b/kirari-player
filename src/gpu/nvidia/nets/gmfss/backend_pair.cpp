// GMFSS's pair in the CUDA backend (onnx/gmfss_pair_split.h, docs/cuda-kernels.md): "building" a ".gmfsspair"
// manifest returns an artifact without building anything; "loading" reads GMFlow, the FeatureNet and the
// MetricNet of the whole pair it names back into our kernels. A refusal here sends GMFSS to Vulkan. Its input
// comes from two RGB images by rife_input's kernel, without its constant planes.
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
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/tensor_access.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pair_native.h"
#include "onnx/gmfss_pair_split.h"

namespace kirari::gpu::cuda {
namespace {

constexpr char kGmfssCudaTag[] = "cuda-fixe-v1";

}  // namespace

std::expected<void, Refusal> CudaBackend::gmfss_frames(const Tensor& a, const Tensor& b,
                                                       const Tensor& frames) {
  if (!fp16_planes(a, 3) || !fp16_planes(b, 3) || a.shape.dims != b.shape.dims) {
    return refuse(RefusalCode::ShapeInvalid, "gmfss_frames: two RGB FP16 frames of the same size expected");
  }
  if (!fp16_planes(frames, kernels::kGmfssFramePlanes) ||
      !kernels::rife_fits(width_of(a), height_of(a), width_of(frames), height_of(frames))) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("gmfss_frames: FP16 tensor 1×{}×h×w, multiples of 64 at least equal to "
                              "the frame {}x{}, expected",
                              kernels::kGmfssFramePlanes, width_of(a), height_of(a)));
  }
  const kernels::RifeGeometry g =
      kernels::rife_window(width_of(a), height_of(a), width_of(frames), height_of(frames));
  if (auto ok = bind(); !ok) return ok;
  const RifeInputParams params{.a = tensor_address(a),
                               .b = tensor_address(b),
                               .width = g.width,
                               .height = g.height,
                               .padded_width = g.padded_width,
                               .padded_height = g.padded_height,
                               .left = g.left,
                               .top = g.top,
                               .black = 0.0F,  // the chain ingests in limited range: black is 0
                               .input = tensor_address(frames),
                               .planes = kernels::kGmfssFramePlanes,
                               .replicate = true};
  if (auto ok = order({a.handle, b.handle}, {frames.handle}); !ok) return ok;
  GpuTiming& timing = stage("GMFSS input");
  timing.begin(stream_);
  auto launched = cuda_check(launch_rife_input(params, stream_), "rife_input<<<>>> (GMFSS)");
  timing.end(stream_);
  return launched;
}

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
  // Read once for GMFlow, the FeatureNet and the MetricNet: twelve thousand nodes, millions of weights.
  const auto model = lower::onnx::read_onnx(*bytes);
  if (!model) return refuse(RefusalCode::ModelUnreadable, model.error().detail);
  const onnx::OnnxView pair(*model);
  auto nets = onnx::gmfss_pair_nets(pair);
  if (!nets) return std::unexpected(std::move(nets.error()));
  FusedScratch loading;
  if (auto ok = cuda_check(cudaStreamCreateWithFlags(&loading.stream, cudaStreamNonBlocking),
                           "CUDA GMFSS pair: loading lane");
      !ok)
    return std::unexpected(std::move(ok.error()));
  auto direct = GmfssPairEngine::load_direct(pair, *nets, manifest->height, manifest->width, loading.stream);
  if (!direct) return std::unexpected(std::move(direct.error()));
  const auto ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  log(BackendLogLevel::Info, std::format("direct CUDA GMFSS: pair, {:.3f} ms", ms));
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
  if (auto ok = order_engine(&engine, ordered, written); !ok) return ok;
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
