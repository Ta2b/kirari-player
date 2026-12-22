// Fused TemporalFix in the CUDA backend (kernels/spec/tfix_fused.h): "building" a ".tfixfused" manifest
// returns an artifact without building anything; "loading" reads the weights of the pieces it names (the
// encoder, or the three blocks and the confidence head) back into the native kernels. A refusal here sends
// the stage to Vulkan (chain_temporal.cpp).
#include "gpu/nvidia/backend.h"

#include <cstdint>
#include <format>
#include <utility>

#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_engine.h"
#include "onnx/model_source.h"
#include "onnx/onnx_split.h"
#include "onnx/rife_native.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::cuda {
namespace {

// The layers of the pieces the manifest names, checked by their fingerprint, packed for TfixNativeNet: the
// encoder alone (cut before its Resize), or the blocks and the head, the other places empty.
std::expected<std::vector<RifeNativePiece>, Refusal> native_pieces(const std::filesystem::path& path,
                                                                   const onnx::TfixFusedManifest& manifest) {
  const bool window = manifest.role == onnx::TfixRole::Window;
  std::vector<RifeNativePiece> pieces(2 + kernels::kTfixLevels);
  for (std::size_t i = 0; i < manifest.pieces.size(); ++i) {
    const std::filesystem::path onnx = path.parent_path() / core::path_from_utf8(manifest.pieces[i]);
    auto sha = core::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    if (i < manifest.digests.size() && *sha != manifest.digests[i])
      return refuse(RefusalCode::ModelUnreadable,
                    std::format("native TemporalFix: {} changed", manifest.pieces[i]));
    auto bytes = onnx::read_onnx_bytes(onnx);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    int in = kernels::kTfixImage;
    int out = kernels::kTfixTraits;
    if (window) {
      const auto b = static_cast<int>(i);
      in = b < kernels::kTfixLevels ? kernels::tfix_block_x(b, 16, 16).channels : kernels::kTfixConf;
      out = b < kernels::kTfixLevels ? kernels::kTfixY : 1;
    } else {
      // The encoder without its Resize: the native kernels enlarge it themselves.
      const onnx::TfixSplit split;
      const onnx::SplitTensor from{.name = split.encode_input,
                                   .dims = {1, kernels::kTfixImage, manifest.height, manifest.width}};
      const onnx::SplitTensor to{.name = split.encode_last};
      auto cut = onnx::extract_subgraph(*bytes, std::span(&from, 1), std::span(&to, 1), "encode_native");
      if (!cut) return std::unexpected(std::move(cut.error()));
      bytes = std::move(*cut);
    }
    auto layers = onnx::rife_native_layers(*bytes);
    if (!layers) return std::unexpected(std::move(layers.error()));
    if (auto ok = onnx::conv_chain_check(*layers, in, out); !ok)
      return std::unexpected(std::move(ok.error()));
    RifeNativePiece& piece = pieces[window ? i + 1 : 0];
    for (onnx::RifeNativeLayer& layer : *layers) {
      piece.push_back(RifeNativeConv{.transposed = layer.transposed,
                                     .cin = layer.cin,
                                     .cout = layer.cout,
                                     .stride = layer.stride,
                                     .weights = std::move(layer.weights),
                                     .bias = std::move(layer.bias),
                                     .slope = std::move(layer.slope),
                                     .scale = std::move(layer.scale)});
    }
  }
  return pieces;
}

}  // namespace

std::expected<Artifact, Refusal> CudaBackend::build_tfix_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                               Progress& progress) {
  auto manifest = onnx::load_tfix_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const std::int64_t scale = manifest->half ? 2 : 1;
  // The stage asks for the shape of a work image.
  const Shape expected{.dims = {1, kernels::kTfixImage, h * scale, w * scale}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused TemporalFix: fixed shape 1×3×{}×{} expected, requested {}", h * scale,
                              w * scale, shape_text(shapes)));
  }
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "fused TemporalFix cancelled");
  // The weights are read back from the manifest at load time.
  const bool window = manifest->role == onnx::TfixRole::Window;
  const TfixFusedKey key{.window = window,
                         .height = h,
                         .width = w,
                         .half = manifest->half,
                         .engines = {std::string(kTfixCudaTag)},
                         .hwc8 = window};
  Artifact artifact{.cache_key = tfix_fused_artifact_key(key), .path = model.onnx_path};
  // Every convolution sums in f16, a precision given up for speed, with precision asked for too (its f32
  // form is only the bench trial KIRARI_AB_TFIX_SUMS, never run on a card): announced, neither the loss nor
  // the gain measured yet (docs/temporalfix.md).
  if (tfix_sums_ == ConvSums::kF16) {
    auto pieces = native_pieces(model.onnx_path, *manifest);
    if (!pieces) return std::unexpected(std::move(pieces.error()));
    std::uint32_t layers = 0;
    for (const RifeNativePiece& piece : *pieces) layers += static_cast<std::uint32_t>(piece.size());
    artifact.reduced = {.layers = layers};
  }
  return artifact;
}

std::expected<std::unique_ptr<Engine>, Refusal> CudaBackend::load_tfix_fused(const Artifact& artifact) {
  const std::optional<TfixFusedKey> key = tfix_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "fused TemporalFix: unreadable artifact key");
  if (key->engines.size() != 1 || key->engines[0] != kTfixCudaTag)
    return refuse(RefusalCode::FormatUnsupported, "fused TemporalFix: artifact of a retired engine");
  auto manifest = onnx::load_tfix_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  auto parts = native_pieces(artifact.path, *manifest);
  if (!parts) return std::unexpected(std::move(parts.error()));
  if (!key->window) {
    auto engine = TfixEncoderEngine::load_direct(*key, *parts, arena(), tfix_sums_);
    if (!engine) return std::unexpected(std::move(engine.error()));
    log(BackendLogLevel::Info,
        std::format("direct CUDA TemporalFix: encoder {}×{}", key->width, key->height));
    return std::unique_ptr<Engine>(std::move(*engine));
  }
  auto engine = TfixWindowEngine::load_direct(*key, *parts, arena(), tfix_sums_);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("direct CUDA TemporalFix: window {}×{}{}{}{}", key->width, key->height,
                  key->half ? ", half size" : "", (*engine)->layout_note(),
                  tfix_sums_ == ConvSums::kF16     ? ""
                  : tfix_sums_ == ConvSums::kMixed ? ", mixed sums"
                                                   : ", f32 sums"));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> CudaBackend::enqueue_tfix_fused(Engine& engine, std::span<const Tensor> inputs,
                                                             std::span<Tensor> outputs) {
  if (auto ok = bind(); !ok) return ok;
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) return ok;
  auto* window = dynamic_cast<TfixWindowEngine*>(&engine);
  const Shape shape = inputs.empty() ? Shape{} : inputs[0].shape;
  GpuTiming& timing = stage_named("fused TemporalFix {} {}×{}", window != nullptr ? "window" : "encoder",
                                  shape.dims[3], shape.dims[2]);
  role(Role::Upscale).begin(stream_);
  timing.begin(stream_);
  std::expected<void, Refusal> queued;
  if (window != nullptr) {
    queued = window->enqueue(stream_, zone, inputs, outputs);
  } else {
    queued = dynamic_cast<TfixEncoderEngine&>(engine).enqueue(stream_, zone, inputs, outputs);
  }
  timing.end(stream_);
  role(Role::Upscale).end(stream_);
  if (window != nullptr) {
    if (std::string notice = window->take_notice(); !notice.empty())
      log(BackendLogLevel::Warn, std::format("fused TemporalFix: {}", notice));
  }
  return queued;
}

}  // namespace kirari::gpu::cuda
