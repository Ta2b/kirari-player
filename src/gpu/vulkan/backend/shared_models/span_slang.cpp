#include "gpu/vulkan/backend/shared_models/span_slang.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/queue.h"
#include "gpu/vulkan/backend/shared_model_runtime.h"
#include "gpu/vulkan/compute/recording.h"
#include "prepare/sha256.h"

namespace kirari::gpu::vk {
namespace {

namespace fs = std::filesystem;
constexpr Shape kInput{{1, 3, 1080, 1920}};
constexpr Shape kOutput{{1, 3, 2160, 3840}};
constexpr std::uint32_t kWidth = 960;
constexpr std::uint32_t kHeight = 540;
constexpr VkDeviceSize kFeatureBytes = VkDeviceSize{kWidth} * kHeight * 64 * 2;
constexpr std::string_view kKeyPrefix = "vk-shared:span-slang:";
constexpr std::string_view kPackageName = "span-balanced.ajpspan";

enum class Op : std::uint8_t { Stem, C1, C2, Gate, GateCat, Pixel };
enum class View : std::uint8_t { S0, K1, X0, X1, T1, T2, Input, Rgb, None };

struct Asset {
  std::string_view path;
  std::size_t offset;
  std::size_t bytes;
};

struct Call {
  Op op;
  unsigned block, first, end;
  View dst;
  std::array<View, 5> src;
};

#include "span_slang_assets.inc"

constexpr std::array<std::string_view, 5> kShaderNames{
    "span_slang_stem", "span_slang_relu", "span_slang_gate", "span_slang_gate_cat", "span_slang_pixel"};
static_assert(kCalls.size() == 126 && kAssets.size() == 72);
static_assert(kAssets.back().offset + kAssets.back().bytes == kPackageBytes);
constexpr std::size_t kMaxRecordings = 4;
constexpr std::size_t kScratchCount = static_cast<std::size_t>(View::Input);

std::string artifact_key() {
  return std::string(kKeyPrefix) + "1:" + std::string(kPackageDigest);
}

std::expected<std::vector<std::byte>, Refusal> read_package(const fs::path& path) {
  std::error_code error;
  if (fs::file_size(path, error) != kPackageBytes || error)
    return refuse(RefusalCode::CacheIo, "Paquet Slang SPAN absent ou incomplet");
  std::vector<std::byte> bytes(kPackageBytes);
  std::ifstream input(path, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())) ||
      input.peek() != std::char_traits<char>::eof() || input.bad())
    return refuse(RefusalCode::CacheIo, "Lecture incomplète du paquet Slang SPAN");
  prepare::Sha256 sha;
  sha.update(bytes);
  if (sha.hex() != kPackageDigest)
    return refuse(RefusalCode::HashMismatch, "Empreinte invalide du paquet Slang SPAN");
  return bytes;
}

bool shape_supported(const ModelSpec& model, const ShapeSet& shapes) {
  return model.sha256 == kModelDigest && model.precision == TensorType::F16 && shapes.min == kInput &&
         shapes.opt == kInput && shapes.max == kInput;
}

std::expected<BufferView, Refusal> tensor_view(const Tensor& tensor, const Shape& expected,
                                               const DeviceCaps& caps) {
  const auto bytes = dense_tensor_bytes(TensorType::F16, expected);
  if (tensor.handle == 0 || tensor.type != TensorType::F16 || tensor.shape != expected ||
      tensor.offset > std::numeric_limits<VkDeviceSize>::max() - bytes ||
      (caps.min_storage_buffer_alignment > 1 && tensor.offset % caps.min_storage_buffer_alignment != 0))
    return refuse(RefusalCode::ShapeInvalid, "SPAN Slang attend un tenseur NCHW FP16 dense et aligné");
  return BufferView{.buffer = detail::to_buffer(tensor.handle), .offset = tensor.offset, .size = bytes};
}

bool same_view(const BufferView& a, const BufferView& b) {
  return a.buffer == b.buffer && a.offset == b.offset && a.size == b.size;
}

class SpanSlangEngine final : public SharedModelEngine {
 public:
  static std::expected<std::unique_ptr<Engine>, Refusal> create(VkContext& context, MemoryAllocator& memory,
                                                                std::span<const std::byte> package) {
    auto engine = std::unique_ptr<SpanSlangEngine>(new SpanSlangEngine(context, memory));
    if (auto ok = engine->initialize(package); !ok) return std::unexpected(ok.error());
    return std::unique_ptr<Engine>(std::move(engine));
  }

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }

  Done enqueue(BackendQueue& queue, std::span<const Tensor> inputs, std::span<Tensor> outputs) override {
    if (inputs.size() != 1 || outputs.size() != 1)
      return refuse(RefusalCode::ShapeInvalid, "SPAN Slang attend une entrée et une sortie");
    auto in = tensor_view(inputs[0], kInput, context_.caps());
    if (!in) return std::unexpected(in.error());
    auto out = tensor_view(outputs[0], kOutput, context_.caps());
    if (!out) return std::unexpected(out.error());
    if (in->buffer == out->buffer && in->offset < out->offset + out->size &&
        out->offset < in->offset + in->size)
      return refuse(RefusalCode::ShapeInvalid, "Les vues d'entrée et de sortie SPAN se recouvrent");

    // Les caches d'enregistrement suivent aussi les destructions de tampon, car le pilote peut
    // réutiliser un handle. Les enregistrements libérés attendent uniquement à la retraite.
    retire_destroyed();
    auto found = std::ranges::find_if(recordings_, [&](const Cached& item) {
      return same_view(item.in, *in) && same_view(item.out, *out);
    });
    if (found != recordings_.end()) {
      std::rotate(found, found + 1, recordings_.end());
    } else {
      auto commands = record(*in, *out);
      if (!commands) return std::unexpected(commands.error());
      if (recordings_.size() == kMaxRecordings) {
        retired_.retire(std::move(recordings_.front().commands));
        recordings_.erase(recordings_.begin());
      }
      recordings_.push_back({*in, *out, std::move(*commands)});
    }
    // Même VkContext et même file que le lecteur. Les accès aux vues et aux six tampons de travail
    // entrent dans le suivi ordinaire des dépendances de BackendQueue.
    return queue.submit(*recordings_.back().commands);
  }

 private:
  SpanSlangEngine(VkContext& context, MemoryAllocator& memory) : context_(context), memory_(memory) {}

  Done initialize(std::span<const std::byte> package) {
    auto pipelines = PipelineCache::create(context_);
    if (!pipelines) return std::unexpected(pipelines.error());
    pipeline_cache_ = std::move(*pipelines);
    for (std::size_t i = 0; i < kShaderNames.size(); ++i) {
      const auto& asset = kAssets[i];
      shaders_[i].resize(asset.bytes / sizeof(std::uint32_t));
      std::memcpy(shaders_[i].data(), package.data() + asset.offset, asset.bytes);
      auto pipeline = pipeline_cache_->get({.shader = kShaderNames[i],
                                            .buffers = i == 2 || i == 3 ? 8u : 5u,
                                            .push_bytes = i == 4 ? 32u : 20u,
                                            .spirv = shaders_[i]});
      if (!pipeline) return std::unexpected(pipeline.error());
      pipelines_[i] = *pipeline;
    }
    scratch_.reserve(kScratchCount);
    recordings_.reserve(kMaxRecordings);
    for (std::size_t i = 0; i < kScratchCount; ++i) {
      auto buffer = Buffer::create(context_, memory_, kFeatureBytes, MemoryUse::Device);
      if (!buffer) return std::unexpected(buffer.error());
      scratch_.push_back(std::move(*buffer));
    }
    return upload_weights(package);
  }

  Done upload_weights(std::span<const std::byte> package) {
    constexpr std::string_view directory = "weights/";
    const auto alignment = std::max<VkDeviceSize>(4, context_.caps().min_storage_buffer_alignment);
    std::vector<std::byte> bytes;
    for (const auto& asset : std::span(kAssets).subspan(kShaderNames.size())) {
      const auto offset = ((bytes.size() + alignment - 1) / alignment) * alignment;
      bytes.resize(static_cast<std::size_t>(offset));
      const auto source = package.subspan(asset.offset, asset.bytes);
      bytes.insert(bytes.end(), source.begin(), source.end());
      weights_.emplace(asset.path.substr(directory.size()),
                       BufferView{.offset = offset, .size = asset.bytes});
    }
    auto buffer = Buffer::create(context_, memory_, bytes.size(), MemoryUse::Device);
    if (!buffer) return std::unexpected(buffer.error());
    if (auto ok = upload(context_, memory_, *buffer, 0, bytes); !ok) return ok;
    for (auto& [_, view] : weights_) view.buffer = buffer->handle();
    weight_buffer_.emplace(std::move(*buffer));
    return {};
  }

  std::expected<std::unique_ptr<Recording>, Refusal> record(BufferView in, BufferView out) {
    auto recorder = Recorder::begin(context_, memory_, {.sets = 128, .buffers = 1024});
    if (!recorder) return std::unexpected(recorder.error());
    for (const auto& call : kCalls) {
      if (auto ok = dispatch(*recorder, call, in, out); !ok) return std::unexpected(ok.error());
    }
    auto commands = recorder->finish();
    if (!commands) return std::unexpected(commands.error());
    if ((*commands)->dispatches() != kCalls.size() || (*commands)->barriers() + 1 != kCalls.size())
      return refuse(RefusalCode::FormatVersion, "Ordre des dispatchs ou barrières de SPAN Slang invalide");
    return commands;
  }

  Done dispatch(Recorder& recorder, const Call& call, BufferView in, BufferView out) const {
    const auto buf = [&](View id) {
      if (id == View::Input) return in;
      if (id == View::Rgb) return out;
      return scratch_[static_cast<std::size_t>(id)].view();
    };
    const auto weight = [&](std::string_view name) { return weights_.find(name)->second; };
    const auto mask = weight("mask.u32");
    const auto dst = buf(call.dst);
    const auto& src = call.src;
    const auto pair_y = (call.end - (call.first & ~1u) + 1) / 2;
    const std::array<std::uint32_t, 5> push{kWidth, kHeight, call.first, call.end, 0};
    const auto push_bytes = std::as_bytes(std::span(push));
    switch (call.op) {
      case Op::Stem: {
        const std::array bindings{in, dst, weight("stem.u32"), weight("stem.f32"), mask};
        return recorder.dispatch(*pipelines_[0], bindings, {}, push_bytes,
                                 {kWidth, call.end - call.first, 1});
      }
      case Op::C1:
      case Op::C2: {
        const auto key = std::string(call.op == Op::C1 ? "c1-" : "c2-") + std::to_string(call.block);
        const std::array bindings{buf(src[0]), dst, weight(key + ".u32"), weight(key + ".f32"), mask};
        return recorder.dispatch(*pipelines_[1], bindings, {}, push_bytes, {kWidth, pair_y, 1});
      }
      case Op::Gate: {
        const auto layer = std::to_string(call.block);
        const auto c3 = "c3-" + layer, att = "attention-" + layer;
        const std::array bindings{buf(src[0]), dst,         weight(c3 + ".u32"),  weight(c3 + ".f32"),
                                  mask,        buf(src[1]), weight(att + ".u32"), weight(att + ".f32")};
        return recorder.dispatch(*pipelines_[2], bindings, {}, push_bytes, {kWidth, pair_y, 1});
      }
      case Op::GateCat: {
        const std::array bindings{buf(src[0]),
                                  buf(src[1]),
                                  dst,
                                  buf(src[3]),
                                  buf(src[4]),
                                  weight("gate-cat.f16"),
                                  weight("gate-cat.f32"),
                                  mask};
        return recorder.dispatch(*pipelines_[3], bindings, {}, push_bytes, {kWidth, pair_y, 1});
      }
      case Op::Pixel: {
        const std::array bindings{buf(src[0]), dst, weight("pixel.u32"), weight("pixel.f32"), mask};
        const std::array<std::uint32_t, 8> tail{kWidth, kHeight, 0, kHeight, 0, 4 * kWidth, 4 * kHeight, 0};
        return recorder.dispatch(*pipelines_[4], bindings, {}, std::as_bytes(std::span(tail)),
                                 {kWidth, kHeight, 1});
      }
    }
    return refuse(RefusalCode::FormatVersion, "Dispatch SPAN Slang inconnu");
  }

  void retire_destroyed() {
    retired_.collect();
    const auto& log = context_.destroyed();
    if (log.mark() == destroyed_mark_) return;
    gone_.clear();
    const auto read = log.since(destroyed_mark_, gone_);
    destroyed_mark_ = read.mark;
    std::erase_if(recordings_, [&](Cached& item) {
      const bool gone = !read.complete || std::ranges::contains(gone_, handle_word(item.in.buffer)) ||
                        std::ranges::contains(gone_, handle_word(item.out.buffer));
      if (gone) retired_.retire(std::move(item.commands));
      return gone;
    });
  }

  struct Cached {
    BufferView in, out;
    std::unique_ptr<Recording> commands;
  };

  VkContext& context_;
  MemoryAllocator& memory_;
  std::array<std::vector<std::uint32_t>, 5> shaders_;
  std::unique_ptr<PipelineCache> pipeline_cache_;
  std::array<const Pipeline*, 5> pipelines_{};
  const std::array<std::string, 1> inputs_{"input"}, outputs_{"output"};
  std::vector<Buffer> scratch_;
  std::optional<Buffer> weight_buffer_;
  std::map<std::string_view, BufferView, std::less<>> weights_;
  std::uint64_t destroyed_mark_ = 0;
  std::vector<std::uint64_t> gone_;
  std::vector<Cached> recordings_;
  RetiredRecordings retired_;
};

}  // namespace

bool span_slang_artifact_key(std::string_view key) {
  return key.starts_with(kKeyPrefix);
}

bool span_slang_device_supported(const VkContext& context) {
  const auto& caps = context.caps();
  return caps.enabled.storage_buffer_16bit && caps.max_storage_buffer_range >= kFeatureBytes &&
         caps.max_workgroup_invocations >= 64 && caps.max_workgroup_count[0] >= kWidth &&
         caps.max_workgroup_count[1] >= kHeight && caps.max_push_constants >= 32;
}

std::expected<Artifact, Refusal> build_span_slang(const ModelSpec& model, const ShapeSet& shapes,
                                                  Progress& progress, const fs::path& package_root,
                                                  const fs::path& cache_root) {
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "Construction de SPAN annulée");
  if (std::endian::native != std::endian::little || !shape_supported(model, shapes) || package_root.empty() ||
      cache_root.empty())
    return refuse(RefusalCode::FormatUnsupported, "Profil SPAN Balanced Slang indisponible");
  auto package = read_package(package_root / kPackageName);
  if (!package) return refuse(RefusalCode::FormatUnsupported, package.error().detail);
  auto model_hash = prepare::sha256_file_known(model.onnx_path);
  if (!model_hash || *model_hash != kModelDigest)
    return refuse(RefusalCode::FormatUnsupported, "Modèle ONNX différent de SPAN Balanced authentifié");
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "Construction de SPAN annulée");
  Artifact artifact{
      .cache_key = artifact_key(),
      .path = cache_root / (std::string("span-balanced-v1-") + std::string(kPackageDigest) + ".ajpspan")};
  artifact.reused = read_package(artifact.path).has_value();
  if (!artifact.reused) {
    if (auto ok = net::write_file(artifact.path, *package); !ok)
      return refuse(RefusalCode::FormatUnsupported, ok.error().detail);
  }
  return artifact;
}

std::expected<std::unique_ptr<Engine>, Refusal> load_span_slang(const Artifact& artifact, VkContext& context,
                                                                MemoryAllocator& memory, PipelineCache&) {
  if (artifact.cache_key != artifact_key())
    return refuse(RefusalCode::FormatVersion, "Version de cache Slang SPAN inconnue");
  if (!span_slang_device_supported(context))
    return refuse(RefusalCode::FormatUnsupported, "Périphérique incompatible avec le profil Slang SPAN");
  auto package = read_package(artifact.path);
  if (!package) return std::unexpected(package.error());
  // Les SPIR-V restent dans le moteur jusqu'à la destruction de son cache de pipelines.
  return SpanSlangEngine::create(context, memory, *package);
}

}  // namespace kirari::gpu::vk
