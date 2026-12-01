#include "gpu/vulkan/backend/shared_models/rife_ncnn.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <utility>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/queue.h"
#include "gpu/vulkan/backend/shared_model_runtime.h"
#include "gpu/vulkan/backend/shared_models/rife_ncnn_runtime.h"
#include "gpu/vulkan/compute/caps.h"
#include "prepare/rife_split.h"
#include "prepare/sha256.h"

namespace kirari::gpu::vk {
namespace {

namespace fs = std::filesystem;
using namespace rife_ncnn;
struct PackageVersion {
  std::string_view directory;
  std::string_view key;
  bool compact;
};

constexpr std::array kVersions{
    PackageVersion{"rife-425-loop", "vk-shared:rife-ncnn425-loop-v1:1088x1920:motion", true},
    PackageVersion{"rife-425", "vk-shared:rife-ncnn425-v1:1088x1920:motion", false}};
static_assert(std::ranges::all_of(kVersions, [](const auto& version) {
  return version.key.starts_with(kSharedVulkanArtifactPrefix);
}));
constexpr std::array kPieceSha = {
    std::string_view{"7014097d86534349ea7204e9da3c5972469058a27a4b4044f8a38d2ee906adaa"},
    std::string_view{"3f64f3911f229e3bc56e456e7840700057f9c107da2e2e420bc6371dd4050443"},
    std::string_view{"50b7e71ea81b12f8e38de156da3565042645a02c4dfec765c824185f2f8d2107"},
    std::string_view{"8781803968bd7c047b8506ca37ec13cf9ea7438ef4f968852203858ed0e18600"},
    std::string_view{"8390629579ce769b09c43a20cb6b35f73a42999599fccf18237e92c71b046724"},
    std::string_view{"50b6112231c6142e985d45a6813efa3600c8018bad7ede0fb7186fa67ecc6810"},
};

struct Asset {
  const char* relative;
  std::string_view digest;
  std::string_view compact_digest{};
};

constexpr Asset kAssets[] = {
#define KIRARI_RIFE_ASSET(file, ...) {file, __VA_ARGS__},
#include "gpu/vulkan/backend/shared_models/rife_ncnn_assets.inc"
#undef KIRARI_RIFE_ASSET
};

std::unexpected<Refusal> rife_refusal(RefusalCode code, std::string message) {
  return std::unexpected(Refusal{code, "RIFE 4.25 NCNN : " + std::move(message)});
}

bool package_present(const fs::path& package) {
  return std::ranges::all_of(kAssets, [&](const Asset& asset) {
    std::error_code error;
    return fs::is_regular_file(package / asset.relative, error);
  });
}

Done verify_package(const fs::path& package, const PackageVersion& version) {
  for (const Asset& asset : kAssets) {
    const auto expected =
        version.compact && !asset.compact_digest.empty() ? asset.compact_digest : asset.digest;
    const auto digest = prepare::sha256_file(package / asset.relative);
    if (!digest || *digest != expected)
      return rife_refusal(RefusalCode::FormatUnsupported,
                          std::string("fichier du paquet absent ou différent : ") + asset.relative);
  }
  return {};
}

Done verify_model(const fs::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto size = file.tellg();
  if (size <= 0 || size > 4096)
    return rife_refusal(RefusalCode::FormatUnsupported, "manifeste de découpage absent ou invalide");
  std::string text(static_cast<std::size_t>(size), '\0');
  file.seekg(0);
  if (!file.read(text.data(), static_cast<std::streamsize>(size)))
    return rife_refusal(RefusalCode::FormatUnsupported, "manifeste de découpage illisible");
  const auto manifest = prepare::parse_manifest(text);
  if (!manifest || manifest->output != prepare::RifeFusedOutput::Motion || manifest->height != kHeight ||
      manifest->width != kWidth || manifest->plan != kPlan || manifest->pieces.size() != kPieceSha.size() ||
      manifest->digests.size() != kPieceSha.size())
    return rife_refusal(RefusalCode::FormatUnsupported,
                        "découpage mouvement différent de la recette qualifiée");
  for (std::size_t i = 0; i < kPieceSha.size(); ++i) {
    if (manifest->digests[i] != kPieceSha[i])
      return rife_refusal(RefusalCode::FormatUnsupported, "empreinte annoncée d’un sous-graphe différente");
    const auto digest =
        prepare::sha256_file_known(path.parent_path() / core::path_from_utf8(manifest->pieces[i]));
    if (!digest || *digest != kPieceSha[i])
      return rife_refusal(RefusalCode::FormatUnsupported,
                          "sous-graphe ONNX différent de la recette qualifiée");
  }
  return {};
}

bool valid(const Tensor& tensor, const Shape& shape) {
  const auto bytes = dense_tensor_bytes(TensorType::F16, shape);
  return tensor.type == TensorType::F16 && tensor.shape == shape && tensor.handle != 0 &&
         tensor.offset <= std::numeric_limits<std::uint64_t>::max() - bytes;
}

bool overlaps(const Tensor& left, const Tensor& right) {
  if (left.handle != right.handle) return false;
  return left.offset < right.offset + dense_tensor_bytes(right.type, right.shape) &&
         right.offset < left.offset + dense_tensor_bytes(left.type, left.shape);
}

class MotionEngine final : public SharedModelEngine {
 public:
  explicit MotionEngine(std::unique_ptr<Device> device) : device_(std::move(device)) {}
  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  void next_times_only() override { hint_ = Reuse::Times; }
  void next_pair_follows() override { hint_ = Reuse::Follows; }

  Done enqueue(BackendQueue& queue, std::span<const Tensor> inputs, std::span<Tensor> outputs) override {
    const Reuse reuse = std::exchange(hint_, Reuse::None);
    if (inputs.size() != 1 || outputs.size() != 2 || !valid(inputs[0], kInput) || !valid(outputs[0], kFlow) ||
        !valid(outputs[1], kMask) || overlaps(inputs[0], outputs[0]) || overlaps(inputs[0], outputs[1]) ||
        overlaps(outputs[0], outputs[1])) {
      device_->invalidate();
      return rife_refusal(RefusalCode::InputMismatch, "paire, flot ou masque FP16 hors contrat");
    }
    const auto result = queue.submit_shared([&](TimelinePoint ready, TimelinePoint done) {
      return device_->submit(inputs[0], {outputs[0], outputs[1]}, reuse,
                             {reinterpret_cast<std::uintptr_t>(ready.semaphore), ready.value},
                             {reinterpret_cast<std::uintptr_t>(done.semaphore), done.value});
    });
    if (!result) device_->invalidate();
    return result;
  }

 private:
  const std::array<std::string, 1> inputs_{"input"};
  const std::array<std::string, 2> outputs_{"flow", "mask"};
  std::unique_ptr<Device> device_;
  Reuse hint_ = Reuse::None;
};

}  // namespace

bool rife_ncnn_artifact_key(std::string_view key) {
  return std::ranges::find(kVersions, key, &PackageVersion::key) != kVersions.end();
}

bool rife_ncnn_package_present(const fs::path& root) {
  return std::ranges::any_of(kVersions,
                             [&](const auto& version) { return package_present(root / version.directory); });
}

std::expected<Artifact, Refusal> build_rife_ncnn(const ModelSpec& model, const ShapeSet& shapes,
                                                 Progress& progress, const fs::path& root) {
  if (progress.stop.stop_requested()) return rife_refusal(RefusalCode::Cancelled, "construction annulée");
  if (!prepare::is_rife_fused_manifest(model.onnx_path) || model.precision != TensorType::F16 ||
      shapes.min != kInput || shapes.opt != kInput || shapes.max != kInput)
    return rife_refusal(RefusalCode::FormatUnsupported, "entrée fixe 1×11×1088×1920 FP16 attendue");
  if (auto model_ok = verify_model(model.onnx_path); !model_ok) return std::unexpected(model_ok.error());
  for (const auto& version : kVersions) {
    if (progress.stop.stop_requested()) return rife_refusal(RefusalCode::Cancelled, "construction annulée");
    const auto package = root / version.directory;
    if (!package_present(package) || !verify_package(package, version)) continue;
    if (progress.stop.stop_requested()) return rife_refusal(RefusalCode::Cancelled, "construction annulée");
    if (progress.report) progress.report(1.0F, "RIFE 4.25 NCNN : paquet vérifié");
    return Artifact{
        .cache_key = std::string(version.key), .path = package / "encode/model.param", .reused = true};
  }
  return rife_refusal(RefusalCode::FormatUnsupported, "aucun paquet RIFE authentifié");
}

std::expected<std::unique_ptr<Engine>, Refusal> load_rife_ncnn(const Artifact& artifact,
                                                               const GpuDevice& render) {
  const auto version = std::ranges::find(kVersions, artifact.cache_key, &PackageVersion::key);
  const auto package = artifact.path.parent_path().parent_path();
  if (version == kVersions.end() || artifact.path.filename() != "model.param" ||
      artifact.path.parent_path().filename() != "encode" || package.filename() != version->directory)
    return rife_refusal(RefusalCode::FormatUnsupported, "clé ou chemin du paquet invalide");
  if (!render.vulkan ||
      !features_from_chain(static_cast<const VkPhysicalDeviceFeatures2*>(render.vulkan->enabled_features))
           .storage_buffer_16bit)
    return rife_refusal(RefusalCode::FormatUnsupported, "stockage Vulkan 16 bits absent");
  if (auto assets = verify_package(package, *version); !assets) return std::unexpected(assets.error());
  auto device = rife_ncnn::open(package, render);
  if (!device) return std::unexpected(device.error());
  return std::make_unique<MotionEngine>(std::move(*device));
}

}  // namespace kirari::gpu::vk
