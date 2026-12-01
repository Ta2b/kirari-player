// Construction/chargement privés du TemporalFix stock S1/S2/S3 : pas de chemin CUDA modifié.
#include <fstream>
#include <iterator>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/tfix_fused_engine.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kirari_vk_compute_spirv.h"
#include "prepare/derived_files.h"
#include "prepare/sha256.h"

namespace kirari::gpu::vk {
namespace {

struct Manifest {
  prepare::TfixFusedManifest data;
  std::string sha;
  std::vector<ModelSpec> pieces;
  std::vector<std::vector<std::byte>> bytes;
};

std::expected<Manifest, Refusal> authenticated(const std::filesystem::path& path, bool autotune) {
  auto raw = tfix_vk_read(path, 16 * 1024);
  if (!raw) return std::unexpected(raw.error());
  const std::string_view text(reinterpret_cast<const char*>(raw->data()), raw->size());
  auto m = prepare::parse_tfix_manifest(text);
  if (!m) return std::unexpected(m.error());
  if (!tfix_vk_stock_identity(*m, core::to_utf8(path.stem())))
    return refuse(RefusalCode::FeatureUnavailable,
                  "TemporalFix Vulkan privé : seuls S1/S2/S3 stock demi-1080p cohérents sont admis");
  Manifest result{.data = std::move(*m), .sha = prepare::sha256_hex(text)};
  for (std::size_t i = 0; i < result.data.pieces.size(); ++i) {
    const auto p = path.parent_path() / core::path_from_utf8(result.data.pieces[i]);
    auto bytes = tfix_vk_read(p, kTfixVkSourceCap, result.data.sizes[i], result.data.digests[i]);
    if (!bytes) return std::unexpected(bytes.error());
    result.pieces.push_back({.id = tfix_vk_piece_id(core::to_utf8(p.stem()), autotune),
                             .onnx_path = p,
                             .sha256 = result.data.digests[i],
                             .precision = TensorType::F16});
    result.bytes.push_back(std::move(*bytes));
  }
  return result;
}

std::string fused_key(const Manifest& manifest, const DeviceProfile& profile,
                      std::span<const std::string> names) {
  std::vector<std::string> shaders;
  for (const auto name : kTfixVkShaders) {
    prepare::Sha256 hash;
    hash.text(name);
    hash.update(std::as_bytes(spirv::words(name)));
    shaders.push_back(hash.hex());
  }
  return tfix_vk_cache_key(manifest.sha, profile.key, names, shaders);
}

std::expected<net::ArtifactData, Refusal> checked_piece(std::span<const std::byte> raw,
                                                        const ModelSpec& model,
                                                        const DeviceProfile& profile) {
  auto data = net::deserialize(raw);
  if (!data) return std::unexpected(data.error());
  if (data->model_sha256 != model.sha256 || data->model_id != model.id || !data->fp16)
    return refuse(RefusalCode::CacheIo, "TemporalFix Vulkan : contenu du cache morceau différent");
  if (auto checked = net::verify_artifact(*data, profile); !checked) return std::unexpected(checked.error());
  return data;
}

ShapeSet fixed(TfixVkPieceShape s) {
  return {.min = s.in, .opt = s.in, .max = s.in};
}

}  // namespace

bool VulkanBackend::supports_tfix_private() const {
  if (!options_.tfix_private || runtime_ || !context_ || !queue_ || !profile_.target.f16_storage)
    return false;
  const auto& caps = context_->caps();
  if (caps.min_storage_buffer_alignment == 0 || 256 % caps.min_storage_buffer_alignment != 0 ||
      caps.max_storage_buffer_range < kTfixVkLayout.bytes() || caps.max_workgroup_invocations < 128 ||
      caps.max_workgroup_count[0] < 32768)
    return false;
  VkPhysicalDeviceProperties properties{};
  context_->instance_functions().vkGetPhysicalDeviceProperties(context_->physical_device(), &properties);
  if (properties.limits.maxPerStageDescriptorStorageBuffers < 12 ||
      properties.limits.maxDescriptorSetStorageBuffers < 12 || properties.limits.maxPerStageResources < 12 ||
      properties.limits.maxComputeWorkGroupSize[0] < 128)
    return false;
  for (const auto name : kTfixVkShaders)
    if (spirv::words(name).empty()) return false;
  return true;
}

std::expected<Artifact, Refusal> VulkanBackend::build_tfix_private(const ModelSpec& model,
                                                                   const ShapeSet& shapes,
                                                                   Progress& progress) {
  if (!supports_tfix_private())
    return refuse(RefusalCode::FeatureUnavailable,
                  "TemporalFix Vulkan privé désactivé ou capacités insuffisantes");
  const auto expected = tfix_vk_image_shape();
  if (shapes.min != expected || shapes.opt != expected || shapes.max != expected ||
      model.precision != TensorType::F16)
    return refuse(RefusalCode::ShapeInvalid, "TemporalFix Vulkan privé : 1×3×1080×1920 FP16 fixe requis");
  auto manifest = authenticated(model.onnx_path, options_.autotune);
  if (!manifest) return std::unexpected(manifest.error());
  if (model.sha256 != manifest->sha)
    return refuse(RefusalCode::ModelUnreadable, "TemporalFix Vulkan : SHA manifeste externe différent");
  std::vector<std::string> artifacts;
  std::uint64_t left = kTfixVkArtifactSetCap;
  for (std::size_t i = 0; i < manifest->pieces.size(); ++i) {
    const auto n = manifest->pieces.size();
    Progress part{.report =
                      [&progress, i, n](float f, const std::string& stage) {
                        if (progress.report)
                          progress.report((static_cast<float>(i) + f) / static_cast<float>(n), stage);
                      },
                  .stop = progress.stop};
    const auto shape = fixed(tfix_vk_piece_shape(manifest->data.role, i));
    auto artifact =
        build_net_model(manifest->pieces[i], shape, part, std::span<const std::byte>(manifest->bytes[i]));
    if (!artifact) return std::unexpected(artifact.error());
    if (artifact->path != artifact_path(manifest->pieces[i], shape))
      return refuse(RefusalCode::CacheIo, "TemporalFix Vulkan : cache morceau inattendu");
    auto raw = tfix_vk_read(artifact->path, std::min(kTfixVkArtifactCap, left));
    if (!raw) return std::unexpected(raw.error());
    left -= raw->size();
    if (auto checked = checked_piece(*raw, manifest->pieces[i], profile_); !checked)
      return std::unexpected(checked.error());
    artifacts.push_back(core::to_utf8(artifact->path.filename()));
    artifacts.push_back(tfix_vk_sha(*raw));
  }
  return Artifact{.cache_key = fused_key(*manifest, profile_, artifacts), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_tfix_private(const Artifact& artifact) {
  if (!supports_tfix_private())
    return refuse(RefusalCode::FeatureUnavailable,
                  "TemporalFix Vulkan privé désactivé ou capacités insuffisantes");
  auto manifest = authenticated(artifact.path, options_.autotune);
  if (!manifest) return std::unexpected(manifest.error());
  std::vector<std::filesystem::path> paths;
  for (std::size_t i = 0; i < manifest->pieces.size(); ++i)
    paths.push_back(artifact_path(manifest->pieces[i], fixed(tfix_vk_piece_shape(manifest->data.role, i))));
  // Les digests sont ceux des tampons désérialisés, pas un second parcours des chemins.
  std::vector<std::string> identities;
  std::vector<net::ArtifactData> checked;
  std::uint64_t left = kTfixVkArtifactSetCap;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    auto raw = tfix_vk_read(paths[i], std::min(kTfixVkArtifactCap, left));
    if (!raw) return std::unexpected(raw.error());
    left -= raw->size();
    identities.push_back(core::to_utf8(paths[i].filename()));
    identities.push_back(tfix_vk_sha(*raw));
    auto data = checked_piece(*raw, manifest->pieces[i], profile_);
    if (!data) return std::unexpected(data.error());
    checked.push_back(std::move(*data));
  }
  if (artifact.cache_key != fused_key(*manifest, profile_, identities))
    return refuse(RefusalCode::CacheIo,
                  "TemporalFix Vulkan : identité cache, manifeste, profil ou shaders différente");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    const auto& p = paths[i];
    auto loaded = load_net_data(std::move(checked[i]), p, true);
    if (!loaded) return std::unexpected(loaded.error());
    auto* piece = dynamic_cast<VulkanEngine*>(loaded->get());
    if (!piece) return refuse(RefusalCode::GraphInvalid, "TemporalFix Vulkan : morceau non Vulkan");
    pieces.emplace_back(piece);
    static_cast<void>(loaded->release());
  }
  auto engine = TfixFusedVkEngine::create(*this, *pipelines_, manifest->data.role, std::move(pieces));
  if (!engine) return std::unexpected(engine.error());
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
