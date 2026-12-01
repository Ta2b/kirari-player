// Construction/chargement privés du TemporalFix S1 stock : pas de chemin CUDA modifié.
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
};

std::expected<Manifest, Refusal> authenticated(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) return refuse(RefusalCode::FileUnreadable, "TemporalFix Vulkan : manifeste illisible");
  std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  auto m = prepare::parse_tfix_manifest(text);
  if (!m) return std::unexpected(m.error());
  if (!tfix_vk_stock(*m))
    return refuse(RefusalCode::FeatureUnavailable,
                  "TemporalFix Vulkan privé : seuls S1 stock et demi-1080p sont admis");
  Manifest result{.data = std::move(*m), .sha = prepare::sha256_hex(text)};
  for (std::size_t i = 0; i < result.data.pieces.size(); ++i) {
    const auto p = path.parent_path() / core::path_from_utf8(result.data.pieces[i]);
    if (!prepare::file_has_size(p, result.data.sizes[i]))
      return refuse(RefusalCode::ModelUnreadable, "TemporalFix Vulkan : taille de morceau différente");
    auto sha = prepare::sha256_file(p);  // hachage entier : pas le cache mtime/taille pour cette porte
    if (!sha) return std::unexpected(sha.error());
    if (*sha != result.data.digests[i])
      return refuse(RefusalCode::ModelUnreadable, "TemporalFix Vulkan : empreinte de morceau différente");
    result.pieces.push_back(
        {.id = core::to_utf8(p.stem()), .onnx_path = p, .sha256 = *sha, .precision = TensorType::F16});
  }
  return result;
}

std::string fused_key(const Manifest& manifest, const DeviceProfile& profile,
                      std::span<const std::filesystem::path> artifacts) {
  std::vector<std::string> names, shaders;
  for (const auto& p : artifacts) names.push_back(core::to_utf8(p.filename()));
  for (const auto name : kTfixVkShaders) {
    prepare::Sha256 hash;
    hash.text(name);
    hash.update(std::as_bytes(spirv::words(name)));
    shaders.push_back(hash.hex());
  }
  return tfix_vk_cache_key(manifest.sha, profile.key, names, shaders);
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
  auto manifest = authenticated(model.onnx_path);
  if (!manifest) return std::unexpected(manifest.error());
  if (model.sha256 != manifest->sha)
    return refuse(RefusalCode::ModelUnreadable, "TemporalFix Vulkan : SHA manifeste externe différent");
  std::vector<std::filesystem::path> artifacts;
  for (std::size_t i = 0; i < manifest->pieces.size(); ++i) {
    const auto n = manifest->pieces.size();
    Progress part{.report =
                      [&progress, i, n](float f, const std::string& stage) {
                        if (progress.report)
                          progress.report((static_cast<float>(i) + f) / static_cast<float>(n), stage);
                      },
                  .stop = progress.stop};
    const auto shape = fixed(tfix_vk_piece_shape(manifest->data.role, i));
    auto artifact = build(manifest->pieces[i], shape, part);
    if (!artifact) return std::unexpected(artifact.error());
    if (artifact->path != artifact_path(manifest->pieces[i], shape))
      return refuse(RefusalCode::CacheIo, "TemporalFix Vulkan : cache morceau inattendu");
    artifacts.push_back(artifact->path);
  }
  return Artifact{.cache_key = fused_key(*manifest, profile_, artifacts), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_tfix_private(const Artifact& artifact) {
  if (!supports_tfix_private())
    return refuse(RefusalCode::FeatureUnavailable,
                  "TemporalFix Vulkan privé désactivé ou capacités insuffisantes");
  auto manifest = authenticated(artifact.path);
  if (!manifest) return std::unexpected(manifest.error());
  std::vector<std::filesystem::path> paths;
  for (std::size_t i = 0; i < manifest->pieces.size(); ++i)
    paths.push_back(artifact_path(manifest->pieces[i], fixed(tfix_vk_piece_shape(manifest->data.role, i))));
  if (artifact.cache_key != fused_key(*manifest, profile_, paths))
    return refuse(RefusalCode::CacheIo,
                  "TemporalFix Vulkan : identité cache, manifeste, profil ou shaders différente");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    const auto& p = paths[i];
    auto raw = net::read_file(p);
    if (!raw) return std::unexpected(raw.error());
    auto data = net::deserialize(*raw);
    if (!data) return std::unexpected(data.error());
    if (data->model_sha256 != manifest->pieces[i].sha256 || data->model_id != manifest->pieces[i].id ||
        !data->fp16)
      return refuse(RefusalCode::CacheIo, "TemporalFix Vulkan : contenu du cache morceau différent");
    if (auto checked = net::check_artifact(*data, profile_); !checked)
      return std::unexpected(checked.error());
    {
      const std::scoped_lock lock(checked_mutex_);
      checked_ = Checked{.path = p, .data = std::move(*data)};
    }
    auto loaded = load(Artifact{.path = p});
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
