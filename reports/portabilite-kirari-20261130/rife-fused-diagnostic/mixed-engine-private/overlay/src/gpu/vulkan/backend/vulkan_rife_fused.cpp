// RIFE fusionné dans le backend Vulkan (kernels/spec/rife_fused.h) : « construire » un manifeste « .rifefused
// » construit chacun des morceaux qu'il nomme en artefact .ajpvk, à sa forme fixe ; « charger » les charge et
// les relie par les noyaux de colle (rife_fused_engine.h). Tout refus ici fait reprendre la chaîne sur le
// RIFE entier (chain_setup.cpp) : l'ONNX d'origine n'est jamais touché.
#include <format>
#include <fstream>
#include <iterator>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/rife_fused_engine.h"
#include "gpu/vulkan/backend/vulkan_backend.h"
#include "gpu/vulkan/compute/refuse.h"
#include "prepare/rife_split.h"
#include "prepare/sha256.h"

namespace kirari::gpu::vk {
namespace {
constexpr kernels::RifeFusedPlan kMixedPlan{.blocks=5,.reduce={8,8,4,2,1}};
constexpr std::array<std::string_view,6> kNames{"rife_v4.25-fusion3-384x640-de0fb71ae50fe082-encode.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc0.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc1.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc2.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc3.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc4.onnx"};
constexpr std::array<std::string_view,6> kSourceSha{"8c6bf2e48ddbe7f083c6a7ee7843294cc8740f1b6b364703bdb8a58c09e6f6d0","d659a45e22ba02235d382c01fbc95f07987ed674c6950c9f214cf97d566ffb70","c6ee0be4411524b5cb520883f599b1feb3561d608196f40aa0bb17c6d89b8df5","9eda34d0c196bad7619ca940a924d74bbaf5d257864053d0e5e811b272116f2e","6327baa93333ee5be353c87e32a91d7e43e7718e33f78de8fb3f3c98713a8d6d","6118b4fa1897d671cea4f740abbb8347e6b038177149660dfc90b3da0e161a6f"};
constexpr std::array<std::string_view,6> kRunSha{"acea278171d115c6f147f3a1155b0a23472eb7d9e0aa4024bc2e8278687110e6","319a3bb21c58d0a8ad3b8bbe5cb41949bb8dd472cd6242dc299a188606c0a5c8","a571c2aa91d32a5ea124f9cb10b33d9ba2b5bb44074184b7f55516cec94aa3fb","9eda34d0c196bad7619ca940a924d74bbaf5d257864053d0e5e811b272116f2e","6327baa93333ee5be353c87e32a91d7e43e7718e33f78de8fb3f3c98713a8d6d","6118b4fa1897d671cea4f740abbb8347e6b038177149660dfc90b3da0e161a6f"};

std::expected<ModelSpec,Refusal> mixed_spec(const std::filesystem::path& folder,std::size_t i) {
  if(i>=kNames.size()) return refuse(RefusalCode::InputMismatch,"prototype RIFE : morceau inconnu");
  const auto original=folder/core::path_from_utf8(kNames[i]);
  auto source=prepare::sha256_file(original);
  if(!source || *source!=kSourceSha[i])return refuse(RefusalCode::GraphInvalid,"prototype RIFE : source SHA differente");
  auto path=original;
  if(i<3)path=folder/core::path_from_utf8(core::to_utf8(original.stem())+".fp32.onnx");
  auto digest=prepare::sha256_file(path);
  if(!digest || *digest!=kRunSha[i])return refuse(RefusalCode::GraphInvalid,"prototype RIFE : lift precis non atteste");
  return ModelSpec{.id=core::to_utf8(path.stem()),.onnx_path=path,.sha256=*digest,
                    .precision=i<3?TensorType::F32:TensorType::F16};
}

Shape mixed_shape(std::size_t i) {
  if(i==0)return Shape{.dims={1,3,384,640}};
  const auto x=kernels::rife_fused_x(kMixedPlan,static_cast<int>(i)-1,384,640);
  return Shape{.dims={1,x.channels,x.height,x.width}};
}

bool mixed_manifest(const prepare::RifeFusedManifest& m) {
  if(m.height!=384 || m.width!=640 || m.plan!=kMixedPlan || m.output!=prepare::RifeFusedOutput::Image || m.pieces.size()!=kNames.size())return false;
  for(std::size_t i=0;i<kNames.size();++i)if(m.pieces[i]!=kNames[i])return false;
  return true;
}
}  // namespace

std::expected<Artifact, Refusal> VulkanBackend::build_rife_fused(const ModelSpec& model,
                                                                 const ShapeSet& shapes, Progress& progress) {
  std::ifstream file(model.onnx_path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("RIFE fusionné : {} illisible", core::to_utf8(model.onnx_path)));
  auto manifest = prepare::parse_manifest(text);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if(!mixed_manifest(*manifest))return refuse(RefusalCode::FeatureUnavailable,"prototype RIFE : seul 4.25 384x640 image bilineaire");
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("RIFE fusionné : forme fixe 1×11×{}×{} attendue", h, w));
  }
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const std::size_t count = manifest->pieces.size();
  RifeFusedKey key{.height = h,
                   .width = w,
                   .motion = manifest->output == prepare::RifeFusedOutput::Motion,
                   .warp = manifest->output == prepare::RifeFusedOutput::ImageCubic
                               ? kernels::RifeWarp::CatmullRom
                               : kernels::RifeWarp::Bilinear,
                   .plan = manifest->plan};
  for (std::size_t i = 0; i < count; ++i) {
    auto piece=mixed_spec(folder,i);
    if(!piece)return std::unexpected(piece.error());
    const Shape input=mixed_shape(i);
    Progress part{.report =
                      [&progress, i, count](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(count),
                                        std::format("RIFE fusionné {}/{} : {}", i + 1, count, stage));
                      },
                  .stop = progress.stop};
    auto built = build(*piece, ShapeSet{.min = input, .opt = input, .max = input}, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.artifacts.push_back(core::to_utf8(built->path));
  }
  return Artifact{.cache_key = rife_fused_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_rife_fused(const Artifact& artifact) {
  const std::optional<RifeFusedKey> key = rife_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : clé d'artefact illisible");
  if(key->height!=384 || key->width!=640 || key->plan!=kMixedPlan || key->motion || key->warp!=kernels::RifeWarp::Bilinear)
    return refuse(RefusalCode::FeatureUnavailable,"prototype RIFE : cle mixte hors contrat");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for(std::size_t i=0;i<key->artifacts.size();++i) {
    const auto& path=key->artifacts[i];
    auto spec=mixed_spec(artifact.path.parent_path(),i);if(!spec)return std::unexpected(spec.error());
    const auto shape=mixed_shape(i);
    if(core::path_from_utf8(path)!=artifact_path(*spec,ShapeSet{.min=shape,.opt=shape,.max=shape}))
      return refuse(RefusalCode::GraphInvalid,"prototype RIFE : cle de piece mixte differente");
    auto loaded = load(Artifact{.cache_key = {}, .path = core::path_from_utf8(path)});
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    auto* piece = dynamic_cast<VulkanEngine*>(loaded->get());
    if (piece == nullptr)
      return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : morceau d'un autre moteur");
    pieces.emplace_back(piece);
    [[maybe_unused]] auto* released = loaded->release();  // le morceau appartient désormais à pieces
  }
  auto engine = RifeFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces));
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format(
          "RIFE fusionné chargé : {}×{}, {} blocs, sortie {} [RIFE_VK_MIXED_PRIVATE_V1]", key->width, key->height, key->plan.blocks,
          key->motion ? "flot et masque"
                      : (key->warp == kernels::RifeWarp::CatmullRom ? "image (warp Catmull-Rom)" : "image")));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
