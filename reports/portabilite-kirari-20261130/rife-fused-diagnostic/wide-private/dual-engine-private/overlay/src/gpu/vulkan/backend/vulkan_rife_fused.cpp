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
struct MixedContract {
  int height,width;
  kernels::RifeFusedPlan plan;
  std::array<std::string_view,6> names,source_sha,run_sha;
};
constexpr std::array<MixedContract,4> kContracts{
  MixedContract{.height=384,.width=640,.plan={.blocks=5,.reduce={8,8,4,2,1}},.names={"rife_v4.25-fusion3-384x640-de0fb71ae50fe082-encode.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc0.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc1.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc2.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc3.onnx","rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc4.onnx"},.source_sha={"8c6bf2e48ddbe7f083c6a7ee7843294cc8740f1b6b364703bdb8a58c09e6f6d0","d659a45e22ba02235d382c01fbc95f07987ed674c6950c9f214cf97d566ffb70","c6ee0be4411524b5cb520883f599b1feb3561d608196f40aa0bb17c6d89b8df5","9eda34d0c196bad7619ca940a924d74bbaf5d257864053d0e5e811b272116f2e","6327baa93333ee5be353c87e32a91d7e43e7718e33f78de8fb3f3c98713a8d6d","6118b4fa1897d671cea4f740abbb8347e6b038177149660dfc90b3da0e161a6f"},.run_sha={"acea278171d115c6f147f3a1155b0a23472eb7d9e0aa4024bc2e8278687110e6","319a3bb21c58d0a8ad3b8bbe5cb41949bb8dd472cd6242dc299a188606c0a5c8","a571c2aa91d32a5ea124f9cb10b33d9ba2b5bb44074184b7f55516cec94aa3fb","9eda34d0c196bad7619ca940a924d74bbaf5d257864053d0e5e811b272116f2e","6327baa93333ee5be353c87e32a91d7e43e7718e33f78de8fb3f3c98713a8d6d","6118b4fa1897d671cea4f740abbb8347e6b038177149660dfc90b3da0e161a6f"}},
  MixedContract{.height=1088,.width=1920,.plan={.blocks=5,.reduce={8,8,4,2,1}},.names={"rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-encode.onnx","rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-bloc0.onnx","rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-bloc1.onnx","rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-bloc2.onnx","rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-bloc3.onnx","rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-bloc4.onnx"},.source_sha={"7014097d86534349ea7204e9da3c5972469058a27a4b4044f8a38d2ee906adaa","3f64f3911f229e3bc56e456e7840700057f9c107da2e2e420bc6371dd4050443","50b7e71ea81b12f8e38de156da3565042645a02c4dfec765c824185f2f8d2107","8781803968bd7c047b8506ca37ec13cf9ea7438ef4f968852203858ed0e18600","8390629579ce769b09c43a20cb6b35f73a42999599fccf18237e92c71b046724","50b6112231c6142e985d45a6813efa3600c8018bad7ede0fb7186fa67ecc6810"},.run_sha={"69fce8de17dd0f370ad10185a3427388c1173d62870350251c04f8bfc7019b50","50ed226c15aff6c7c66a95a5a8e8e67233042525e98465c7264d2fbff86fb034","6718d899883a3ba7ba0ec5330b1de66799e38670d84d479ee9cd465e6d8e2bff","8781803968bd7c047b8506ca37ec13cf9ea7438ef4f968852203858ed0e18600","8390629579ce769b09c43a20cb6b35f73a42999599fccf18237e92c71b046724","50b6112231c6142e985d45a6813efa3600c8018bad7ede0fb7186fa67ecc6810"}},
  MixedContract{.height=1088,.width=1920,.plan={.blocks=4,.reduce={8,4,2,1}},.names={"rife_v4.22_lite-fusion3-1088x1920-8b30b93ef8ab0b3c-encode.onnx","rife_v4.22_lite-fusion3-1088x1920-8b30b93ef8ab0b3c-bloc0.onnx","rife_v4.22_lite-fusion3-1088x1920-8b30b93ef8ab0b3c-bloc1.onnx","rife_v4.22_lite-fusion3-1088x1920-8b30b93ef8ab0b3c-bloc2.onnx","rife_v4.22_lite-fusion3-1088x1920-8b30b93ef8ab0b3c-bloc3.onnx"},.source_sha={"864ea7ddb5359c3f58ef61f538b3aaae33a9721e586227be41490cfb40cdce13","a47dac137ae19b568685ef2412a63f4ffd6799fbb923222293c0beccdca487cb","337fe3ee2cb2b54b5712986324663258ca101b3178fe45decfa5b5b02280f570","3075600478aac53ea29f08838fb4801326a9da5df70c1c2686598a3129633c6e","9378bf9df6b16c9d4360162aea2983376b04c0cb442e75c453d8420c3177f2f9"},.run_sha={"5a169302fc844acf417336fb3535ee982f2cfd5d5e900e6ca568e20984a7e29e","e38b46d72bdd62cbdb4a50f678480f2e911aaa87f5c7bd719d7c56b77f66a75e","3aefce539088433fc7a0605a08bf3bdc21388a5fe8cf5ee028a05470a1de5f2c","3075600478aac53ea29f08838fb4801326a9da5df70c1c2686598a3129633c6e","9378bf9df6b16c9d4360162aea2983376b04c0cb442e75c453d8420c3177f2f9"}},
  MixedContract{.height=384,.width=640,.plan={.blocks=4,.reduce={8,4,2,1}},.names={"rife_v4.22_lite-fusion3-384x640-8b30b93ef8ab0b3c-encode.onnx","rife_v4.22_lite-fusion3-384x640-8b30b93ef8ab0b3c-bloc0.onnx","rife_v4.22_lite-fusion3-384x640-8b30b93ef8ab0b3c-bloc1.onnx","rife_v4.22_lite-fusion3-384x640-8b30b93ef8ab0b3c-bloc2.onnx","rife_v4.22_lite-fusion3-384x640-8b30b93ef8ab0b3c-bloc3.onnx"},.source_sha={"259e83faeffe18555ddbb522e3efe68a4d95410bce5da3e699332a5b421ac774","babbe5e80a9e7449b95aec92e02920e61a92cf76c0f10f52019d75465d7b3366","e030f248e6ddfd35c9c2acc686284b5e18bb77372b59da0cbc3b3fc1c3b5842f","684f718eb6eb7a80aa898b949d4b644363896f314491371904d2b1db75220d07","62a9170fc1eb59011b997ce791835f004a0323a99f770eb9f584e9883bc8a2c8"},.run_sha={"4a277fc425e89a90f60cd81081a97940c67275df10acb22ec95e8b83b1de86e5","e5b9269b8d122f57424f6460c649b1611f0a961d114bf29b9a11a005ac0affc6","3e4b74a4e26d87dae1d0a806be8efd344b889321426b7f0ec7c022da03633d73","684f718eb6eb7a80aa898b949d4b644363896f314491371904d2b1db75220d07","62a9170fc1eb59011b997ce791835f004a0323a99f770eb9f584e9883bc8a2c8"}}
};
const MixedContract* mixed_contract(int h,int w,const kernels::RifeFusedPlan& plan){
  for(const auto& c:kContracts)if(c.height==h && c.width==w && c.plan==plan)return &c;
  return nullptr;
}

std::expected<ModelSpec,Refusal> mixed_spec(const MixedContract& c,const std::filesystem::path& folder,std::size_t i,bool motion) {
  if(i>=static_cast<std::size_t>(c.plan.blocks)+1U)return refuse(RefusalCode::InputMismatch,"prototype RIFE : morceau inconnu");
  const auto original=folder/core::path_from_utf8(c.names[i]);
  auto source=prepare::sha256_file(original);
  if(!source || *source!=c.source_sha[i])return refuse(RefusalCode::GraphInvalid,"prototype RIFE : source SHA differente");
  auto path=original;
  const bool fp32=i<3 || (motion && i==3);
  if(fp32)path=folder/core::path_from_utf8(core::to_utf8(original.stem())+".fp32.onnx");
  auto digest=prepare::sha256_file(path);
  const std::string_view expected=motion && i==3 ? std::string_view("2eef05fde2efc12c984a396e2ba9b652a822de8f9a691f4c19ffb7249c390c8e") : c.run_sha[i];
  if(!digest || *digest!=expected)return refuse(RefusalCode::GraphInvalid,"prototype RIFE : lift precis non atteste");
  return ModelSpec{.id=core::to_utf8(path.stem()),.onnx_path=path,.sha256=*digest,.precision=fp32?TensorType::F32:TensorType::F16};
}

Shape mixed_shape(const MixedContract& c,std::size_t i){
  if(i==0)return Shape{.dims={1,3,c.height,c.width}};
  const auto x=kernels::rife_fused_x(c.plan,static_cast<int>(i)-1,c.height,c.width);
  return Shape{.dims={1,x.channels,x.height,x.width}};
}

const MixedContract* mixed_manifest(const prepare::RifeFusedManifest& m){
  const auto* c=mixed_contract(m.height,m.width,m.plan);
  if(!c || (m.output!=prepare::RifeFusedOutput::Image && (m.output!=prepare::RifeFusedOutput::Motion || m.height!=1088 || m.width!=1920 || m.plan.blocks!=5)) ||
     m.pieces.size()!=static_cast<std::size_t>(c->plan.blocks)+1U)return nullptr;
  for(std::size_t i=0;i<m.pieces.size();++i)if(m.pieces[i]!=c->names[i])return nullptr;
  return c;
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
  const auto* contract=mixed_manifest(*manifest);
  if(!contract)return refuse(RefusalCode::FeatureUnavailable,"prototype RIFE wide : modele/forme/grille hors contrat");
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
    auto piece=mixed_spec(*contract,folder,i,manifest->output==prepare::RifeFusedOutput::Motion);
    if(!piece)return std::unexpected(piece.error());
    const Shape input=mixed_shape(*contract,i);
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
  const auto* contract=mixed_contract(key->height,key->width,key->plan);
  if(!contract || (key->motion && (key->height!=1088 || key->width!=1920 || key->plan.blocks!=5)) || key->warp!=kernels::RifeWarp::Bilinear)
    return refuse(RefusalCode::FeatureUnavailable,"prototype RIFE : cle mixte hors contrat");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for(std::size_t i=0;i<key->artifacts.size();++i) {
    const auto& path=key->artifacts[i];
    auto spec=mixed_spec(*contract,artifact.path.parent_path(),i,key->motion);if(!spec)return std::unexpected(spec.error());
    const auto shape=mixed_shape(*contract,i);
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
          "RIFE fusionné chargé : {}×{}, {} blocs, sortie {} [RIFE_VK_MIXED_DUAL_PRIVATE_V1]", key->width, key->height, key->plan.blocks,
          key->motion ? "flot et masque"
                      : (key->warp == kernels::RifeWarp::CatmullRom ? "image (warp Catmull-Rom)" : "image")));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
