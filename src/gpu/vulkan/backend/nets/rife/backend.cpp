// RIFE fusionné dans le backend Vulkan (kernels/spec/rife_fused.h) : « construire » un manifeste « .rifefused
// » construit chacun des morceaux qu'il nomme en artefact .ajpvk, à sa forme fixe ; « charger » les charge et
// les relie par les noyaux de colle (nets/rife/fused_engine.h). Tout refus ici fait reprendre la chaîne sur
// le RIFE entier (chain_setup.cpp) : l'ONNX d'origine n'est jamais touché.
#include "gpu/vulkan/backend/backend.h"

#include <format>
#include <fstream>
#include <iterator>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/import.h"
#include "onnx/rife_split.h"
#include "onnx/sha256.h"

namespace kirari::gpu::vk {
namespace {

std::expected<onnx::RifeFusedManifest, Refusal> read_manifest(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("RIFE fusionné : {} illisible", core::to_utf8(path)));
  return onnx::parse_manifest(text);
}

}  // namespace

std::expected<Artifact, Refusal> VulkanBackend::build_rife_fused(const ModelSpec& model,
                                                                 const ShapeSet& shapes, Progress& progress) {
  auto manifest = read_manifest(model.onnx_path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("RIFE fusionné : forme fixe 1×11×{}×{} attendue", h, w));
  }
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const std::size_t count = manifest->pieces.size();
  RifeFusedKey key{
      .height = h,
      .width = w,
      .motion = manifest->output == onnx::RifeFusedOutput::Motion,
      .warp = manifest->output == onnx::RifeFusedOutput::ImageCubic ? kernels::RifeWarp::CatmullRom
                                                                    : kernels::RifeWarp::Bilinear,
      .plan = manifest->plan,
      // La fin calcule la ConvTranspose finale : par matrices sur les cartes qui en ont
      // (rife_fused_finish_matrix_subgroup), en FMA sans matrices (−0,23 ms) ; en FMA, elle
      // perdait avec matrices (RTX 4070 Ti : +0,13 ms), d'où la ConvTranspose gardée alors dans
      // le dernier morceau quand les sous-groupes ne vont pas.
      .fused_tail = !profile_.target.matrix_units || rife_fused_finish_matrix_subgroup(profile_.target) != 0};
  // Avec la fin par matrices, la ConvTranspose finale des autres blocs se fait aussi par phases et matrices
  // (rife_fused_project_matrix), en un dispatch au lieu des quatre Conv par phase de leur morceau.
  key.matrix_blocks = profile_.target.matrix_units && rife_fused_finish_matrix_subgroup(profile_.target) != 0;
  for (std::size_t i = 0; i < count; ++i) {
    const std::filesystem::path onnx =
        folder / core::path_from_utf8(manifest->pieces[i]);  // noms en UTF-8 (A04-04)
    auto sha = onnx::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    Shape input{.dims = {1, 3, h, w}};  // l'encodeur, une image à la fois (fusion3)
    if (i > 0) {
      const kernels::FusedDims x = kernels::rife_fused_x(manifest->plan, static_cast<int>(i) - 1, h, w);
      input = {.dims = {1, x.channels, x.height, x.width}};
    }
    auto request = request_for(piece, ShapeSet{.min = input, .opt = input, .max = input});
    if (!request) return std::unexpected(std::move(request.error()));
    // Tenseurs FP16 et porte stricte, quel que soit le réglage « Vitesse avant précision » : seules se
    // mesurent les variantes à sommes en float et coopmat_acc16 (sommes float16), que la porte de bout en
    // bout rend à sa tuile en float si elle perd (tune/gate.h).
    request->strict = true;
    // Les blocs lisent X_k en Nhwc16, écrit ainsi par les colles (rife_fused_entry et _glue, XHWC).
    request->nhwc_input = i > 0;
    request->head_dropped =
        i > 0 && rife_glue_conv_block(manifest->plan, static_cast<int>(i) - 1, key.matrix_blocks);
    if (i == count - 1 && key.fused_tail) {
      request->tail_dropped = true;  // la ConvTranspose finale, calculée par la fin
      // F lu par la fin par matrices en Nhwc16 : quatre lectures de 16 octets par point au lieu de 32 de 2
      // octets sur des plans.
      request->nhwc_output =
          profile_.target.matrix_units && rife_fused_finish_matrix_subgroup(profile_.target) != 0;
    } else if (i == count - 1) {
      request->output_channels = kRifeLastYChannels;
    } else if (i > 0 && key.matrix_blocks) {
      request->tail_dropped = true;  // la ConvTranspose finale, faite par phases à part
      request->nhwc_output = true;
    } else if (i > 0) {
      request->output_phase_group = kRifeYPhaseGroup;  // Y rangé comme le lit la colle
    }
    Progress part{.report =
                      [&progress, i, count](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(count),
                                        std::format("RIFE fusionné {}/{} : {}", i + 1, count, stage));
                      },
                  .stop = progress.stop};
    auto built = build_request(piece, *request, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.artifacts.push_back(core::to_utf8(built->path));
  }
  return Artifact{.cache_key = rife_fused_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_rife_fused(const Artifact& artifact) {
  const std::optional<RifeFusedKey> key = rife_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : clé d'artefact illisible");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (const std::string& path : key->artifacts) {
    auto loaded = load(Artifact{.cache_key = {}, .path = core::path_from_utf8(path)});
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    auto* piece = dynamic_cast<VulkanEngine*>(loaded->get());
    if (piece == nullptr)
      return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : morceau d'un autre moteur");
    pieces.emplace_back(piece);
    [[maybe_unused]] auto* released = loaded->release();  // le morceau appartient désormais à pieces
  }
  // Les têtes que la colle calcule et la queue que calcule la fin, lues dans l'ONNX de leur bloc (le
  // manifeste de l'artefact).
  auto manifest = read_manifest(artifact.path);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (manifest->pieces.size() != key->artifacts.size())
    return refuse(RefusalCode::InputMismatch, "RIFE fusionné : manifeste et artefact différents");
  const auto block_graph = [&](int k) {
    return lower::load_onnx_file(artifact.path.parent_path() /
                                 core::path_from_utf8(manifest->pieces[static_cast<std::size_t>(k) + 1]));
  };
  std::vector<net::ConvHead> heads;
  std::optional<net::ConvTail> tail;
  std::vector<net::ConvTail> block_tails;
  for (int k = 0; k < key->plan.blocks; ++k) {
    const bool last = k == key->plan.blocks - 1;
    const bool reads_tail = last ? key->fused_tail : key->matrix_blocks;
    const bool head = rife_glue_conv_block(key->plan, k, key->matrix_blocks);
    if (!head && !reads_tail) continue;
    auto graph = block_graph(k);
    if (!graph) return std::unexpected(std::move(graph.error()));
    if (head) {
      auto read = net::read_head(*graph);
      if (!read) return std::unexpected(std::move(read.error()));
      heads.push_back(std::move(*read));
    }
    if (reads_tail) {
      auto read = net::read_tail(*graph, last ? kRifeLastYChannels : kernels::kFusedOutChannels);
      if (!read) return std::unexpected(std::move(read.error()));
      if (last)
        tail = std::move(*read);
      else
        block_tails.push_back(std::move(*read));
    }
  }
  const std::uint32_t matrix_subgroup =
      profile_.target.matrix_units ? rife_fused_finish_matrix_subgroup(profile_.target) : 0;
  if (key->matrix_blocks && matrix_subgroup == 0)
    return refuse(RefusalCode::GraphInvalid, "RIFE fusionné : queues des blocs sans la fin par matrices");
  auto engine = RifeFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces), heads,
                                        tail, matrix_subgroup, block_tails);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format(
          "RIFE fusionné chargé : {}×{}, {} blocs, sortie {}", key->width, key->height, key->plan.blocks,
          key->motion ? "flot et masque"
                      : (key->warp == kernels::RifeWarp::CatmullRom ? "image (warp Catmull-Rom)" : "image")));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
