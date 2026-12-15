// DistilDRBA fusionné dans le backend Vulkan (kernels/spec/drba_fused.h) : « construire » un manifeste
// « .drbafused » construit chacun des quatre morceaux qu'il nomme en artefact .ajpvk, à sa forme fixe ;
// « charger » les charge et les relie par les noyaux de colle (nets/drba/fused_engine.h). Tout refus ici fait
// reprendre la chaîne sur le DistilDRBA entier (chain_setup.cpp) : l'ONNX d'origine n'est jamais touché.
#include "gpu/vulkan/backend/backend.h"

#include <format>
#include <fstream>
#include <iterator>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/drba/fused_engine.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/import.h"
#include "onnx/drba_split.h"
#include "onnx/sha256.h"

namespace kirari::gpu::vk {

std::expected<Artifact, Refusal> VulkanBackend::build_drba_fused(const ModelSpec& model,
                                                                 const ShapeSet& shapes, Progress& progress) {
  std::ifstream file(model.onnx_path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("DistilDRBA fusionné : {} illisible", core::to_utf8(model.onnx_path)));
  auto manifest = onnx::parse_drba_manifest(text);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kDrbaFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("DistilDRBA fusionné : forme fixe 1×7×{}×{} attendue", h, w));
  }
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const std::size_t count = manifest->pieces.size();
  const int t = manifest->plan.tail;
  // Sur une carte à matrices, la colle fait la tête du bloc 2 (drba_fused_glue_conv_matrix.comp) et la
  // projection sa queue (drba_fused_project_matrix.comp) : son morceau va de la sortie de cette tête à
  // l'entrée de la queue, et sa partie fixe n'est pas construite.
  const bool glue_conv =
      profile_.target.matrix_units && rife_fused_finish_matrix_subgroup(profile_.target) != 0;
  DrbaFusedKey key{.height = h, .width = w, .plan = manifest->plan, .glue_conv = glue_conv};
  // L'encodeur, la suite des blocs 0 à 2 (sans les canaux fixes de leur tête), puis les parties fixes de
  // ces têtes (net/head_split.h), dans l'ordre de DrbaFusedKey::artifacts.
  const std::size_t jobs = 2 * count - (glue_conv ? 2 : 1);
  for (std::size_t job = 0; job < jobs; ++job) {
    const std::size_t i = job < count ? job : job - count + 1;
    const bool fixed = job >= count;
    const bool dropped = glue_conv && i == kernels::kDrbaFusedBlocks;
    const std::filesystem::path onnx =
        folder / core::path_from_utf8(manifest->pieces[i]);  // noms en UTF-8 (A04-04)
    auto sha = onnx::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    Shape input{.dims = {3, 3, h / t, w / t}};
    if (i > 0) {
      const kernels::DrbaFusedDims x = kernels::drba_fused_x(manifest->plan, static_cast<int>(i) - 1, h, w);
      input = {.dims = {1, x.channels, x.height, x.width}};
    }
    Progress part{.report =
                      [&progress, job, jobs](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(job) + fraction) / static_cast<float>(jobs),
                                        std::format("DistilDRBA fusionné {}/{} : {}", job + 1, jobs, stage));
                      },
                  .stop = progress.stop};
    auto request = request_for(piece, ShapeSet{.min = input, .opt = input, .max = input});
    if (!request) return std::unexpected(std::move(request.error()));
    // Comme le RIFE fusionné (nets/rife/backend.cpp) : FP16 et sommes en float, porte stricte quel que soit
    // le réglage « Vitesse avant précision ». Sauf le bloc 2 sur une carte à matrices, sommé en float16 comme
    // la queue du DistilDRBA natif CUDA (nets/drba/tail.cuh) : ses Conv en c96_wino_f16, 26-27 µs au lieu de
    // 32-33, la fenêtre 0,998 → 0,930 ms (RTX 4070 Ti, 1080p, banc [.drba_fused_banc]) pour 0,02 dB de moins
    // contre l'interpréteur float (62,22 → 62,20 dB à tau 0,5). Sans matrices, rien à gagner (3,26 ms en
    // porte stricte, 3,24 la queue permise).
    const bool tail16 = profile_.target.matrix_units && !options_.drba_tail_strict;
    request->strict = !(tail16 && i == kernels::kDrbaFusedBlocks && !fixed);
    // Les têtes des blocs 1 et 2 lisent X_k en Nhwc16, écrit ainsi par leur colle (drba_fused_glue.comp,
    // XHWC) : sans la copie de 109 canaux que l'abaissement ajoutait (net/build.cpp).
    request->nhwc_input = i >= 2;
    if (dropped) {
      request->head_dropped = true;
    } else if (i > 0) {
      request->head_channels = kernels::kDrbaFusedFixedChannels;
      request->head_fixed = fixed;
    }
    // Le dernier bloc ne calcule que le flot et le masque, que la fin lit (D8) : 20 canaux sur 52. Avec les
    // matrices, sa ConvTranspose est la projection, par phases comme le CUDA (nets/drba/tail.cuh) : sur la
    // grille de 120 × 68 du 1080p, la Conv 3 × 3 de 80 sorties qui la remplaçait ne lançait que 64 groupes.
    if (dropped) {
      request->tail_dropped = true;
      request->nhwc_output = true;
    } else if (i == kernels::kDrbaFusedBlocks && !fixed) {
      request->output_channels = kernels::kDrbaFusedReadChannels;
    }
    auto built = build_request(piece, *request, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.artifacts.push_back(core::to_utf8(built->path));
  }
  return Artifact{.cache_key = drba_fused_artifact_key(key), .path = model.onnx_path};
}

namespace {

// La tête et la queue du bloc 2, lues dans son ONNX, que nomme le manifeste.
std::expected<std::pair<net::ConvHead, net::ConvTail>, Refusal> last_block_ends(
    const std::filesystem::path& manifest_path) {
  std::ifstream file(manifest_path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  auto manifest = onnx::parse_drba_manifest(text);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  if (manifest->pieces.size() != kernels::kDrbaFusedBlocks + 1)
    return refuse(RefusalCode::InputMismatch, "DistilDRBA fusionné : manifeste sans quatre morceaux");
  auto graph =
      lower::load_onnx_file(manifest_path.parent_path() / core::path_from_utf8(manifest->pieces.back()));
  if (!graph) return std::unexpected(std::move(graph.error()));
  auto head = net::read_head(*graph);
  if (!head) return std::unexpected(std::move(head.error()));
  auto tail = net::read_tail(*graph, kernels::kDrbaFusedReadChannels);
  if (!tail) return std::unexpected(std::move(tail.error()));
  return std::pair{std::move(*head), std::move(*tail)};
}

}  // namespace

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_drba_fused(const Artifact& artifact) {
  const std::optional<DrbaFusedKey> key = drba_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "DistilDRBA fusionné : clé d'artefact illisible");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (const std::string& path : key->artifacts) {
    auto loaded = load(Artifact{.cache_key = {}, .path = core::path_from_utf8(path)});
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    auto* piece = dynamic_cast<VulkanEngine*>(loaded->get());
    if (piece == nullptr)
      return refuse(RefusalCode::GraphInvalid, "DistilDRBA fusionné : morceau d'un autre moteur");
    pieces.emplace_back(piece);
    [[maybe_unused]] auto* released = loaded->release();  // le morceau appartient désormais à pieces
  }
  std::optional<net::ConvHead> head;
  std::optional<net::ConvTail> tail;
  if (key->glue_conv) {
    auto read = last_block_ends(artifact.path);
    if (!read) return std::unexpected(std::move(read.error()));
    head = std::move(read->first);
    tail = std::move(read->second);
  }
  auto engine = DrbaFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces), head, tail,
                                        rife_fused_finish_matrix_subgroup(profile_.target));
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("DistilDRBA fusionné chargé : {}×{}, réduction {}{}", key->width, key->height,
                  key->plan.tail, key->glue_conv ? ", tête et queue du bloc 2 par matrices" : ""));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
