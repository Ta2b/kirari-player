// TemporalFix fusionné dans le backend Vulkan (kernels/spec/tfix_fused.h) : « construire » un manifeste
// « .tfixfused » construit chacun des morceaux qu'il nomme en artefact .ajpvk, à sa forme fixe ; « charger »
// les charge et les relie par les noyaux de colle (nets/tfix/fused_engine.h). Tout refus ici fait reprendre
// l'étage sur le graphe à cache de l'encodeur (chain_temporal.cpp) : l'ONNX d'origine n'est jamais touché.
#include "gpu/vulkan/backend/backend.h"

#include <format>
#include <fstream>
#include <iterator>

#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/tfix/fused_engine.h"
#include "gpu/vulkan/compute/refuse.h"
#include "onnx/sha256.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk {

std::expected<Artifact, Refusal> VulkanBackend::build_tfix_fused(const ModelSpec& model,
                                                                 const ShapeSet& shapes, Progress& progress) {
  std::ifstream file(model.onnx_path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("TemporalFix fusionné : {} illisible", core::to_utf8(model.onnx_path)));
  auto manifest = onnx::parse_tfix_manifest(text);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const std::int64_t scale = manifest->half ? 2 : 1;
  // L'étage demande la forme d'une image de travail.
  const Shape expected{.dims = {1, kernels::kTfixImage, h * scale, w * scale}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("TemporalFix fusionné : forme fixe 1×3×{}×{} attendue", h * scale, w * scale));
  const bool window = manifest->role == onnx::TfixRole::Window;
  TfixFusedKey key{.window = window, .height = h, .width = w, .half = manifest->half, .artifacts = {}};
  const std::filesystem::path folder = model.onnx_path.parent_path();
  const std::size_t count = manifest->pieces.size();
  for (std::size_t i = 0; i < count; ++i) {
    const std::filesystem::path onnx = folder / core::path_from_utf8(manifest->pieces[i]);
    auto sha = onnx::sha256_file_known(onnx);
    if (!sha) return std::unexpected(std::move(sha.error()));
    const ModelSpec piece{
        .id = core::to_utf8(onnx.stem()), .onnx_path = onnx, .sha256 = *sha, .precision = TensorType::F16};
    const TfixPieceDims dims = tfix_piece_dims(window, static_cast<int>(i), h, w);
    const Shape input{.dims = dims.input};
    Progress part{.report =
                      [&progress, i, count](float fraction, const std::string& stage) {
                        if (!progress.report) return;
                        progress.report((static_cast<float>(i) + fraction) / static_cast<float>(count),
                                        std::format("TemporalFix fusionné {}/{} : {}", i + 1, count, stage));
                      },
                  .stop = progress.stop};
    auto request = request_for(piece, ShapeSet{.min = input, .opt = input, .max = input});
    if (!request) return std::unexpected(std::move(request.error()));
    // Porte stricte quel que soit le réglage « Vitesse avant précision », comme RIFE et DRBA : TemporalFix
    // précède SPAN, qui agrandit une dérive (Q10).
    request->strict = true;
    // Les blocs et la tête de la fenêtre lisent leur entrée en Nhwc16 là où la construction le décide (avec
    // matrices), écrite ainsi par tfix_fused_first, _glue et _conf au lieu d'être recopiée.
    request->nhwc_input = window;
    auto built = build_request(piece, *request, part);
    if (!built) return std::unexpected(std::move(built.error()));
    key.artifacts.push_back(core::to_utf8(built->path));
  }
  return Artifact{.cache_key = tfix_fused_artifact_key(key), .path = model.onnx_path};
}

std::expected<std::unique_ptr<Engine>, Refusal> VulkanBackend::load_tfix_fused(const Artifact& artifact) {
  const std::optional<TfixFusedKey> key = tfix_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "TemporalFix fusionné : clé d'artefact illisible");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for (const std::string& path : key->artifacts) {
    auto loaded = load(Artifact{.cache_key = {}, .path = core::path_from_utf8(path)});
    if (!loaded) return std::unexpected(std::move(loaded.error()));
    auto* piece = dynamic_cast<VulkanEngine*>(loaded->get());
    if (piece == nullptr)
      return refuse(RefusalCode::GraphInvalid, "TemporalFix fusionné : morceau d'un autre moteur");
    pieces.emplace_back(piece);
    [[maybe_unused]] auto* released = loaded->release();  // le morceau appartient désormais à pieces
  }
  auto engine = TfixFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces));
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("TemporalFix fusionné chargé : {}, réseau {}×{}{}", key->window ? "fenêtre" : "encodeur",
                  key->width, key->height, key->half ? ", demi-taille" : ""));
  return std::unique_ptr<Engine>(std::move(*engine));
}

}  // namespace kirari::gpu::vk
