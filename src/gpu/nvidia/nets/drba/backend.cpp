// DistilDRBA fusionné dans le backend CUDA (kernels/spec/drba_fused.h) : « construire » un manifeste
// « .drbafused » rend un artefact sans rien construire ; « charger » relit les poids des quatre morceaux qu'il
// nomme dans nos noyaux. Un refus ici fait passer la chaîne sur Vulkan (chain_setup.cpp) : l'ONNX d'origine
// n'est jamais touché.
#include <algorithm>
#include <array>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <system_error>

#include "core/utf8_path.h"
#include "gpu/nvidia/nets/drba/engine.h"
#include "gpu/nvidia/tensorrt_backend.h"
#include "prepare/drba_split.h"
#include "prepare/model_source.h"
#include "prepare/rife_native.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::string_view kCudaDirect = "distil-cuda-direct-v1";

std::expected<std::array<RifeNativePiece, 4>, Refusal> direct_recipe(const std::filesystem::path& artifact) {
  constexpr std::array input{3, 58, 109, 109};
  constexpr std::array output{16, 52, 52, 52};
  std::ifstream file(artifact, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  const auto manifest = prepare::parse_drba_manifest(text);
  if (!manifest || manifest->pieces.size() != input.size())
    return refuse(RefusalCode::ShapeInvalid, "DistilDRBA CUDA direct : manifeste invalide");
  std::array<RifeNativePiece, 4> result;
  for (std::size_t i = 0; i < result.size(); ++i) {
    const auto path = artifact.parent_path() / core::path_from_utf8(manifest->pieces[i]);
    auto bytes = prepare::read_onnx_bytes(path);
    if (!bytes) return std::unexpected(std::move(bytes.error()));
    // La structure de chaque morceau (couches, canaux d'entrée et de sortie) suffit : une empreinte des
    // octets cassait dès que la découpe réécrivait le même graphe autrement (mise à jour d'onnx).
    auto layers = prepare::rife_native_layers(*bytes);
    if (!layers || !prepare::rife_native_check(*layers, input[i], output[i]))
      return refuse(RefusalCode::GraphInvalid,
                    std::format("DistilDRBA CUDA direct : couches du morceau {} incompatibles", i));
    for (auto& layer : *layers) {
      result[i].push_back({.transposed = layer.transposed,
                           .cin = layer.cin,
                           .cout = layer.cout,
                           .stride = layer.stride,
                           .weights = std::move(layer.weights),
                           .bias = std::move(layer.bias),
                           .slope = std::move(layer.slope),
                           .scale = std::move(layer.scale)});
    }
  }
  return result;
}

std::expected<Artifact, Refusal> direct_artifact(const ModelSpec& model,
                                                 const prepare::DrbaFusedManifest& manifest,
                                                 const Progress& progress) {
  if (progress.stop.stop_requested()) return refuse(RefusalCode::Cancelled, "DistilDRBA CUDA direct annulé");
  const DrbaFusedKey key{.height = manifest.height,
                         .width = manifest.width,
                         .plan = manifest.plan,
                         .engines = std::vector<std::string>(4, std::string(kCudaDirect))};
  return Artifact{.cache_key = drba_fused_artifact_key(key), .path = model.onnx_path};
}

}  // namespace

std::expected<Artifact, Refusal> TensorRtBackend::build_drba_fused(const ModelSpec& model,
                                                                   const ShapeSet& shapes,
                                                                   Progress& progress) {
  std::ifstream file(model.onnx_path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!file && !file.eof())
    return refuse(RefusalCode::FileUnreadable,
                  std::format("DistilDRBA fusionné : {} illisible", core::to_utf8(model.onnx_path)));
  auto manifest = prepare::parse_drba_manifest(text);
  if (!manifest) return std::unexpected(std::move(manifest.error()));
  const int h = manifest->height;
  const int w = manifest->width;
  const Shape expected{.dims = {1, kernels::kDrbaFusedInputPlanes, h, w}};
  if (!(shapes.min == expected) || !(shapes.opt == expected) || !(shapes.max == expected)) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("DistilDRBA fusionné : forme fixe 1×7×{}×{} (celle du manifeste) attendue, "
                              "demandée {}",
                              h, w, shape_text(shapes)));
  }
  return direct_artifact(model, *manifest, progress);
}

std::expected<std::unique_ptr<Engine>, Refusal> TensorRtBackend::load_drba_fused(const Artifact& artifact) {
  const std::optional<DrbaFusedKey> key = drba_fused_artifact_key_parse(artifact.cache_key);
  if (!key) return refuse(RefusalCode::GraphInvalid, "DistilDRBA fusionné : clé d'artefact illisible");
  if (!std::ranges::all_of(key->engines, [](const auto& e) { return e == kCudaDirect; }))
    return refuse(RefusalCode::FormatUnsupported, "DistilDRBA : artefact d'un moteur retiré");
  auto recipe = direct_recipe(artifact.path);
  if (!recipe) return std::unexpected(std::move(recipe.error()));
  auto engine =
      DrbaFusedEngine::load_cuda(*key, arena(), *recipe, properties_.major == 8 && properties_.minor == 9);
  if (!engine) return std::unexpected(std::move(engine.error()));
  log(BackendLogLevel::Info,
      std::format("DistilDRBA CUDA direct chargé : {}×{}, {}", key->width, key->height,
                  (*engine)->generic() ? "moteur de convolution commun" : "noyaux dédiés au 1920×1088"));
  return std::unique_ptr<Engine>(std::move(*engine));
}

std::expected<void, Refusal> TensorRtBackend::enqueue_drba_fused(DrbaFusedEngine& engine,
                                                                 std::span<const Tensor> inputs,
                                                                 std::span<Tensor> outputs) {
  // Un refus avant la chaîne ne laisse pas l'annonce de cet appel au suivant (C03-05) : la paire suivante
  // réécrit les mêmes tampons pair01 et pair12.
  if (auto ok = bind(); !ok) {
    engine.drop_hint();
    return ok;
  }
  // La chaîne lit les entrées, écrit la sortie, la zone d'activation et son propre contexte.
  const std::shared_ptr<SharedActivations>& zone = arena();
  if (auto ok = order_engine(&engine, inputs, outputs, false); !ok) {
    engine.drop_hint();
    return ok;
  }
  const Shape shape = engine.input_shape();
  GpuTiming& timing = stage_named("moteur DistilDRBA fusionné {}×{}", shape.dims[3], shape.dims[2]);
  role(Role::Interpolation).begin(stream_);
  timing.begin(stream_);
  // Sur pair01, tous les consommateurs du temps peuvent lire le scalaire posé par rife_time.
  // Une entrée ordinaire garde son plan dense. Une autre chaîne qui lirait l'entrée ferait reposer le
  // plan entier (restore_rife_times), ce qui retire également la marque.
  const bool scalar_time =
      !inputs.empty() && std::ranges::find(stale_times_, inputs[0].handle + inputs[0].offset,
                                           &StaleTime::key) != stale_times_.end();
  auto queued = engine.enqueue(stream_, zone, inputs, outputs, scalar_time);
  if (queued) {
    note_rife_reader(inputs[0], true);
    note_rife_reader(inputs[1], true);  // l'entrée 12 ne fournit que des plans RGB au moteur
  }
  timing.end(stream_);
  role(Role::Interpolation).end(stream_);
  if (std::string notice = engine.take_notice(); !notice.empty())
    log(BackendLogLevel::Warn,
        std::format("DistilDRBA fusionné {}×{} : {}", shape.dims[3], shape.dims[2], notice));
  return queued;
}

}  // namespace kirari::gpu::cuda
