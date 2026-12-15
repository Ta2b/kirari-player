#include "gpu/vulkan/backend/net/build.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <fstream>
#include <numeric>
#include <set>
#include <string_view>
#include <system_error>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/hoist.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "kernels/spec/rife.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/ops.h"
#include "lower/passes.h"
#include "lower/shape.h"

namespace kirari::gpu::vk::net {
namespace {

// Sans matrices, les phases d'une ConvTranspose sur une entrée d'au moins 128 × 128 pixels : 4 Conv directes
// 2 × 2 font 2,25 fois moins de produits que la Conv 3 × 3 unique, que Winograd prend. Sur une petite entrée,
// leurs dispatches et la copie des phases coûtent plus (RIFE 4.25 en 1080p, --vk-no-matrix, RTX 4070 Ti :
// bloc 4, 272 × 480, 2,16 ms en une Conv contre 1,42 en phases ; bloc 0, 34 × 60, 0,40 contre
// 0,71).
constexpr std::int64_t kPhasesMinPixelsWithoutMatrices = std::int64_t{128} * 128;
constexpr std::int64_t kInputNhwcMinChannelsWithoutMatrices = 64;  // copie Nhwc16 d'une entrée, sans matrices

// --- Passes propres à RIFE ---

// Le RIFE entier en FP16 n'est pas assez fidèle sur les plans difficiles. Les sorties de la forme
// RIFE (image ou mouvement) gardent le contrat FP16 du lecteur, mais le calcul est promu avant toute
// passe : aucun poids × beta ne doit être réarrondi à la demi-précision avant le calcul en float.
bool rife_full_precision(const lower::Graph& graph, const std::string& model_id, bool fp16) {
  if (!fp16 || !model_id.starts_with("rife_") || model_id.contains("_fp8") || graph.inputs.size() != 1 ||
      graph.outputs.empty())
    return false;
  const lower::Tensor& input = graph.tensors[graph.inputs.front()];
  return input.type == lower::DataType::F16 && input.dims.size() == 4 &&
         kernels::is_rife_input_planes(input.dims[1]) &&
         std::ranges::all_of(graph.outputs, [&](lower::TensorId id) {
           return graph.tensors[id].type == lower::DataType::F16;
         });
}

void promote_rife(lower::Graph& graph) {
  for (lower::Tensor& t : graph.tensors) {
    if (t.type == lower::DataType::F16) t.type = lower::DataType::F32;
    if (t.value.type == lower::DataType::F16) t.value.type = lower::DataType::F32;
  }
  for (lower::Node& node : graph.nodes) {
    if (auto* cast = std::get_if<lower::CastAttrs>(&node.attrs); cast && cast->to == lower::DataType::F16)
      cast->to = lower::DataType::F32;
  }
}

// Seulement après les passes float : convertir aux frontières du moteur, jamais entre deux couches.
// Le nom et le type des interfaces restent ceux de l'ONNX que le lecteur a reçu.
void restore_rife_interface(lower::Graph& graph) {
  for (const lower::TensorId id : graph.inputs) {
    const lower::Tensor original = graph.tensors[id];
    const std::string name = original.name + "/rife32";
    const lower::TensorId inner =
        lower::add_tensor(graph, lower::Tensor{.name = name,
                                               .kind = lower::TensorKind::Activation,
                                               .type = lower::DataType::F32,
                                               .dims = original.dims,
                                               .known = original.known,
                                               .layout = original.layout});
    graph.tensors[id].type = lower::DataType::F16;
    lower::replace_uses(graph, id, inner);
    graph.nodes.insert(graph.nodes.begin(), lower::Node{.name = name,
                                                        .op = lower::OpKind::Cast,
                                                        .attrs = lower::CastAttrs{.to = lower::DataType::F32},
                                                        .inputs = {id},
                                                        .outputs = {inner}});
  }
  for (const lower::TensorId id : graph.outputs) {
    const lower::Tensor original = graph.tensors[id];
    const std::string name = original.name + "/rife32";
    const lower::TensorId inner =
        lower::add_tensor(graph, lower::Tensor{.name = name,
                                               .kind = lower::TensorKind::Activation,
                                               .type = lower::DataType::F32,
                                               .dims = original.dims,
                                               .known = original.known,
                                               .layout = original.layout});
    graph.tensors[id].type = lower::DataType::F16;
    lower::replace_uses(graph, id, inner);
    for (lower::Node& node : graph.nodes) std::ranges::replace(node.outputs, id, inner);
    graph.nodes.push_back(lower::Node{.name = name,
                                      .op = lower::OpKind::Cast,
                                      .attrs = lower::CastAttrs{.to = lower::DataType::F16},
                                      .inputs = {inner},
                                      .outputs = {id}});
  }
}

// ArtCNN (tools/upscale/wrap_luma_rgb.py) : interfaces FP16, calcul en FP32 dans le fichier (le réseau
// d'Artoriuz est en FP32). Le moteur le calcule en FP16 : en FP32, ni float16 ni matrices coopératives,
// 18,8 ms par 3 × 3 en 1080p sur une RTX 4070 Ti.
bool artcnn_half(const lower::Graph& graph, const std::string& model_id, bool fp16) {
  const auto half = [&](lower::TensorId id) { return graph.tensors[id].type == lower::DataType::F16; };
  return fp16 && model_id.contains("ArtCNN") && !graph.inputs.empty() &&
         std::ranges::all_of(graph.inputs, half) && std::ranges::all_of(graph.outputs, half);
}

// Les activations et les poids des Conv en float16, les Cast vers le float retournés vers le float16 (ils
// deviennent des Cast identiques, que fold_float_casts retire) ; les autres constantes (échelles du Resize,
// bornes du Clip, poids de la luma) gardent leur type, que les noyaux lisent tel quel.
void demote_to_half(lower::Graph& graph) {
  std::vector<bool> weight(graph.tensors.size(), false);
  for (const lower::Node& node : graph.nodes) {
    if (node.op != lower::OpKind::Conv) continue;
    for (const lower::TensorId id : node.inputs)
      if (id != lower::kNoTensor && graph.tensors[id].kind == lower::TensorKind::Constant) weight[id] = true;
  }
  for (lower::TensorId id = 0; id < graph.tensors.size(); ++id) {
    lower::Tensor& t = graph.tensors[id];
    if (t.type != lower::DataType::F32 || (t.kind != lower::TensorKind::Activation && !weight[id])) continue;
    t.type = lower::DataType::F16;
    if (weight[id]) t.value.type = lower::DataType::F16;
  }
  for (lower::Node& node : graph.nodes) {
    if (auto* cast = std::get_if<lower::CastAttrs>(&node.attrs); cast && cast->to == lower::DataType::F32)
      cast->to = lower::DataType::F16;
  }
}

// Chaque sortie du graphe vient d'un nœud : une entrée ou une constante rendue telle quelle
// n'a pas de noyau.
std::expected<void, Refusal> check_interface(const lower::Graph& graph) {
  const std::vector<std::size_t> producer = lower::producers(graph);
  for (const lower::TensorId id : graph.outputs) {
    if (producer[id] == lower::kNoNode) {
      return refuse(RefusalCode::GraphInvalid,
                    std::format("sortie {} : aucun nœud ne la calcule", graph.tensors[id].name));
    }
  }
  if (graph.nodes.empty()) return refuse(RefusalCode::GraphInvalid, "graphe sans nœud");
  return {};
}

}  // namespace

// --- Préparation du graphe ---

std::expected<void, Refusal> engine_passes(lower::Graph& graph, const std::string& model_id, bool fp16,
                                           const Target& target, bool fold_casts, bool nhwc_input,
                                           bool nhwc_any_width, bool nhwc_output) {
  const bool guarded_rife = rife_full_precision(graph, model_id, fp16);
  if (guarded_rife) {
    if (!target.f16_storage)
      return refuse(RefusalCode::FeatureUnavailable, "RIFE : stockage 16 bits aux interfaces indisponible");
    promote_rife(graph);
  } else if (artcnn_half(graph, model_id, fp16)) {
    demote_to_half(graph);
  }
  // La grille des GridSample en float (DistilDRBA des premiers exports : A44-01), avant que le
  // pliage des constantes n'arrondisse sa base à travers son Cast.
  (void)lower::promote_grid_chains(graph);
  // Les ConvTranspose deviennent des Conv (au plus 16 tuiles de 16 canaux, net/lower_conv.cpp) : une par
  // phase quand c'est rentable, sans matrices seulement sur une grande entrée
  // (kPhasesMinPixelsWithoutMatrices) ; sinon une seule 3 × 3, que Winograd prend. Une entrée que seules des
  // Conv lisent est recopiée en Nhwc16, la disposition qu'elles exigent (la première Conv d'un bloc de
  // DistilDRBA).
  const lower::OptimizeOptions options{
      .transpose_conv_channels = 256,
      .transpose_phases = true,
      .transpose_phases_min_pixels = target.matrix_units ? 0 : kPhasesMinPixelsWithoutMatrices,
      // Sans matrices, la copie seulement pour 64 canaux au moins, où la Conv par tuiles la paie
      // (DistilDRBA en 1080p, RTX 4070 Ti en --vk-no-matrix : têtes des blocs 1 et 2, 0,174 → 0,022 +
      // 0,084 ms et 0,459 → 0,128 + 0,253 ms) ; les entrées de TemporalFix et de RIFE, plus étroites, y
      // perdaient (0,3 ms chacune).
      .input_nhwc = true,
      .input_nhwc_min_channels =
          target.matrix_units || nhwc_any_width ? 0 : kInputNhwcMinChannelsWithoutMatrices,
      // Sans matrices, une entrée plus étroite reste en plans, plus rapides (tête de TemporalFix 5,8 ms en
      // direct contre 22 ms en wino_f16 sur Nhwc16, têtes de bloc RIFE plus lentes aussi) ; une plus large
      // est écrite en Nhwc16 par l'appelant au lieu d'être recopiée.
      .input_nhwc_external = nhwc_input,
      .output_nhwc_external = nhwc_output};
  if (auto ok = lower::optimize(graph, options); !ok) return std::unexpected(ok.error());
  const bool has_f16 = std::ranges::any_of(
      graph.tensors, [](const lower::Tensor& t) { return t.type == lower::DataType::F16; });
  if (!fp16) {
    // Tout en float : une constante float16 garde ses valeurs (déjà représentables).
    for (lower::Tensor& t : graph.tensors) {
      if (t.type == lower::DataType::F16) t.type = lower::DataType::F32;
      if (t.value.type == lower::DataType::F16) t.value.type = lower::DataType::F32;
    }
  } else if (has_f16 && !target.f16_storage) {
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{} en float16 : l'appareil n'a pas le stockage 16 bits", model_id));
  }
  // Les noyaux lisent et écrivent chaque tenseur dans son type : les Cast qu'ils feraient
  // d'eux-mêmes disparaissent, ceux qu'un modèle FP16 garde autour de Resize par exemple.
  if (fold_casts && lower::fold_float_casts(graph) > 0) (void)lower::eliminate_dead_code(graph);
  // Les réductions remontées devant les Concat et les Split qui les précèdent (net/hoist.h).
  if (hoist_downscales(graph) > 0) (void)lower::eliminate_dead_code(graph);
  if (guarded_rife) {
    if (auto ok = check_interface(graph); !ok) return ok;
    restore_rife_interface(graph);
    if (auto ok = lower::validate(graph); !ok) return ok;
  }
  return check_interface(graph);
}

std::expected<lower::Graph, Refusal> prepare_graph(const BuildRequest& request, const Target& target) {
  auto imported = lower::load_onnx_file(request.onnx);
  if (!imported) return std::unexpected(imported.error());
  lower::Graph graph = std::move(*imported);
  if (graph.inputs.empty())
    return refuse(RefusalCode::InputMismatch, std::format("{} : aucune entrée", request.model_id));
  // Une entrée prend la forme demandée ; plusieurs (DistilDRBA) gardent celles du modèle, que le lecteur
  // fige avant la construction (derived_model.h), sauf une hauteur et une largeur libres, prises à la forme
  // demandée : les sept images et leurs traits de TemporalFix (temporal_fix_model.h) suivent la taille de
  // travail, avec leurs propres canaux.
  std::vector<lower::InputShape> shapes;
  for (const lower::TensorId id : graph.inputs) {
    const lower::Tensor& input = graph.tensors[id];
    if (graph.inputs.size() == 1) {
      shapes.push_back({.name = input.name, .dims = request.input_shape});
      break;
    }
    lower::Dims dims = input.dims;
    if (dims.size() == 4 && request.input_shape.size() == 4) {
      for (const std::size_t k : {std::size_t{2}, std::size_t{3}})
        if (dims[k] < 0) dims[k] = request.input_shape[k];
    }
    if (std::ranges::any_of(dims, [](std::int64_t d) { return d < 0; })) {
      return refuse(RefusalCode::InputMismatch,
                    std::format("{} : entrée {} aux dimensions libres ({}), un réseau à plusieurs entrées "
                                "doit être figé",
                                request.model_id, input.name, lower::format_dims(input.dims)));
    }
    shapes.push_back({.name = input.name, .dims = std::move(dims)});
  }
  if (auto ok = lower::infer_shapes(graph, shapes); !ok) return std::unexpected(ok.error());
  const bool split = request.head_channels > 0;
  if (split) {
    if (auto ok = split_head(graph, request.head_channels, request.head_fixed, request.nhwc_input); !ok)
      return std::unexpected(ok.error());
  }
  if (request.head_dropped) {
    if (auto ok = drop_head(graph); !ok) return std::unexpected(ok.error());
  }
  if (request.output_channels > 0) {
    if (auto ok = keep_output_channels(graph, request.output_channels); !ok)
      return std::unexpected(ok.error());
  }
  if (request.tail_dropped) {
    if (auto ok = drop_tail(graph); !ok) return std::unexpected(ok.error());
  }
  if (request.output_phase_group > 0) {
    if (auto ok = output_by_phase(graph, request.output_phase_group); !ok) return std::unexpected(ok.error());
  }
  if (auto ok =
          engine_passes(graph, request.model_id, request.fp16, target, true, request.nhwc_input,
                        split || request.head_dropped, request.nhwc_output || request.output_phase_group > 0);
      !ok)
    return std::unexpected(ok.error());
  return graph;
}

// --- Construction ---

std::vector<ShaderHash> shader_hashes(std::span<const Dispatch> dispatches) {
  std::set<std::string> names;
  for (const Dispatch& d : dispatches) names.insert(d.shader);
  std::vector<ShaderHash> out;
  out.reserve(names.size());
  for (const std::string& name : names)
    out.push_back({.shader = name, .hash = spirv_hash(spirv::words(name))});
  return out;
}

std::expected<ArtifactData, Refusal> build_network(const BuildRequest& request, const DeviceProfile& profile,
                                                   Autotuner* tuner, const BuildReport& report,
                                                   const std::stop_token& stop) {
  const auto progress = [&](float fraction, const std::string& stage) {
    if (report) report(fraction, stage);
  };
  progress(0.0F, "import");
  auto graph = prepare_graph(request, profile.target);
  if (!graph) return std::unexpected(graph.error());
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "construction arrêtée");

  const std::string scope =
      std::format("{}:{}:{}:{}", request.model_id, request.model_sha256,
                  lower::format_dims(request.input_shape), request.fp16 ? "fp16" : "fp32");
  // La barre avance au temps que prend chaque couche, pas au nombre de nœuds : seule la première couche d'une
  // signature se mesure (les suivantes reprennent son choix aussitôt), et sa mesure coûte à peu près ses
  // candidats × ses éléments de sortie. Avancer par nœud laissait la barre immobile sur les premières
  // couches, puis la faisait bondir, et le décompte de l'écran de préparation ne pouvait pas la suivre.
  std::vector<std::vector<KernelChoice>> options(graph->nodes.size());
  std::vector<double> weights(graph->nodes.size(), 0.0);
  std::set<std::uint64_t> seen;
  for (std::size_t k = 0; k < graph->nodes.size(); ++k) {
    auto found = candidates(*graph, k, profile.target);
    if (!found) return std::unexpected(found.error());
    options[k] = std::move(*found);
    if (tuner == nullptr || options[k].size() == 1 || !seen.insert(layer_signature(*graph, k)).second)
      continue;
    const lower::Tensor& y = graph->tensors[graph->nodes[k].outputs[0]];
    weights[k] = static_cast<double>(options[k].size()) *
                 static_cast<double>(std::max<std::size_t>(1, y.known ? lower::element_count(y.dims) : 1));
  }
  const double total = std::max(std::accumulate(weights.begin(), weights.end(), 0.0), 1.0);
  double done = 0.0;
  std::vector<KernelChoice> choices;
  choices.reserve(graph->nodes.size());
  for (std::size_t k = 0; k < graph->nodes.size(); ++k) {
    if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "construction arrêtée");
    if (tuner == nullptr || options[k].size() == 1) {
      choices.push_back(options[k].front());
    } else {
      auto best = tuner->choose(*graph, k, options[k], scope, stop);
      if (!best) return std::unexpected(best.error());
      choices.push_back(std::move(*best));
    }
    done += weights[k];
    progress(0.05F + (0.9F * static_cast<float>(done / total)),
             std::format("noyaux : {} / {}", k + 1, graph->nodes.size()));
  }
  auto program = lower(*graph, choices, profile.target);
  if (!program) return std::unexpected(program.error());
  if (tuner != nullptr) {
    if (auto ok = tuner->save(); !ok) return std::unexpected(ok.error());
  }
  ArtifactData data{.lowering = kLoweringVersion,
                    .model_id = request.model_id,
                    .model_sha256 = request.model_sha256,
                    .device_key = profile.key,
                    .fp16 = request.fp16,
                    .graph = std::move(*graph),
                    .choices = std::move(choices),
                    .dispatches = std::move(program->dispatches),
                    .shaders = {}};
  data.shaders = shader_hashes(data.dispatches);
  // Le dernier vingtième est à la porte de bout en bout, qui rejoue le réseau (backend.cpp, C45-02).
  progress(0.95F, "abaissé");
  return data;
}

// --- Vérification de l'artefact ---

std::expected<void, Refusal> check_artifact(const ArtifactData& data, const DeviceProfile& profile) {
  if (data.lowering != kLoweringVersion) {
    return refuse(RefusalCode::FormatVersion,
                  std::format("artefact d'abaissement {}, {} attendu", data.lowering, kLoweringVersion));
  }
  if (data.device_key != profile.key) {
    return refuse(RefusalCode::DeviceMismatch,
                  std::format("artefact construit pour {}, appareil {}", data.device_key, profile.key));
  }
  for (const ShaderHash& h : data.shaders) {
    if (spirv_hash(spirv::words(h.shader)) != h.hash) {
      return refuse(RefusalCode::FormatVersion,
                    std::format("shader {} changé depuis la construction", h.shader));
    }
  }
  if (auto ok = lower::validate(data.graph); !ok) return std::unexpected(ok.error());
  if (data.choices.size() != data.graph.nodes.size()) {
    return refuse(RefusalCode::FormatVersion,
                  std::format("{} choix pour {} nœuds", data.choices.size(), data.graph.nodes.size()));
  }
  for (std::size_t k = 0; k < data.choices.size(); ++k) {
    auto options = candidates(data.graph, k, profile.target);
    if (!options) return std::unexpected(options.error());
    if (std::ranges::find(*options, data.choices[k]) == options->end()) {
      return refuse(RefusalCode::FormatVersion,
                    std::format("nœud {} : variante {} plus proposée", k, data.choices[k].variant));
    }
  }
  return {};
}

std::expected<Program, Refusal> verify_artifact(const ArtifactData& data, const DeviceProfile& profile) {
  if (auto ok = check_artifact(data, profile); !ok) return std::unexpected(ok.error());
  auto program = lower(data.graph, data.choices, profile.target);
  if (!program) return std::unexpected(program.error());
  if (program->dispatches != data.dispatches || shader_hashes(program->dispatches) != data.shaders) {
    return refuse(RefusalCode::FormatVersion,
                  "le programme ne se refait pas à l'identique : artefact à reconstruire");
  }
  return program;
}

std::uint64_t artifact_key(const BuildRequest& request, const DeviceProfile& profile) {
  // « |m8 » : un appareil à tuiles 8 × 16 × 16 (Target::matrix_m8) refait les artefacts construits avant la
  // variante coopmat_m8, que l'autotuner mesure alors ; la clé des autres appareils ne change pas.
  const std::string text = std::format(
      "{}|{}|{}|{}|{}|{}|{}{}{}{}{}{}{}{}{}{}{}", request.model_id, request.model_sha256,
      lower::format_dims(request.input_shape), request.fp16, profile.key, kLoweringVersion, kArtifactVersion,
      request.strict ? "|strict" : "", profile.target.matrix_m8 ? "|m8" : "",
      request.unchecked ? "|unchecked" : "", request.nhwc_input ? "|nhwc_in" : "",
      request.head_channels > 0
          ? std::format("|tete{}{}", request.head_channels, request.head_fixed ? "f" : "t")
          : std::string(),
      request.head_dropped ? "|sanstete" : "",
      request.output_channels > 0 ? std::format("|sorties{}", request.output_channels) : std::string(),
      request.tail_dropped ? "|sansqueue" : "",
      request.output_phase_group > 0 ? std::format("|phases{}", request.output_phase_group) : std::string(),
      request.nhwc_output ? "|nhwc_out" : "");
  return fnv1a(std::as_bytes(std::span(text)));
}

// --- Fichiers ---

std::expected<void, Refusal> write_file(const std::filesystem::path& path, std::span<const std::byte> bytes) {
  // L'écriture atomique du projet : temporaire au nom propre à cet écrivain (le lecteur et un export qui
  // compilent le même réseau ne mêlent pas leurs octets), écrit sur le disque avant le renommage (A45-07).
  if (auto done = core::write_atomic(path, bytes); !done)
    return refuse(RefusalCode::CacheIo, done.error().detail);
  return {};
}

int purge_stale_temporaries(const std::filesystem::path& folder, std::chrono::seconds older_than) {
  std::error_code error;
  int removed = 0;
  const auto limit = std::filesystem::file_time_type::clock::now() - older_than;
  for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
    if (!it->is_regular_file(error)) continue;
    const std::string name = core::to_utf8(it->path().filename());
    // « .<nom>.<instant>-<fil>.tmp » de core::write_atomic, « <nom>.tmp-<n>-<n> » des versions précédentes.
    const bool temporary = (name.starts_with('.') && name.ends_with(".tmp")) || name.contains(".tmp-");
    if (!temporary) continue;
    const auto written = it->last_write_time(error);
    if (error || written > limit) continue;  // récent : un autre écrivain y travaille peut-être
    if (std::filesystem::remove(it->path(), error)) ++removed;
  }
  return removed;
}

Purged purge_stale_artifacts(const std::filesystem::path& folder, const DeviceProfile& profile) {
  // « 10de:2782:NVIDIA: » : la carte et le nom du pilote, sans sa version ni les suffixes d'essai.
  const std::size_t driver_at = profile.key.find(profile.driver_build);
  if (profile.driver_build.empty() || driver_at == std::string::npos) return {};
  const std::string card = profile.key.substr(0, driver_at);
  Purged purged;
  std::error_code error;
  for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
    if (!it->is_regular_file(error) || it->path().extension() != ".ajpvk") continue;
    std::array<std::byte, 4096> head{};
    std::ifstream in(it->path(), std::ios::binary);
    in.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
    const auto stamp = read_stamp(
        std::span(head).first(static_cast<std::size_t>(std::max<std::streamsize>(in.gcount(), 0))));
    in.close();
    if (!stamp) continue;  // pas un artefact du moteur : rien à juger
    const bool this_card = stamp->device_key.starts_with(card);
    const bool stale =
        stamp->version != kArtifactVersion ||
        (this_card &&
         (!std::string_view(stamp->device_key).substr(card.size()).starts_with(profile.driver_build) ||
          stamp->lowering != kLoweringVersion));
    if (!stale) continue;
    const std::uintmax_t size = it->file_size(error);
    if (std::filesystem::remove(it->path(), error)) {
      ++purged.files;
      purged.bytes += error ? 0 : size;
    }
    error.clear();
  }
  return purged;
}

std::expected<std::vector<std::byte>, Refusal> read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return refuse(RefusalCode::CacheIo, std::format("{} illisible", core::to_utf8(path)));
  const std::streamsize size = in.tellg();
  in.seekg(0);
  std::vector<std::byte> bytes(static_cast<std::size_t>(std::max<std::streamsize>(size, 0)));
  in.read(reinterpret_cast<char*>(bytes.data()), size);
  if (!in) return refuse(RefusalCode::CacheIo, std::format("{} : lecture incomplète", core::to_utf8(path)));
  return bytes;
}

}  // namespace kirari::gpu::vk::net
