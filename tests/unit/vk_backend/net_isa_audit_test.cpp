// Audit caché du code machine des réseaux de Kirari (SPAN, ArtCNN, TemporalFix s2, RIFE 4.25 et 4.22 lite,
// DistilDRBA v2 lite) : chaque pipeline que la lecture créerait sur l'appareil, compilé sans rien exécuter,
// avec les statistiques de son compilateur (VK_KHR_pipeline_executable_properties : registres, débordements,
// mémoire partagée et scratch, vagues par SIMD). Sous la cale drm-shim de Mesa, il lit ce que ACO fait de nos
// shaders pour une carte AMD absente (RDNA 2, 3, 3.5 et 4) ; recette et résumé dans tools/vk/isa_audit.py.
//
// Deux réglages, comme le lecteur : « Vérifier les noyaux » décoché (l'artefact tel que le backend le
// construit sans rien exécuter) et coché (le choix déduit puis l'essai de l'abaissement, sommes float16
// permises hors de la porte stricte ; la vérification contre le noyau direct est supposée passer, rien ne
// s'exécute). Une ligne « AUDIT| » par pipeline distinct. « [.isa_audit_candidats] » compile en plus chaque
// candidat des couches d'au moins 2^12 pixels de sortie (le corps de DistilDRBA en 1080p, 120 × 68, compris),
// une ligne « CAND| » chacun.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "kernels/spec/tfix_fused.h"
#include "kirari_vk_backend_spirv.h"
#include "net_rig.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"
#include "onnx/sha256.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
namespace lw = kirari::lower;

// --- Statistiques du compilateur ---

std::string statistics(const VkContext& context, VkPipeline pipeline) {
  const auto get = context.instance_functions().vkGetDeviceProcAddr(context.device(),
                                                                    "vkGetPipelineExecutableStatisticsKHR");
  const auto fn = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(get);
  if (fn == nullptr) return {};
  const VkPipelineExecutableInfoKHR info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipeline, .executableIndex = 0};
  std::uint32_t count = 0;
  if (fn(context.device(), &info, &count, nullptr) != VK_SUCCESS) return {};
  std::vector<VkPipelineExecutableStatisticKHR> values(
      count, VkPipelineExecutableStatisticKHR{.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
  if (fn(context.device(), &info, &count, values.data()) != VK_SUCCESS) return {};
  std::string line;
  for (const VkPipelineExecutableStatisticKHR& v : values) {
    line += std::format("|{}=", v.name);
    switch (v.format) {
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
        line += v.value.b32 ? "1" : "0";
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
        line += std::to_string(v.value.i64);
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        line += std::to_string(v.value.u64);
        break;
      default:
        line += std::format("{:g}", v.value.f64);
        break;
    }
  }
  return line;
}

// --- Choix « vérification cochée » sans rien exécuter ---

// Comme Autotuner::input_channels et pointwise_channels : une 1 × 1 ne compte ses canaux que pour la conv
// par tuiles.
std::pair<std::uint32_t, std::uint32_t> input_channels(const lw::Graph& graph, std::size_t node) {
  const lw::Node& n = graph.nodes[node];
  const auto* conv = std::get_if<lw::ConvAttrs>(&n.attrs);
  const lw::Dims& in = graph.tensors[n.inputs[0]].dims;
  const lw::Dims* weights = n.inputs.size() > 1 ? &graph.tensors[n.inputs[1]].dims : nullptr;
  const bool pointwise = weights != nullptr && weights->size() == 4 && (*weights)[2] * (*weights)[3] == 1;
  const std::uint32_t channels = conv != nullptr && in.size() == 4 && conv->group > 0
                                     ? static_cast<std::uint32_t>(in[1] / conv->group)
                                     : 0;
  return pointwise ? std::pair{0U, channels} : std::pair{channels, 0U};
}

// Ce que Autotuner::choose rend sans table ni cache (AMD, Intel), vérification cochée et réussie : l'essai de
// l'abaissement, sinon le choix déduit ; sous la porte stricte, parmi les sommes en float et coopmat_acc16.
std::vector<net::KernelChoice> checked_choices(const lw::Graph& graph, const net::Target& target,
                                               bool strict) {
  const net::Target tried = net::lowering_trial_target(target, {.strict = strict, .verify = true});
  std::vector<net::KernelChoice> out;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    std::vector<net::KernelChoice> all = require_value(net::candidates(graph, k, target));
    std::vector<net::KernelChoice> kept;
    if (strict) {
      for (const net::KernelChoice& c : all)
        if (!net::low_precision(c) || c.variant == "coopmat_acc16") kept.push_back(c);
    }
    const std::vector<net::KernelChoice>& cands = kept.empty() ? all : kept;
    if (cands.size() == 1) {
      out.push_back(cands.front());
      continue;
    }
    const lw::Dims& o = graph.tensors[graph.nodes[k].outputs[0]].dims;
    const std::uint64_t pixels =
        o.size() == 4 ? static_cast<std::uint64_t>(std::max<std::int64_t>(0, o[0] * o[2] * o[3])) : 0;
    // Comme Autotuner::default_choice : les sorties d'une Conv avant un DepthToSpace fondu.
    const lw::Node& n = graph.nodes[k];
    const lw::Dims* w =
        n.op == lw::OpKind::Conv && n.inputs.size() > 1 ? &graph.tensors[n.inputs[1]].dims : nullptr;
    const std::int64_t out_channels = w != nullptr && w->size() == 4 ? (*w)[0] : o.size() == 4 ? o[1] : 0;
    const auto outputs = static_cast<std::uint32_t>(std::max<std::int64_t>(0, out_channels));
    const auto [channels, pointwise] = input_channels(graph, k);
    const net::KernelChoice& deduced =
        net::deduced_choice(target, cands, pixels, channels, outputs, pointwise);
    out.push_back(net::trial_choice(tried, deduced, cands, pixels));
  }
  return out;
}

// --- Les réseaux de la lecture en 1080p ---

struct Model {
  std::string label;
  fs::path onnx;  // modèle ou manifeste
  Shape shape;
  bool strict;  // morceaux en porte stricte (RIFE, DistilDRBA, TemporalFix)
};

std::vector<Model> models(const fs::path& derived) {
  const fs::path rife = KIRARI_RIFE_MODEL_DIR;
  const fs::path root = rife.parent_path();
  std::vector<Model> out;
  for (const char* span : {"2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
                           "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"}) {
    const fs::path p = root / "onnx" / span;
    if (fs::is_regular_file(p))
      out.push_back({std::string(span).substr(17, 23), p, Shape{.dims = {1, 3, 1080, 1920}}, false});
  }
  for (const char* artcnn : {"2x_ArtCNN_C4F16_rgb_fp16.onnx", "2x_ArtCNN_C4F32_rgb_fp16.onnx"}) {
    if (const fs::path p = fs::path(KIRARI_ARTCNN_MODEL_DIR) / artcnn; fs::is_regular_file(p))
      out.push_back({std::string(artcnn).substr(3, 12), p, Shape{.dims = {1, 3, 1080, 1920}}, false});
  }
  if (const fs::path p = rife / "distil_drba_v2_lite.onnx"; fs::is_regular_file(p)) {
    out.push_back({"distil_drba_v2_lite", require_value(onnx::derive_drba_fused(p, derived, 1088, 1920)),
                   Shape{.dims = {1, 7, 1088, 1920}}, true});
  }
  for (const char* name : {"rife_v4.25", "rife_v4.22_lite"}) {
    if (const fs::path p = rife / (std::string(name) + ".onnx"); fs::is_regular_file(p)) {
      out.push_back(
          {name, require_value(onnx::derive_rife_fused(p, derived, 1088, 1920, onnx::RifeFusedOutput::Image)),
           Shape{.dims = {1, 11, 1088, 1920}}, true});
    }
  }
  if (const fs::path p = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s2_v1_op18_fp16.onnx";
      fs::is_regular_file(p)) {
    for (const onnx::TfixRole role : {onnx::TfixRole::Encoder, onnx::TfixRole::Window}) {
      out.push_back({role == onnx::TfixRole::Encoder ? "tfix_s2_encodeur" : "tfix_s2_fenetre",
                     require_value(onnx::derive_tfix_fused(p, derived, role, 1080, 1920, false)),
                     Shape{.dims = {1, kernels::kTfixImage, 1080, 1920}}, true});
    }
  }
  return out;
}

}  // namespace

TEST_CASE("Audit du code machine des réseaux de la lecture", "[.isa_audit]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const DeviceProfile device = profile_device(*rig.context);
  const bool matrices = GENERATE(true, false);
  // Tuiles 8 × 16 × 16 seules (Intel Xe2, Target::matrix_m8) : matrices aussi, par la variante _m8.
  if (matrices && !device.target.matrix_units && !device.target.matrix_m8)
    SKIP("appareil sans matrices coopératives");
  TempDir dir("kirari-isa-audit");
  const std::vector<Model> list = models(dir.path() / "derived");
  if (list.empty()) SKIP("aucun modèle sous " << KIRARI_RIFE_MODEL_DIR);

  // Vérification décochée : le backend construit sans rien exécuter (ni comparaison, ni porte).
  auto created = VulkanBackend::create(BackendInit{.cache_dir = dir.path() / "cache",
                                                   .log =
                                                       [](BackendLogLevel level, std::string_view line) {
                                                         if (level >= BackendLogLevel::Warn)
                                                           std::cout << line << '\n';
                                                       },
                                                   .trials = matrices ? 0U : kTrialVkNoMatrix,
                                                   .kernel_check = false},
                                       {.autotune = true});
  if (!created) SKIP("pas de backend : " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  std::map<std::string, std::pair<std::string, bool>> labels;  // id de morceau → réseau, porte stricte
  for (const Model& m : list) {
    const auto sha = require_value(onnx::sha256_file(m.onnx));
    const ModelSpec spec{
        .id = m.onnx.stem().string(), .onnx_path = m.onnx, .sha256 = sha, .precision = TensorType::F16};
    Progress progress;
    auto artifact = backend->build(spec, {.min = m.shape, .opt = m.shape, .max = m.shape}, progress);
    if (!artifact) FAIL(m.label << " : " << artifact.error().detail);
    for (const auto& e : fs::directory_iterator(dir.path() / "cache" / "vulkan")) {
      if (e.path().extension() != ".ajpvk") continue;
      const auto data = require_value(net::deserialize(require_value(net::read_file(e.path()))));
      labels.try_emplace(data.model_id, m.label, m.strict);
    }
  }

  // Comme le lecteur (VulkanBackend::take_trials) : sans matrices d'abord, puis ses recettes par défaut ;
  // sans elles, le choix coché perdait cN_wino sur NVIDIA et les produits float16 par paires sous RADV.
  DeviceProfile played = device;
  if (!matrices) drop_matrices(played);
  take_lowering_recipes(played);
  (void)take_f16_dot2(played, rig.context->caps().enabled.mixed_float_dot);
  const net::Target& target = played.target;
  for (const auto& e : fs::directory_iterator(dir.path() / "cache" / "vulkan")) {
    if (e.path().extension() != ".ajpvk") continue;
    const net::ArtifactData data = require_value(net::deserialize(require_value(net::read_file(e.path()))));
    const auto [label, strict] = labels.at(data.model_id);
    for (const bool checked : {false, true}) {
      std::vector<net::Dispatch> dispatches = data.dispatches;
      if (checked) {
        const std::vector<net::KernelChoice> choices = checked_choices(data.graph, target, strict);
        dispatches = require_value(net::lower(data.graph, choices, target)).dispatches;
      }
      // Un pipeline par shader, constantes et sous-groupe ; le nombre de dispatchs qui le prennent.
      std::map<std::tuple<std::string, std::vector<std::uint32_t>, std::uint32_t>,
               std::pair<int, std::uint64_t>>
          seen;
      for (const net::Dispatch& d : dispatches) {
        auto& [count, groups] = seen[{d.shader, d.constants, d.subgroup}];
        ++count;
        groups += static_cast<std::uint64_t>(d.groups[0]) * d.groups[1] * d.groups[2];
      }
      for (const net::Dispatch& d : dispatches) {
        const auto key = std::make_tuple(d.shader, d.constants, d.subgroup);
        const auto found = seen.find(key);
        if (found == seen.end()) continue;
        const auto pipeline =
            require_value(rig.pipelines->get({.shader = d.shader,
                                              .constants = d.constants,
                                              .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                              .push_bytes = static_cast<std::uint32_t>(d.push.size() * 4),
                                              .spirv = net::spirv::words(d.shader),
                                              .subgroup_size = d.subgroup}));
        std::string spec;
        for (const std::uint32_t c : d.constants) spec += std::format("{},", c);
        std::cout << std::format("AUDIT|{}|{}|{}|{}|{}|{}|[{}]|sg={}|n={}|groups={}{}\n",
                                 rig.context->caps().device_name, matrices ? "matrices" : "sans",
                                 checked ? "coche" : "decoche", label, data.model_id, d.shader, spec,
                                 d.subgroup, found->second.first, found->second.second,
                                 statistics(*rig.context, pipeline->handle()));
        seen.erase(found);
      }
    }
  }
}

}  // namespace kirari::gpu::vk::test

namespace kirari::gpu::vk::test {

// Pour chaque couche distincte d'au moins 2^12 pixels de sortie, chaque candidat
// compilé : ce que le compilateur ferait de l'autre choix, pour régler le choix déduit d'une famille sans la
// mesurer. Une ligne « CAND| » par candidat.
TEST_CASE("Audit du code machine : tous les candidats des grandes couches", "[.isa_audit_candidats]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  // Les candidats du lecteur : ses recettes par défaut (jumeaux aux poids par tuiles, produits float16 par
  // paires), comme VulkanBackend::take_trials.
  DeviceProfile device = profile_device(*rig.context);
  take_lowering_recipes(device);
  (void)take_f16_dot2(device, rig.context->caps().enabled.mixed_float_dot);
  TempDir dir("kirari-isa-audit-candidats");
  const std::vector<Model> list = models(dir.path() / "derived");
  if (list.empty()) SKIP("aucun modèle sous " << KIRARI_RIFE_MODEL_DIR);
  auto created = VulkanBackend::create(
      BackendInit{.cache_dir = dir.path() / "cache", .log = {}, .kernel_check = false}, {.autotune = true});
  if (!created) SKIP("pas de backend : " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  std::map<std::string, std::string> labels;
  for (const Model& m : list) {
    const ModelSpec spec{.id = m.onnx.stem().string(),
                         .onnx_path = m.onnx,
                         .sha256 = require_value(onnx::sha256_file(m.onnx)),
                         .precision = TensorType::F16};
    Progress progress;
    if (auto artifact = backend->build(spec, {.min = m.shape, .opt = m.shape, .max = m.shape}, progress);
        !artifact)
      FAIL(m.label << " : " << artifact.error().detail);
    for (const auto& e : fs::directory_iterator(dir.path() / "cache" / "vulkan")) {
      if (e.path().extension() != ".ajpvk") continue;
      labels.try_emplace(require_value(net::deserialize(require_value(net::read_file(e.path())))).model_id,
                         m.label);
    }
  }
  std::map<std::uint64_t, bool> done;  // couches déjà vues (net::layer_signature : formes, noyau, pas)
  for (const auto& e : fs::directory_iterator(dir.path() / "cache" / "vulkan")) {
    if (e.path().extension() != ".ajpvk") continue;
    const net::ArtifactData data = require_value(net::deserialize(require_value(net::read_file(e.path()))));
    for (std::size_t k = 0; k < data.graph.nodes.size(); ++k) {
      const lw::Dims& o = data.graph.tensors[data.graph.nodes[k].outputs[0]].dims;
      if (o.size() != 4 || o[0] * o[2] * o[3] < (1 << 12)) continue;
      const std::vector<net::KernelChoice> cands =
          require_value(net::candidates(data.graph, k, device.target));
      if (cands.size() < 2) continue;
      const lw::Dims& in = data.graph.tensors[data.graph.nodes[k].inputs[0]].dims;
      const std::string signature =
          std::format("{}x{}x{}→{}x{}x{} {}", in.size() > 1 ? in[1] : 0, in.size() > 2 ? in[2] : 0,
                      in.size() > 3 ? in[3] : 0, o[1], o[2], o[3], data.graph.nodes[k].name);
      if (done[net::layer_signature(data.graph, k)]) continue;
      done[net::layer_signature(data.graph, k)] = true;
      for (const net::KernelChoice& c : cands) {
        std::vector<net::KernelChoice> choices = data.choices;
        choices[k] = c;
        const auto program = net::lower(data.graph, choices, device.target);
        if (!program) continue;
        std::string tuning;
        for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
        for (const net::Dispatch& d : program->dispatches) {
          if (d.node != k) continue;
          const auto pipeline =
              rig.pipelines->get({.shader = d.shader,
                                  .constants = d.constants,
                                  .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                  .push_bytes = static_cast<std::uint32_t>(d.push.size() * 4),
                                  .spirv = net::spirv::words(d.shader),
                                  .subgroup_size = d.subgroup});
          if (!pipeline) continue;
          std::cout << std::format("CAND|{}|{}|{}|{}|{}|[{}]|{}|groups={}{}\n",
                                   rig.context->caps().device_name, labels.at(data.model_id), signature,
                                   c.variant, net::low_precision(c) ? "f16" : "f32", tuning, d.shader,
                                   static_cast<std::uint64_t>(d.groups[0]) * d.groups[1] * d.groups[2],
                                   statistics(*rig.context, (*pipeline)->handle()));
        }
      }
    }
  }
}

}  // namespace kirari::gpu::vk::test
