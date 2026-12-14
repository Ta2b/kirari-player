// Profil des dispatchs (tune/profile.h) : un petit graphe pour le mécanisme, et le banc caché du
// vrai RIFE v4.25, qui ne tourne que sur demande (« kirari_vk_backend_tests "[.rife_profil]" »).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/profile.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/ops.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

namespace kirari::gpu::vk::test {
namespace {

// Le modèle du banc, où l'installation locale le range.
const std::filesystem::path kRifeModel = std::filesystem::path(KIRARI_RIFE_MODEL_DIR) / "rife_v4.25.onnx";
constexpr std::uint32_t kWarmup = 5;
constexpr std::uint32_t kTimedRuns = 20;

std::string megabytes(std::uint64_t bytes) {
  return std::format("{:.2f}", static_cast<double>(bytes) / (1024.0 * 1024.0));
}

// Un tampon d'appareil rempli de float16 à 0,5 : des valeurs sans signification, mais finies.
Buffer filled_input(NetRig& rig, std::uint64_t bytes) {
  std::vector<std::byte> data(bytes);
  for (std::size_t k = 0; k + 1 < data.size(); k += 2) {
    const std::uint16_t half = 0x3800;
    std::memcpy(data.data() + k, &half, 2);
  }
  Buffer buffer = require_value(Buffer::create(*rig.context, *rig.memory, bytes, MemoryUse::Device));
  require_ok(upload(*rig.context, *rig.memory, buffer, 0, data));
  return buffer;
}

}  // namespace

TEST_CASE("Profil des dispatchs : les parts utilisent les médianes du même tableau",
          "[vk_backend][net_profile]") {
  const std::array dispatches{net::Dispatch{.node = 0, .shader = "a"},
                              net::Dispatch{.node = 1, .shader = "b"}};
  const std::array runs{net::ProfileRun{.dispatch_ms = {100.0, 0.0}, .span_ms = 120.0},
                        net::ProfileRun{.dispatch_ms = {0.0, 100.0}, .span_ms = 120.0},
                        net::ProfileRun{.dispatch_ms = {10.0, 10.0}, .span_ms = 25.0}};
  const net::ProfileReport report = net::summarize_profile(dispatches, runs);
  CHECK(report.total_ms == 100.0);
  CHECK(report.span_ms == 120.0);
  REQUIRE(report.shaders.size() == 2);
  for (const net::ShaderTime& shader : report.shaders) {
    CHECK(shader.ms == 10.0);
    CHECK(shader.share == 0.5);
  }
  const auto nodes = net::summarize_nodes(kirari::lower::Graph{}, dispatches, runs);
  REQUIRE(nodes.size() == 2);
  for (const net::NodeTime& node : nodes) {
    CHECK(node.ms == 10.0);
    CHECK(node.share == 0.5);
  }
}

TEST_CASE("Profil des dispatchs : un graphe mesuré par shader", "[vk_backend][net_profile]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(span_like(true).bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, rig.target));
  net::Program program = require_value(net::lower(graph, choices, rig.target));
  const std::size_t dispatches = program.dispatches.size();

  std::uint32_t counted = 0;
  for (const net::ShaderCount& row : net::static_count(graph, program)) counted += row.dispatches;
  CHECK(counted == dispatches);

  std::string logged;
  auto engine = require_value(net::NetEngine::create(
      *rig.context, *rig.memory, *rig.pipelines, graph, std::move(program),
      {.profile_dispatches = true, .log = [&](std::string_view text) { logged += text; }}));
  if (!engine->profiling()) {
    CHECK(logged.find("horodatage") != std::string::npos);  // dit pourquoi rien n'est mesuré
    SKIP("pas d'horodatage sur " << rig.context->caps().device_name);
  }
  Buffer input = filled_input(rig, engine->input_bytes(0));
  Buffer output =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), MemoryUse::Device));
  const BufferView in_view = input.view();
  const BufferView out_view = output.view();
  Recording* recording = require_value(engine->recording({&in_view, 1}, {&out_view, 1}));
  for (int k = 0; k < 3; ++k) {
    require_ok(rig.context->submit(*recording));
    require_ok(rig.context->wait_on_host(recording->last_run()));
    require_ok(engine->collect_profile(*recording));
  }
  const net::ProfileReport report = engine->profile_report();
  CHECK(report.runs == 3);
  std::uint32_t profiled = 0;
  double share = 0.0;
  for (const net::ShaderTime& row : report.shaders) {
    profiled += row.dispatches;
    share += row.share;
  }
  CHECK(profiled == dispatches);
  CHECK(report.total_ms > 0.0);
  CHECK(report.span_ms >= report.total_ms * 0.99);
  CHECK(share == Catch::Approx(1.0));
  CHECK(std::ranges::is_sorted(report.shaders, std::greater<>{}, &net::ShaderTime::ms));
  // Par nœud : chaque dispatch compté une fois, dans l'ordre du programme. Les parts reprennent ses médianes.
  const std::vector<net::NodeTime> nodes = engine->node_profile();
  std::uint32_t by_node = 0;
  double node_share = 0.0;
  for (const net::NodeTime& row : nodes) {
    by_node += row.dispatches;
    node_share += row.share;
    CHECK_FALSE(row.op.empty());
    CHECK_FALSE(row.shaders.empty());
  }
  CHECK(by_node == dispatches);
  CHECK(node_share == Catch::Approx(1.0));
  REQUIRE_FALSE(nodes.empty());
  CHECK(nodes.front().node == engine->program().dispatches.front().node);
  engine.reset();  // journalise les tableaux
  CHECK(logged.find("profil des dispatchs") != std::string::npos);
  CHECK(logged.find("profil par nœud") != std::string::npos);
}

TEST_CASE("Profil des dispatchs : désactivé, rien n'est mesuré", "[vk_backend][net_profile]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(span_like(true).bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, rig.target));
  net::Program program = require_value(net::lower(graph, choices, rig.target));
  auto engine = require_value(
      net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph, std::move(program)));
  CHECK_FALSE(engine->profiling());
  Buffer input = filled_input(rig, engine->input_bytes(0));
  Buffer output =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), MemoryUse::Device));
  const BufferView in_view = input.view();
  const BufferView out_view = output.view();
  Recording* recording = require_value(engine->recording({&in_view, 1}, {&out_view, 1}));
  require_ok(rig.context->submit(*recording));
  require_ok(rig.context->wait_on_host(recording->last_run()));
  require_ok(engine->collect_profile(*recording));
  CHECK(engine->profile_report().runs == 0);
}

TEST_CASE("Profil des dispatchs : RIFE v4.25 en 1x11x768x1280", "[.rife_profil]") {
  if (!std::filesystem::exists(kRifeModel)) SKIP("modèle absent : " << kRifeModel);
  NetRig rig = make_net_rig();
  require_f16(rig);

  const net::BuildRequest request{.onnx = kRifeModel,
                                  .model_id = "rife_v4.25",
                                  .model_sha256 = "",
                                  .input_shape = {1, 11, 768, 1280},
                                  .fp16 = true};
  kirari::lower::Graph graph = require_value(net::prepare_graph(request, rig.target));
  const std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, rig.target));
  net::Program program = require_value(net::lower(graph, choices, rig.target));

  std::cout << std::format("\n== RIFE v4.25, entrée {}, {} : {} nœuds, {} dispatchs ==\n",
                           kirari::lower::format_dims(request.input_shape), rig.context->caps().device_name,
                           graph.nodes.size(), program.dispatches.size());
  std::cout << "\n-- décompte statique (net::lower) --\n";
  std::cout << std::format("{:<40} {:>9} {:>12} {:>12}\n", "shader", "dispatchs", "lu (Mo)", "écrit (Mo)");
  std::uint64_t read = 0;
  std::uint64_t written = 0;
  for (const net::ShaderCount& row : net::static_count(graph, program)) {
    std::cout << std::format("{:<40} {:>9} {:>12} {:>12}\n", row.shader, row.dispatches,
                             megabytes(row.read_bytes), megabytes(row.written_bytes));
    read += row.read_bytes;
    written += row.written_bytes;
  }
  std::cout << std::format("{:<40} {:>9} {:>12} {:>12}\n", "total", program.dispatches.size(),
                           megabytes(read), megabytes(written));

  std::cout << "\n-- copies restantes (net_copy_f16) : nœud, opérateur, tenseurs, producteur, alias --\n";
  std::vector<std::uint32_t> listed;
  for (const net::Dispatch& d : program.dispatches) {
    if (d.shader != "net_copy_f16" || std::ranges::count(listed, d.node) != 0) continue;
    listed.push_back(d.node);
    const kirari::lower::Node& node = graph.nodes[d.node];
    const auto describe = [&](kirari::lower::TensorId t) {
      const kirari::lower::Tensor& tensor = graph.tensors[t];
      std::string maker = "entrée";
      for (const kirari::lower::Node& other : graph.nodes) {
        if (std::ranges::count(other.outputs, t) != 0) maker = std::string(kirari::lower::name(other.op));
      }
      const bool in_place =
          t < program.aliases.size() && program.aliases[t].parent != kirari::lower::kNoTensor;
      return std::format("{}{}<{}{}> ", kirari::lower::format_dims(tensor.dims),
                         tensor.layout == kirari::lower::Layout::Nchw ? "" : "*", maker,
                         in_place ? ",alias" : "");
    };
    std::string line;
    for (const kirari::lower::TensorId t : node.inputs) {
      if (t != kirari::lower::kNoTensor && graph.tensors[t].kind == kirari::lower::TensorKind::Activation)
        line += describe(t);
    }
    line += "-> ";
    for (const kirari::lower::TensorId t : node.outputs) line += describe(t);
    std::cout << std::format("{:>4} {:<8} {}\n", d.node, kirari::lower::name(node.op), line);
  }
  auto engine = require_value(net::NetEngine::create(
      *rig.context, *rig.memory, *rig.pipelines, std::move(graph), std::move(program),
      {.profile_dispatches = true, .log = [](std::string_view text) { std::cout << text << '\n'; }}));
  if (!engine->profiling()) SKIP("pas d'horodatage sur " << rig.context->caps().device_name);

  Buffer input = filled_input(rig, engine->input_bytes(0));
  std::vector<Buffer> outputs;
  std::vector<BufferView> out_views;
  for (std::size_t k = 0; k < engine->output_names().size(); ++k) {
    outputs.push_back(
        require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(k), MemoryUse::Device)));
    out_views.push_back(outputs.back().view());
  }
  const BufferView in_view = input.view();
  Recording* recording = require_value(engine->recording({&in_view, 1}, out_views));
  const auto run = [&] {
    require_ok(rig.context->submit(*recording));
    require_ok(rig.context->wait_on_host(recording->last_run()));
    require_ok(engine->collect_profile(*recording));
  };
  for (std::uint32_t k = 0; k < kWarmup; ++k) run();
  engine->clear_profile();
  for (std::uint32_t k = 0; k < kTimedRuns; ++k) run();

  const net::ProfileReport report = engine->profile_report();
  REQUIRE(report.runs == kTimedRuns);
  CHECK(report.total_ms > 0.0);
  std::cout << "\n-- temps GPU par shader (médiane de " << kTimedRuns << " exécutions) --\n"
            << net::format_profile(report) << '\n';
}

namespace {

// Le réseau d'un modèle tel que le lecteur le prépare et le choisit (recettes par défaut de l'appareil,
// tables pré-réglées de la carte, sinon choix déduit, sans rien mesurer), hors du lecteur : la disposition de
// chaque tenseur (« * » : Nhwc16), le noyau et le temps de chaque nœud, médianes de kTimedRuns exécutions
// enchaînées.
void profile_model(const std::filesystem::path& onnx, const std::string& model_id,
                   const kirari::lower::Dims& shape, bool matrices) {
  if (!std::filesystem::exists(onnx)) SKIP("modèle absent : " << onnx);
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = profile_device(*rig.context);
  if (!matrices) {
    profile.target.matrix_units = false;
    profile.target.matrix_first = false;
  }
  // Ce que le lecteur pose par défaut (VulkanBackend::take_trials) : sans les recettes, NVIDIA perd cN_wino
  // devant le choix déduit (SPAN b5f48 en 1080p, 3 × 3 de 48 canaux en coopmat_tb_acc16) et RADV ses
  // produits float16 par paires ; le banc mesurait alors d'autres choix que la lecture.
  take_lowering_recipes(profile);
  (void)take_f16_dot2(profile, rig.context->caps().enabled.mixed_float_dot);
  rig.target = profile.target;
  const net::BuildRequest request{
      .onnx = onnx, .model_id = model_id, .model_sha256 = "", .input_shape = shape, .fp16 = true};
  kirari::lower::Graph graph = require_value(net::prepare_graph(request, rig.target));
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.mode = net::TuneMode::Tables});
  std::vector<net::KernelChoice> choices;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(net::candidates(graph, k, rig.target));
    choices.push_back(options.size() > 1 ? require_value(tuner.choose(graph, k, options, model_id))
                                         : options[0]);
  }
  net::Program program = require_value(net::lower(graph, choices, rig.target));
  std::cout << std::format("\n== {} {}, {}, {} : {} nœuds, {} dispatchs ==\n", model_id,
                           kirari::lower::format_dims(shape), matrices ? "avec matrices" : "sans matrices",
                           rig.context->caps().device_name, graph.nodes.size(), program.dispatches.size());
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const kirari::lower::Node& node = graph.nodes[k];
    std::string line;
    for (const kirari::lower::TensorId t : node.inputs) {
      if (t == kirari::lower::kNoTensor || graph.tensors[t].kind == kirari::lower::TensorKind::Constant)
        continue;
      const kirari::lower::Tensor& tensor = graph.tensors[t];
      line += std::format("{}{} ", kirari::lower::format_dims(tensor.dims),
                          tensor.layout == kirari::lower::Layout::Nchw ? "" : "*");
    }
    const kirari::lower::Tensor& y = graph.tensors[node.outputs[0]];
    std::cout << std::format("{:>3} {:<12} {}-> {}{}  {}\n", k, kirari::lower::name(node.op), line,
                             kirari::lower::format_dims(y.dims),
                             y.layout == kirari::lower::Layout::Nchw ? "" : "*", choices[k].variant);
  }
  auto engine =
      require_value(net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, std::move(graph),
                                           std::move(program), {.profile_dispatches = true}));
  if (!engine->profiling()) SKIP("pas d'horodatage sur " << rig.context->caps().device_name);
  Buffer input = filled_input(rig, engine->input_bytes(0));
  Buffer output =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), MemoryUse::Device));
  const BufferView in_view = input.view();
  const BufferView out_view = output.view();
  Recording* recording = require_value(engine->recording({&in_view, 1}, {&out_view, 1}));
  // Trois soumissions enchaînées, la dernière lue : la carte ne redescend pas en fréquence entre deux
  // mesures, comme en lecture chargée ou sous le graphe CUDA du banc natif.
  const auto run = [&] {
    for (int k = 0; k < 3; ++k) require_ok(rig.context->submit(*recording));
    require_ok(rig.context->wait_on_host(recording->last_run()));
    require_ok(engine->collect_profile(*recording));
  };
  for (std::uint32_t k = 0; k < kWarmup; ++k) run();
  engine->clear_profile();
  for (std::uint32_t k = 0; k < kTimedRuns; ++k) run();
  REQUIRE(engine->profile_report().runs == kTimedRuns);
  std::cout << net::format_node_profile(engine->node_profile()) << '\n';
}

}  // namespace

// ArtCNN C4F16 (ArtCNN Light) en 540 × 960 sur une cible sans matrices coopératives. Sur demande seulement :
// « kirari_vk_backend_tests "[.artcnn_profil]" ».
TEST_CASE("Profil des dispatchs : ArtCNN C4F16 en 1x3x540x960 sans matrices", "[.artcnn_profil]") {
  profile_model(std::filesystem::path(KIRARI_ARTCNN_MODEL_DIR) / "2x_ArtCNN_C4F16_rgb_fp16.onnx",
                "2x_ArtCNN_C4F16_rgb_fp16", {1, 3, 540, 960}, false);
}

// SPAN b5f48 d'AnimeJaNai en 1080p, avec matrices coopératives (cible : son temps CUDA natif,
// docs/moteurs.md). Sur demande seulement : « kirari_vk_backend_tests "[.span_profil]" ».
TEST_CASE("Profil des dispatchs : SPAN b5f48 en 1x3x1080x1920 avec matrices", "[.span_profil]") {
  profile_model(KIRARI_SPAN_MODEL, "2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16",
                {1, 3, 1080, 1920}, true);
}

TEST_CASE("Moteur de réseau : les poids d'origine ne restent pas deux fois en mémoire hôte",
          "[vk_backend][net_profile]") {
  // B45-06 : les blobs vont à l'appareil, et les constantes du graphe (float32 sur l'hôte) sont libérées ;
  // le graphe garde ses formes, ses types et ses noms.
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(span_like(true).bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const std::size_t weights =
      static_cast<std::size_t>(std::ranges::count_if(graph.tensors, [](const kirari::lower::Tensor& t) {
        return t.kind == kirari::lower::TensorKind::Constant && !t.value.f.empty();
      }));
  REQUIRE(weights > 0);
  const std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, rig.target));
  net::Program program = require_value(net::lower(graph, choices, rig.target));
  auto engine = require_value(
      net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph, std::move(program)));
  const kirari::lower::Graph& kept = engine->graph();
  REQUIRE(kept.tensors.size() == graph.tensors.size());
  for (std::size_t k = 0; k < kept.tensors.size(); ++k) {
    CHECK(kept.tensors[k].dims == graph.tensors[k].dims);
    CHECK(kept.tensors[k].name == graph.tensors[k].name);
    if (kept.tensors[k].kind == kirari::lower::TensorKind::Constant) CHECK(kept.tensors[k].value.f.empty());
  }
}

// C45-08 : au-delà de la borne des jeux de tenseurs, l'éviction se dit une fois au journal.
TEST_CASE("Moteur de réseau : l'éviction d'un jeu de tenseurs enregistré se dit une fois",
          "[vk_backend][net_profile]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(span_like(true).bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, rig.target));
  net::Program program = require_value(net::lower(graph, choices, rig.target));
  std::vector<std::string> lines;
  auto engine = require_value(
      net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph, std::move(program),
                             {.log = [&](std::string_view text) { lines.emplace_back(text); }}));
  std::vector<Buffer> inputs;
  std::vector<Buffer> outputs;
  const std::size_t sets = net::NetEngine::kMaxRecordings + 3;
  for (std::size_t k = 0; k < sets; ++k) {
    inputs.push_back(filled_input(rig, engine->input_bytes(0)));
    outputs.push_back(
        require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), MemoryUse::Device)));
    const BufferView in_view = inputs.back().view();
    const BufferView out_view = outputs.back().view();
    (void)require_value(engine->recording({&in_view, 1}, {&out_view, 1}));
  }
  CHECK(engine->recordings() == net::NetEngine::kMaxRecordings);
  const auto said =
      std::ranges::count_if(lines, [](const std::string& l) { return l.contains("jeux de tenseurs"); });
  CHECK(said == 1);
}

TEST_CASE("Moteur de réseau : un passage par tranches rend la sortie d'un enregistrement au bit près",
          "[vk_backend][net_profile]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(span_like(true).bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  const std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, rig.target));
  net::Program program = require_value(net::lower(graph, choices, rig.target));
  const std::size_t dispatches = program.dispatches.size();
  REQUIRE(dispatches > 1);
  auto engine = require_value(
      net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph, std::move(program)));
  Buffer input = filled_input(rig, engine->input_bytes(0));
  Buffer whole =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), MemoryUse::Readback));
  Buffer stepped =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), MemoryUse::Readback));
  const BufferView in_view = input.view();
  const BufferView whole_view = whole.view();
  const BufferView stepped_view = stepped.view();
  Recording* recording = require_value(engine->recording({&in_view, 1}, {&whole_view, 1}));
  require_ok(rig.context->submit(*recording));
  require_ok(rig.context->wait_on_host(recording->last_run()));
  const std::uint64_t before = rig.context->queue_submits();
  require_ok(engine->run_stepwise({&in_view, 1}, {&stepped_view, 1}));
  // Une tranche d'un dispatch d'abord : au moins deux envois pour un réseau de plusieurs dispatchs.
  CHECK(rig.context->queue_submits() - before >= 2);
  CHECK(engine->recordings() == 1);  // rien n'est gardé du passage par tranches
  REQUIRE(whole.mapped() != nullptr);
  REQUIRE(stepped.mapped() != nullptr);
  CHECK(std::memcmp(whole.mapped(), stepped.mapped(), engine->output_bytes(0)) == 0);
  // Une vue trop petite est refusée comme par recording().
  const BufferView short_view{.buffer = stepped_view.buffer, .offset = 0, .size = 4};
  CHECK_FALSE(engine->run_stepwise({&in_view, 1}, {&short_view, 1}));
}

}  // namespace kirari::gpu::vk::test
