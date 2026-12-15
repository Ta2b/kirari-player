// Banc caché des ConvTranspose 4 × 4 de pas 2 (dernière couche d'un IFBlock de RIFE ou de DistilDRBA :
// C → 52 canaux, puis PixelShuffle 2) sur une cible sans matrices coopératives : la collecte générique
// (net_conv_transpose), la réécriture en une Conv par phase (lower/pass_transpose.cpp) et la Conv unique
// 3 × 3 à 4 × 52 canaux (DepthToSpace fondu). Chaque Conv prend le meilleur candidat de l'autotuner, le
// programme entier est chronométré par ses estampilles et sa sortie comparée à l'interpréteur. Sur
// demande seulement : « kirari_vk_backend_tests "[.transposee_banc]" ».
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "gpu/vulkan/compute/buffer.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

namespace kirari::gpu::vk::test {
namespace {

namespace lw = kirari::lower;
using lw::test::attr_float;
using lw::test::attr_ints;
using lw::test::ModelBuilder;

constexpr std::int64_t kOut = 52;  // 4 × 13 : flot, masque et canaux du bloc suivant
constexpr std::uint32_t kWarmup = 3;
constexpr std::uint32_t kTimedRuns = 9;

// Conv 3 × 3 C → C et Relu (l'entrée de la transposée est une activation en Nhwc16, comme dans le bloc),
// ConvTranspose 4 × 4 de pas 2, PixelShuffle 2.
ModelBuilder ifblock_tail(std::int64_t c, std::int64_t h, std::int64_t w, bool half) {
  ModelBuilder m;
  const std::int32_t type = half ? lw::onnx::kFloat16 : lw::onnx::kFloat;
  m.input("x", {1, c, h, w}, type);
  add_weight(m, "w0", {c, c, 3, 3}, half, 71, 0.05F);
  add_weight(m, "b0", {c}, half, 72);
  add_weight(m, "wt", {c, kOut, 4, 4}, half, 73, 0.05F);
  add_weight(m, "bt", {kOut}, half, 74);
  m.node("Conv", {"x", "w0", "b0"}, {"c0"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c0"}, {"r0"});
  m.node("ConvTranspose", {"r0", "wt", "bt"}, {"t"},
         {attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})});
  m.node("DepthToSpace", {"t"}, {"y"}, {lw::test::attr_int("blocksize", 2)}).output("y", type);
  return m;
}

struct Way {
  std::string name;
  lw::OptimizeOptions options;
};

// Le programme aux meilleurs choix de l'autotuner, sa sortie vérifiée, puis la médiane de la somme de ses
// dispatchs ; le détail par nœud est écrit.
double timed(NetRig& rig, const DeviceProfile& profile, lw::Graph graph, const std::string& scope) {
  // Full : sans table ni mode, l'autotuner rend le candidat par défaut sans rien mesurer (TuneMode::Tables).
  // 24 passes d'échauffement, comme TunerOptions : moins laissait la carte mesurer à basse fréquence.
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 5, .repeats = 1, .mode = net::TuneMode::Full}, {});
  std::vector<net::KernelChoice> choices;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(net::candidates(graph, k, rig.target));
    choices.push_back(options.size() > 1 ? require_value(tuner.choose(graph, k, options, scope))
                                         : options[0]);
  }
  for (const std::string& line : tuner.decisions()) std::cout << "  " << line << '\n';
  const lw::Tensor& x = graph.tensors[graph.inputs[0]];
  const std::vector<lw::NamedValue> inputs{{"x", test_values(x.type, x.dims, 75)}};
  check_graph(rig, graph, inputs, {.rtol = 2e-2F, .atol = 1e-2F}, choices);

  net::Program program = require_value(net::lower(graph, choices, rig.target));
  auto engine = require_value(net::NetEngine::create(*rig.context, *rig.memory, *rig.pipelines, graph,
                                                     std::move(program), {.profile_dispatches = true}));
  if (!engine->profiling()) SKIP("pas d'horodatage sur " << rig.context->caps().device_name);
  Buffer input =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->input_bytes(0), MemoryUse::Device));
  Buffer output =
      require_value(Buffer::create(*rig.context, *rig.memory, engine->output_bytes(0), MemoryUse::Device));
  const BufferView in_view = input.view();
  const BufferView out_view = output.view();
  Recording* recording = require_value(engine->recording({&in_view, 1}, {&out_view, 1}));
  const auto run = [&] {
    require_ok(rig.context->submit(*recording));
    require_ok(rig.context->wait_on_host(recording->last_run(), std::chrono::seconds(60)));
    require_ok(engine->collect_profile(*recording));
  };
  for (std::uint32_t k = 0; k < kWarmup; ++k) run();
  engine->clear_profile();
  for (std::uint32_t k = 0; k < kTimedRuns; ++k) run();
  std::cout << net::format_node_profile(engine->node_profile()) << '\n';
  return engine->profile_report().total_ms;
}

}  // namespace

TEST_CASE("Banc : ConvTranspose d'IFBlock sans matrices coopératives", "[.transposee_banc]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  rig.target.matrix_first = false;
  DeviceProfile profile = profile_device(*rig.context);
  profile.target = rig.target;
  const std::vector<Way> ways{
      {"collecte", {}},
      {"phases", {.transpose_conv_channels = 256, .transpose_phases = true}},
      {"conv unique", {.transpose_conv_channels = 1024}},
  };
  // Le dernier en float : les blocs de RIFE gardés en FP32 (net/build.cpp), où Winograd ne s'offre pas.
  struct Shape {
    std::int64_t c, h, w;
    bool half = true;
  };
  for (const Shape s : {Shape{96, 34, 60}, Shape{128, 34, 60}, Shape{192, 34, 60}, Shape{128, 68, 120},
                        Shape{128, 34, 60, false}}) {
    std::cout << std::format("\n== C {} → {}, {} × {}, {}, {} ==\n", s.c, kOut, s.h, s.w,
                             s.half ? "float16" : "float", rig.context->caps().device_name);
    for (const Way& way : ways) {
      lw::Graph graph = require_value(lw::load_onnx(ifblock_tail(s.c, s.h, s.w, s.half).bytes()));
      require_ok(lw::infer_shapes(graph));
      (void)require_value(lw::optimize(graph, way.options));
      std::cout << std::format("-- {} : {} nœuds\n", way.name, graph.nodes.size());
      const double ms = timed(rig, profile, std::move(graph),
                              std::format("banc|{}|{}x{}x{}|{}", way.name, s.c, s.h, s.w, s.half));
      std::cout << std::format("-- {} : {:.3f} ms (somme des dispatchs, médiane de {})\n", way.name, ms,
                               kTimedRuns);
    }
  }
}

// Chaque candidat (direct, Winograd, en float et en fp16 empaqueté) d'une 3 × 3 C → C après une 1 × 1, des
// grandes grilles de SPAN et TemporalFix aux petites de RIFE, puis de la Conv unique d'une transposée C → 4 ×
// 52 : médianes de l'autotuner, nœud seul (la règle déduite sans matrices, tune/deduced.cpp).
TEST_CASE("Banc : candidats d'une 3 × 3 sans matrices coopératives", "[.wino_tuiles_banc]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  rig.target.matrix_units = false;
  rig.target.matrix_first = false;
  DeviceProfile profile = profile_device(*rig.context);
  profile.target = rig.target;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 7, .repeats = 1}, {});
  const auto bench = [&](const lw::Graph& graph, std::size_t node, const std::string& title) {
    std::cout << "\n== " << title << ", " << rig.context->caps().device_name << " ==\n";
    for (const net::KernelChoice& c : require_value(net::candidates(graph, node, rig.target))) {
      const net::Measured m = require_value(tuner.measure(graph, node, c));
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      std::cout << std::format("{:<22} {:<10} {:>10.1f} ± {:.1f} µs  {:016x}\n", c.variant, tuning,
                               m.median_us, m.spread_us, fingerprint(m.output));
    }
  };
  struct Square {
    std::int64_t c, h, w;
  };
  for (const Square s :
       {Square{64, 540, 960}, Square{32, 540, 960}, Square{64, 136, 240}, Square{128, 68, 120}}) {
    ModelBuilder m;
    m.input("x", {1, 3, s.h, s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.c, 3, 1, 1}, true, 91);
    add_weight(m, "w1", {s.c, s.c, 3, 3}, true, 92, 0.05F);
    add_weight(m, "w2", {3, s.c, 1, 1}, true, 93);
    // Une 1 × 1 derrière : la 3 × 3 écrit une activation interne en Nhwc16, comme dans un réseau.
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c1"}, {"r1"});
    m.node("Conv", {"r1", "w2"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    bench(graph, 1, std::format("3 × 3 {} → {}, {} × {}", s.c, s.c, s.h, s.w));
  }
  // Les 1 × 1 de SPAN : la Conv de fin de bloc sur la concaténation (256 → 64) et une porte (64 → 64).
  struct Pointwise {
    std::int64_t cin, cout, h, w;
  };
  for (const Pointwise s : {Pointwise{256, 64, 540, 960}, Pointwise{64, 64, 540, 960}}) {
    ModelBuilder m;
    m.input("x", {1, 3, s.h, s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.cin, 3, 1, 1}, true, 94);
    add_weight(m, "w1", {s.cout, s.cin, 1, 1}, true, 95, 0.05F);
    add_weight(m, "w2", {3, s.cout, 1, 1}, true, 96);
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w1"}, {"c1"}).node("Relu", {"c1"}, {"r1"});
    m.node("Conv", {"r1", "w2"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    bench(graph, 1, std::format("1 × 1 {} → {}, {} × {}", s.cin, s.cout, s.h, s.w));
  }
  lw::Graph graph = require_value(lw::load_onnx(ifblock_tail(128, 34, 60, true).bytes()));
  require_ok(lw::infer_shapes(graph));
  (void)require_value(lw::optimize(graph, {.transpose_conv_channels = 256}));
  bench(graph, 1, "transposée 128 → 4 × 52 en Conv unique, 34 × 60");
}

}  // namespace kirari::gpu::vk::test

namespace kirari::gpu::vk::test {

// Chaque candidat d'une 3 × 3 C → C sur matrices coopératives, des petites grilles de DistilDRBA (17 × 30,
// 192 canaux, dans son bloc le plus grossier) aux grandes de SPAN, avec les corps des blocs de RIFE 4.25 en
// 1080p (192 et 128 canaux en 60 × 34, 96 en 120 × 68, 64 en 240 × 136, 32 en 480 × 272) : médianes de
// l'autotuner, nœud seul, recettes par défaut du lecteur (jumeaux aux poids par tuiles compris). « lecteur »
// marque ce que le lecteur prend sans table ni cache (choix déduit, puis l'essai de l'abaissement) sous la
// porte stricte vérifiée (RIFE, DistilDRBA, TemporalFix : sommes en float, sans cN_wino d'abord), « span »
// hors d'elle.
TEST_CASE("Banc : candidats d'une 3 × 3 sur matrices coopératives", "[.coopmat_grilles_banc]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.matrix_units) SKIP("pas de matrices coopératives");
  DeviceProfile profile = profile_device(*rig.context);
  take_lowering_recipes(profile);
  (void)take_f16_dot2(profile, rig.context->caps().enabled.mixed_float_dot);
  rig.target = profile.target;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 7, .repeats = 1}, {});
  // Comme Autotuner::default_choice, la vérification supposée réussie.
  const auto played = [&](std::span<const net::KernelChoice> all, std::uint64_t pixels, std::uint32_t c,
                          bool strict) {
    std::vector<net::KernelChoice> kept;
    for (const net::KernelChoice& k : all)
      if (!strict || !net::low_precision(k) || k.variant == "coopmat_acc16") kept.push_back(k);
    const net::Target tried = net::lowering_trial_target(rig.target, {.strict = strict, .verify = true});
    return net::trial_choice(tried, net::deduced_choice(rig.target, kept, pixels, c, c), kept, pixels);
  };
  struct Square {
    std::int64_t c, h, w;
  };
  for (const Square s : {Square{192, 17, 30}, Square{192, 34, 60}, Square{128, 34, 60}, Square{96, 68, 120},
                         Square{64, 136, 240}, Square{32, 272, 480}, Square{64, 540, 960}}) {
    ModelBuilder m;
    m.input("x", {1, 3, s.h, s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.c, 3, 1, 1}, true, 91);
    add_weight(m, "w1", {s.c, s.c, 3, 3}, true, 92, 0.05F);
    add_weight(m, "w2", {3, s.c, 1, 1}, true, 93);
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1})}).node("Relu", {"c1"}, {"r1"});
    m.node("Conv", {"r1", "w2"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    std::cout << std::format("\n== 3 × 3 {} → {}, {} × {}, {} ==\n", s.c, s.c, s.h, s.w,
                             rig.context->caps().device_name);
    const std::vector<net::KernelChoice> all = require_value(net::candidates(graph, 1, rig.target));
    const auto pixels = static_cast<std::uint64_t>(s.h * s.w);
    const auto channels = static_cast<std::uint32_t>(s.c);
    const net::KernelChoice strict = played(all, pixels, channels, true);
    const net::KernelChoice loose = played(all, pixels, channels, false);
    // L'écart au noyau direct, rapporté à sa plus grande sortie : un temps ne vaut que pour une sortie juste.
    const auto direct = std::ranges::find(all, std::string("direct"), &net::KernelChoice::variant);
    REQUIRE(direct != all.end());
    const std::vector<float> truth = require_value(tuner.measure(graph, 1, *direct)).output;
    float peak = 0.0F;
    for (const float v : truth) peak = std::max(peak, std::abs(v));
    for (const net::KernelChoice& c : all) {
      const net::Measured r = require_value(tuner.measure(graph, 1, c));
      float worst = r.output.size() == truth.size() ? 0.0F : std::numeric_limits<float>::infinity();
      for (std::size_t i = 0; i < truth.size() && i < r.output.size(); ++i)
        worst = std::max(worst, std::abs(r.output[i] - truth[i]));
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      std::cout << std::format("{:<26} {:<22} {:>9.1f} ± {:.1f} µs  écart {:.2e}{}{}\n", c.variant, tuning,
                               r.median_us, r.spread_us, peak > 0.0F ? worst / peak : worst,
                               c == strict ? "  lecteur" : "", c == loose ? "  span" : "");
    }
  }
}

// Les 3 × 3 de pas 2 qui lisent du Nhwc16 (seconde Conv des têtes de bloc de RIFE 4.25 et de DistilDRBA en
// 1080p) : chaque candidat, tuiles à halo de pas 2 comprises, le choix du lecteur (porte stricte, le pas lu)
// et celui d'avant (sans tuile à halo de pas 2).
TEST_CASE("Banc : candidats d'une 3 × 3 de pas 2 sur matrices coopératives", "[.coopmat_pas2_banc]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.matrix_units) SKIP("pas de matrices coopératives");
  DeviceProfile profile = profile_device(*rig.context);
  take_lowering_recipes(profile);
  (void)take_f16_dot2(profile, rig.context->caps().enabled.mixed_float_dot);
  rig.target = profile.target;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 7, .repeats = 1}, {});
  // Comme Autotuner::default_choice, sous la porte stricte, la vérification supposée réussie.
  const auto played = [&](std::span<const net::KernelChoice> all, std::uint64_t pixels, std::uint32_t cin,
                          std::uint32_t cout, std::uint32_t stride) {
    std::vector<net::KernelChoice> kept;
    for (const net::KernelChoice& k : all)
      if (!net::low_precision(k) || k.variant == "coopmat_acc16") kept.push_back(k);
    const net::Target tried = net::lowering_trial_target(rig.target, {.strict = true, .verify = true});
    return net::trial_choice(tried, net::deduced_choice(rig.target, kept, pixels, cin, cout, 0, stride), kept,
                             pixels);
  };
  struct Head {
    std::int64_t cin, cout, h, w;  // sortie
  };
  for (const Head s : {Head{96, 192, 17, 30}, Head{96, 192, 34, 60}, Head{64, 128, 34, 60},
                       Head{48, 96, 68, 120}, Head{32, 64, 136, 240}, Head{16, 32, 272, 480}}) {
    ModelBuilder m;
    m.input("x", {1, 3, 2 * s.h, 2 * s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.cin, 3, 1, 1}, true, 94);
    add_weight(m, "w1", {s.cout, s.cin, 3, 3}, true, 95, 0.05F);
    add_weight(m, "w2", {3, s.cout, 1, 1}, true, 96);
    m.node("Conv", {"x", "w0"}, {"c0"});
    m.node("Conv", {"c0", "w1"}, {"c1"}, {attr_ints("pads", {1, 1, 1, 1}), attr_ints("strides", {2, 2})})
        .node("LeakyRelu", {"c1"}, {"r1"}, {attr_float("alpha", 0.2F)});
    m.node("Conv", {"r1", "w2"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    std::cout << std::format("\n== 3 × 3 pas 2, {} → {}, sortie {} × {}, {} ==\n", s.cin, s.cout, s.h, s.w,
                             rig.context->caps().device_name);
    const std::vector<net::KernelChoice> all = require_value(net::candidates(graph, 1, rig.target));
    const auto pixels = static_cast<std::uint64_t>(s.h * s.w);
    const auto cin = static_cast<std::uint32_t>(s.cin);
    const auto cout = static_cast<std::uint32_t>(s.cout);
    const net::KernelChoice now = played(all, pixels, cin, cout, 2);
    std::vector<net::KernelChoice> no_halo;
    for (const net::KernelChoice& c : all)
      if (c.tuning.size() < 5 || c.tuning[4] != 1 || !c.variant.starts_with("coopmat")) no_halo.push_back(c);
    const net::KernelChoice before = played(no_halo, pixels, cin, cout, 2);
    const auto direct = std::ranges::find(all, std::string("direct"), &net::KernelChoice::variant);
    REQUIRE(direct != all.end());
    const std::vector<float> truth = require_value(tuner.measure(graph, 1, *direct)).output;
    float peak = 0.0F;
    for (const float v : truth) peak = std::max(peak, std::abs(v));
    for (const net::KernelChoice& c : all) {
      const net::Measured r = require_value(tuner.measure(graph, 1, c));
      float worst = r.output.size() == truth.size() ? 0.0F : std::numeric_limits<float>::infinity();
      for (std::size_t i = 0; i < truth.size() && i < r.output.size(); ++i)
        worst = std::max(worst, std::abs(r.output[i] - truth[i]));
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      std::cout << std::format("{:<26} {:<22} {:>9.1f} ± {:.1f} µs  écart {:.2e}{}{}\n", c.variant, tuning,
                               r.median_us, r.spread_us, peak > 0.0F ? worst / peak : worst,
                               c == now ? "  lecteur" : "", c == before ? "  avant" : "");
    }
  }
}

}  // namespace kirari::gpu::vk::test

namespace kirari::gpu::vk::test {

// Chaque candidat des têtes de bloc de DistilDRBA en 1080p : une 3 × 3 de pas 2 qui lit l'entrée du graphe
// (NCHW, écrite par les colles) : 109 → 48 en 272 × 480 (bloc 2), 109 → 64 en 136 × 240 (bloc 1).
TEST_CASE("Banc : têtes de bloc de DistilDRBA", "[.drba_tetes_banc]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = profile_device(*rig.context);
  profile.target = rig.target;
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {},
                       {.warmup = 24, .passes = 7, .repeats = 1}, {});
  struct Head {
    std::int64_t cout, h, w;
  };
  for (const Head s : {Head{48, 272, 480}, Head{64, 136, 240}}) {
    ModelBuilder m;
    m.input("x", {1, 109, s.h, s.w}, lw::onnx::kFloat16);
    add_weight(m, "w0", {s.cout, 109, 3, 3}, true, 97, 0.05F);
    add_weight(m, "w1", {3, s.cout, 1, 1}, true, 98);
    m.node("Conv", {"x", "w0"}, {"c0"}, {attr_ints("pads", {1, 1, 1, 1}), attr_ints("strides", {2, 2})})
        .node("Relu", {"c0"}, {"r0"});
    m.node("Conv", {"r0", "w1"}, {"y"});
    m.output("y", lw::onnx::kFloat16);
    lw::Graph graph = require_value(lw::load_onnx(m.bytes()));
    require_ok(lw::infer_shapes(graph));
    (void)require_value(lw::optimize(graph));
    std::cout << std::format("\n== 3 × 3 pas 2, 109 → {}, sortie {} × {} ==\n", s.cout, s.h / 2, s.w / 2);
    for (const net::KernelChoice& c : require_value(net::candidates(graph, 0, rig.target))) {
      const net::Measured r = require_value(tuner.measure(graph, 0, c));
      std::string tuning;
      for (const std::uint32_t t : c.tuning) tuning += std::format("{},", t);
      std::cout << std::format("{:<26} {:<22} {:>9.1f} ± {:.1f} µs\n", c.variant, tuning, r.median_us,
                               r.spread_us);
    }
  }
}

}  // namespace kirari::gpu::vk::test
