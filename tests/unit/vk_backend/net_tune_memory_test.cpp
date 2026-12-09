// Mémoire de l'hôte pendant l'autotuner entier (TuneMode::Full, --vk-autotune) : les pipelines de chaque
// variante chronométrée sont rendus après sa couche, sans passer par le cache du backend. Gardés, ils
// faisaient monter la mémoire vive d'environ 6 Mo par pipeline sous lavapipe (SPAN b8f64 : 1 Gio pour
// 174 pipelines), et la chaîne entière au-delà de 35 Gio sur une RTX 4070 Ti.
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;

namespace {

#if defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define KIRARI_TEST_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define KIRARI_TEST_SANITIZED 1
#endif

// La mémoire vive du processus (VmRSS), en octets ; rien hors Linux, ni sous TSan ou ASan, dont la mémoire
// fantôme et la quarantaine font monter VmRSS sans rien garder (+57 Mo sous TSan, CI tsan-pr).
std::optional<std::uint64_t> resident_bytes() {
#if !defined(KIRARI_TEST_SANITIZED)
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.starts_with("VmRSS:")) return std::stoull(line.substr(6)) * 1024;
  }
#endif
  return std::nullopt;
}

// Une suite de Conv 3 × 3 aux canaux tous différents : chaque couche a ses propres pipelines.
kirari::lower::Graph conv_chain() {
  const std::vector<std::int64_t> channels{8, 16, 24, 32, 40, 28, 20, 12, 36, 44, 8};
  kirari::lower::test::ModelBuilder m;
  m.input("x0", {1, channels.front(), 16, 16});
  for (std::size_t k = 0; k + 1 < channels.size(); ++k) {
    const std::int64_t in = channels[k];
    const std::int64_t out = channels[k + 1];
    const std::string w = std::format("w{}", k);
    const std::string x = std::format("x{}", k);
    const std::string y = std::format("x{}", k + 1);
    m.weight(w, {out, in, 3, 3}, std::vector<float>(static_cast<std::size_t>(out * in * 9), 0.02F));
    m.node("Conv", {x, w}, {y}, {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  }
  m.output(std::format("x{}", channels.size() - 1));
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

}  // namespace

TEST_CASE("Autotuner entier : pipelines d'essai rendus après chaque couche", "[vk_backend][autotune]") {
  NetRig rig = make_net_rig();
  const DeviceProfile profile = profile_device(*rig.context);
  const kirari::lower::Graph graph = conv_chain();
  const net::TunerOptions full{
      .warmup = 1, .passes = 2, .repeats = 1, .keep_within = 1e9, .mode = net::TuneMode::Full};
  net::Autotuner tuner(*rig.context, *rig.memory, *rig.pipelines, profile, {}, full);
  std::optional<std::uint64_t> after_first;
  std::size_t layers = 0;
  std::size_t probed = 0;
  for (std::size_t node = 0; node < graph.nodes.size(); ++node) {
    const auto options = require_value(net::candidates(graph, node, profile.target));
    if (options.size() < 2) continue;
    INFO(std::format("nœud {} : {} candidats", node, options.size()));
    (void)require_value(tuner.choose(graph, node, options, "memoire"));
    ++layers;
    probed += options.size();
    // Rien ne reste des variantes chronométrées : ni pipeline d'essai, ni pipeline dans le cache du backend,
    // que le moteur et le fichier des pipelines gardent.
    CHECK(tuner.trial_pipelines() == 0);
    CHECK(rig.pipelines->size() == 0);
    if (layers == 1) after_first = resident_bytes();
  }
  REQUIRE(layers >= 8);
  CHECK(tuner.measured() == layers);
  CHECK(tuner.timings() >= probed);
  // La mémoire vive après la dernière couche reste à celle d'après la première, à une marge près (tas,
  // blocs de l'allocateur) : les pipelines gardés y ajoutaient près de 1 Mo chacun sous lavapipe, même pour
  // ces petites couches.
  const std::optional<std::uint64_t> after_last = resident_bytes();
  if (after_first && after_last) {
    INFO(std::format("{} couches, {} candidats : {} Mo après la première, {} Mo après la dernière", layers,
                     probed, *after_first >> 20U, *after_last >> 20U));
    CHECK(*after_last <= *after_first + (std::uint64_t{32} << 20U));
  }
}
