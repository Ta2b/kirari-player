// La paire de GMFSS pour le FeatureNet et le MetricNet natifs (onnx/gmfss_pair_split.h,
// onnx/gmfss_pair_native.h) : le manifeste relu et ses refus, sa dérivation, la vérification de deux réseaux
// écrits à la main, et sur la paire exportée quand elle est là (KIRARI_RIFE_MODEL_DIR) : les réseaux lus.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/scratch_dir.h"
#include "onnx/gmfss_pair_native.h"
#include "onnx/gmfss_pair_split.h"
#include "onnx/model_source.h"

#ifndef KIRARI_RIFE_MODEL_DIR
#define KIRARI_RIFE_MODEL_DIR ""
#endif

namespace kirari::onnx {
namespace {

const std::string kDigest(64, 'b');

GmfssGridConv conv(int cin, int cout, int stride = 1) {
  return {.cin = cin,
          .cout = cout,
          .stride = stride,
          .weights = std::vector<float>(9U * static_cast<std::size_t>(cin * cout), 0.25F),
          .bias = std::vector<float>(static_cast<std::size_t>(cout), 0.0F)};
}

GmfssPairManifest manifest() {
  return {.height = 384, .width = 640, .pieces = {"pair.onnx"}, .sizes = {10}, .digests = {kDigest}};
}

// Le FeatureNet (l'image, ses trois sorties, puis les tenseurs des blocs) et le MetricNet (l'entrée, la
// sortie, une somme), au plus court.
GmfssPairNets small_nets() {
  GmfssPairNets nets;
  nets.features.tensors = {{kGmfssFullLevel, 16}, {0, 64}, {1, 128}, {2, 192}};
  nets.features.steps.push_back({.conv = conv(3, 64, 2), .from = 0, .to = 1});
  nets.features.steps.push_back({.conv = conv(64, 128, 2), .from = 1, .to = 2});
  nets.features.steps.push_back({.conv = conv(128, 192, 2), .from = 2, .to = 3});
  nets.metric.tensors = {{0, 16}, {0, 8}, {0, 64}, {0, 64}};
  nets.metric.steps.push_back({.conv = conv(14, 64), .from = 0, .to = 2});
  nets.metric.steps.push_back({.conv = conv(64, 64), .from = 2, .skip = 2, .to = 3});
  nets.metric.steps.push_back({.conv = conv(64, 2), .from = 3, .to = 1});
  return nets;
}

}  // namespace

TEST_CASE("GMFSS natif : le manifeste de la paire se relit, un manifeste abîmé est refusé", "[onnx][gmfss]") {
  const GmfssPairManifest m = manifest();
  const std::string text = format_gmfss_pair_manifest(m);
  const auto parsed = parse_gmfss_pair_manifest(text);
  REQUIRE(parsed);
  CHECK(parsed->height == 384);
  CHECK(parsed->width == 640);
  CHECK(parsed->pieces == m.pieces);
  CHECK(parsed->digests == m.digests);
  CHECK(is_gmfss_pair_manifest("a/b-natif2.gmfsspair"));
  CHECK_FALSE(is_gmfss_pair_manifest("a/b.gmfssfused"));

  const auto without = [&](std::string_view line) {
    std::string cut = text;
    const std::size_t at = cut.find(line);
    REQUIRE(at != std::string::npos);
    cut.erase(at, cut.find('\n', at) + 1 - at);
    return cut;
  };
  CHECK_FALSE(parse_gmfss_pair_manifest(without("piece pair.onnx")));                // la paire manque
  CHECK_FALSE(parse_gmfss_pair_manifest(text + "piece de-trop.onnx\n"));             // un morceau de trop
  CHECK_FALSE(parse_gmfss_pair_manifest(text + "inconnu 1\n"));                      // champ inconnu
  CHECK_FALSE(parse_gmfss_pair_manifest(without("piece pair.onnx") + "piece .\n"));  // pas un fichier
  // La première version, qui nommait un flot pour TensorRT, n'est plus lue : le manifeste se refait.
  std::string first = text;
  first.replace(first.find(" 2\n"), 3, " 1\n");
  CHECK_FALSE(parse_gmfss_pair_manifest(first));
  GmfssPairManifest odd = m;
  odd.width = 630;
  CHECK_FALSE(parse_gmfss_pair_manifest(format_gmfss_pair_manifest(odd)));  // pas un multiple de 32
  CHECK(parsed->motion_height == 0);                                        // sans mouvement réduit

  // Le mouvement réduit (en 720p) se relit ; plus grand que la fusion ou hors des multiples de 32, refusé.
  GmfssPairManifest reduced = m;
  reduced.motion_height = 256;
  reduced.motion_width = 448;
  const auto again = parse_gmfss_pair_manifest(format_gmfss_pair_manifest(reduced));
  REQUIRE(again);
  CHECK(again->motion_height == 256);
  CHECK(again->motion_width == 448);
  reduced.motion_height = 416;
  CHECK_FALSE(parse_gmfss_pair_manifest(format_gmfss_pair_manifest(reduced)));
  reduced.motion_height = 250;
  CHECK_FALSE(parse_gmfss_pair_manifest(format_gmfss_pair_manifest(reduced)));
}

TEST_CASE("GMFSS natif : les réseaux de la paire se vérifient, leurs fautes sont refusées", "[onnx][gmfss]") {
  CHECK(gmfss_pair_check(small_nets()));

  GmfssPairNets same_size = small_nets();
  same_size.features.steps[0].conv.stride = 1;  // l'image ne se lit qu'en pas 2
  CHECK_FALSE(gmfss_pair_check(same_size));

  GmfssPairNets unwritten = small_nets();
  unwritten.features.steps.pop_back();  // source_3 jamais écrite
  CHECK_FALSE(gmfss_pair_check(unwritten));

  GmfssPairNets skip = small_nets();
  skip.metric.tensors[2].channels = 48;  // plus étroit que la convolution qui l'écrit
  CHECK_FALSE(gmfss_pair_check(skip));

  GmfssPairNets wide = small_nets();
  wide.metric.tensors[1].channels = 16;  // la sortie du MetricNet : 8 canaux
  CHECK_FALSE(gmfss_pair_check(wide));
}

TEST_CASE("GMFSS natif : le manifeste se dérive à côté de la paire, l'ancien flot s'efface",
          "[onnx][gmfss]") {
  const std::filesystem::path dir =
      kirari::test::scratch_root() / std::format("kirari-gmfss-pair-{}", std::random_device{}());
  std::filesystem::create_directories(dir);
  const std::filesystem::path pair = dir / "pair-640x384-0123456789abcdef.onnx";
  std::ofstream(pair, std::ios::binary) << "poids";
  const std::filesystem::path old_flow = dir / "pair-640x384-0123456789abcdef-natif1-384x640-aaaa-flow.onnx";
  std::ofstream(old_flow, std::ios::binary) << "flot";
  const auto derived = derive_gmfss_pair(pair, 384, 640);
  REQUIRE(derived);
  CHECK(derived->parent_path() == dir);
  CHECK_FALSE(std::filesystem::exists(old_flow));
  // Lu dans sa portée : un fichier encore ouvert empêche remove_all sous Windows.
  const std::string text = [&] {
    std::ifstream in(*derived);
    return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  }();
  const auto parsed = parse_gmfss_pair_manifest(text);
  REQUIRE(parsed);
  CHECK(parsed->pieces == std::vector<std::string>{"pair-640x384-0123456789abcdef.onnx"});
  CHECK(parsed->sizes == std::vector<std::uint64_t>{5});
  // Déjà là et intact : gardé tel quel.
  const auto again = derive_gmfss_pair(pair, 384, 640);
  REQUIRE(again);
  CHECK(*again == *derived);
  CHECK_FALSE(derive_gmfss_pair(pair, 380, 640));  // pas un multiple de 32
  std::filesystem::remove_all(dir);
}

TEST_CASE("GMFSS natif : la paire exportée se lit", "[onnx][gmfss]") {
  const std::filesystem::path dir(KIRARI_RIFE_MODEL_DIR);
  const std::filesystem::path pair = dir / "gmfss_fortuna_union_pair.onnx";
  CAPTURE(pair);
  if (std::string(KIRARI_RIFE_MODEL_DIR).empty() || !std::filesystem::is_regular_file(pair))
    SKIP("paire GMFSS absente de KIRARI_RIFE_MODEL_DIR");
  const auto bytes = read_onnx_bytes(pair);
  REQUIRE(bytes);
  const auto nets = gmfss_pair_nets(*bytes);
  REQUIRE(nets);
  CHECK(nets->features.steps.size() == 6);  // trois blocs de deux convolutions
  CHECK(nets->metric.steps.size() == 5);    // metric_in, trois résiduels, metric_out
  CHECK(nets->features.steps[0].conv.stride == 2);
}

}  // namespace kirari::onnx
