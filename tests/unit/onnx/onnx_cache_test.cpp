// La découpe de l'encodeur de TemporalFix (onnx/onnx_cache.h) : sur un graphe en miniature, l'encodeur seul
// et la fenêtre qui lit les traits gardés, à pleine et à demi-taille, et leurs refus ; quand le vrai s2 est
// sur la machine (KIRARI_TFIX_MODEL_DIR), les deux modèles que le lecteur en dérive. Sans ce test, la découpe
// que TemporalFix sous Vulkan refait à chaque chargement n'était couverte que par les tests du backend CUDA.
#include "onnx/onnx_cache.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "onnx/model_source.h"
#include "onnx/onnx_frames.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"
#include "rife_fake.h"
#include "support.h"

#ifndef KIRARI_TFIX_MODEL_DIR
#define KIRARI_TFIX_MODEL_DIR ""
#endif

namespace kirari::onnx {
namespace {

using Names = std::vector<std::string>;
using Dims = std::vector<std::int64_t>;

constexpr std::string_view kSource = "/Reshape_1_output_0";
constexpr std::string_view kEncoded = "/encode/Resize_output_0";

// TemporalFix réduit à ce que la découpe touche : les sept images empilées (Reshape), l'encodeur (Conv puis
// Resize), un alignement qui lit leurs traits et une sortie qui relit aussi les images.
Bytes mini_temporal() {
  const std::string source(kSource);
  const std::string encoded(kEncoded);
  Bytes graph;
  const auto add = [&](const Bytes& n) { delimited(graph, 1, n); };
  add(node("/Reshape_1", "Reshape", {"input", "shape"}, {source}));
  add(node("/encode/Conv", "Conv", {source, "w_encode"}, {"/encode/Conv_output_0"}));
  add(node("/encode/Resize", "Resize", {"/encode/Conv_output_0"}, {encoded}));
  add(node("/align/Conv", "Conv", {encoded, "w_align"}, {"/align/Conv_output_0"}));
  add(node("/Add", "Add", {"/align/Conv_output_0", source}, {"output"}));
  delimited(graph, 2, text("mini_temporal"));
  const Bytes zeros(8, std::byte{0});
  delimited(graph, 5, tensor("shape", 7, 4, int64s({7, 3, 32, 32})));
  delimited(graph, 5, tensor("w_encode", 10, 4, zeros));
  delimited(graph, 5, tensor("w_align", 10, 4, zeros));
  delimited(graph, 11, value_info("input", 10, {1, 21, 32, 32}));
  delimited(graph, 12, value_info("output", 10, {1, 3, 32, 32}));
  Bytes out;
  integer(out, 1, 8);
  delimited(out, 7, graph);
  Bytes opset;
  integer(opset, 2, 18);
  delimited(out, 8, opset);
  return out;
}

Names input_names(const OnnxSummary& summary) {
  Names names;
  for (const OnnxInput& input : summary.inputs) names.push_back(input.name);
  return names;
}

Names op_types(const OnnxGraph& graph) {
  Names ops;
  for (const OnnxFullNode& n : graph.nodes) ops.push_back(n.op_type);
  return ops;
}

const OnnxFullNode* named(const OnnxGraph& graph, std::string_view name) {
  const auto found = std::ranges::find(graph.nodes, name, &OnnxFullNode::name);
  return found == graph.nodes.end() ? nullptr : &*found;
}

Names feature_names(const EncoderCache& cache) {
  Names names;
  for (int k = 0; k < cache.frames; ++k) names.push_back(feature_input_name(cache.features, k));
  return names;
}

TEST_CASE("Cache de l'encodeur : l'encodeur seul lit une image et rend ses traits", "[onnx][tfix_cache]") {
  const Bytes model = mini_temporal();

  SECTION("Pleine taille") {
    const auto encoder = cached_encoder(model, EncoderCache{});
    INFO((encoder ? std::string() : encoder.error().detail));
    REQUIRE(encoder);
    const auto summary = scan_onnx(*encoder);
    REQUIRE(summary);
    REQUIRE(summary->inputs.size() == 1);
    CHECK(summary->inputs[0].name == "input");
    CHECK(summary->inputs[0].dims == Dims{1, 3, -1, -1});
    const auto graph = read_onnx_graph(*encoder);
    REQUIRE(graph);
    CHECK(graph->outputs == Names{std::string(kEncoded)});
    // Le Reshape des sept images et tout ce qui suit l'encodeur sont partis.
    CHECK(op_types(*graph) == Names{"Conv", "Resize"});
    CHECK(graph->nodes[0].inputs[0] == "input");
  }

  SECTION("Demi-taille : moyenne 2 × 2 avant, DepthToSpace après") {
    const auto encoder = cached_encoder(model, EncoderCache{.half = true});
    INFO((encoder ? std::string() : encoder.error().detail));
    REQUIRE(encoder);
    const auto summary = scan_onnx(*encoder);
    REQUIRE(summary);
    CHECK(input_names(*summary) == Names{"input"});
    const auto graph = read_onnx_graph(*encoder);
    REQUIRE(graph);
    CHECK(op_types(*graph) == Names{"AveragePool", "Conv", "Resize", "DepthToSpace"});
    CHECK(graph->nodes[0].inputs == Names{"input"});
    CHECK(graph->nodes[1].inputs[0] == graph->nodes[0].outputs[0]);
    const OnnxFullNode& depth = graph->nodes.back();
    CHECK(depth.inputs == Names{std::string(kEncoded)});
    CHECK(graph->outputs == depth.outputs);
    const auto* block = depth.attribute("blocksize");
    REQUIRE(block != nullptr);
    CHECK(block->integer == 2);
  }
}

TEST_CASE("Cache de l'encodeur : la fenêtre lit les traits gardés et n'encode plus", "[onnx][tfix_cache]") {
  const Bytes model = mini_temporal();

  SECTION("Pleine taille") {
    const EncoderCache cache{};
    const auto window = with_cached_encoder(model, cache);
    INFO((window ? std::string() : window.error().detail));
    REQUIRE(window);
    const auto summary = scan_onnx(*window);
    REQUIRE(summary);
    Names expected{"input"};
    std::ranges::copy(feature_names(cache), std::back_inserter(expected));
    CHECK(input_names(*summary) == expected);
    for (std::size_t k = 1; k < summary->inputs.size(); ++k)
      CHECK(summary->inputs[k].dims == Dims{1, cache.channels, -1, -1});
    const auto graph = read_onnx_graph(*window);
    REQUIRE(graph);
    CHECK(graph->outputs == Names{"output"});
    CHECK(named(*graph, "/encode/Conv") == nullptr);
    CHECK(named(*graph, "/encode/Resize") == nullptr);
    const auto* concat = named(*graph, "kirari_cache_concat");
    REQUIRE(concat != nullptr);
    CHECK(concat->inputs == feature_names(cache));
    const auto* axis = concat->attribute("axis");
    REQUIRE(axis != nullptr);
    CHECK(axis->integer == 0);
    const auto* align = named(*graph, "/align/Conv");
    REQUIRE(align != nullptr);
    CHECK(align->inputs[0] == concat->outputs[0]);
    // La sortie relit toujours les images d'origine.
    CHECK(named(*graph, "/Reshape_1") != nullptr);
  }

  SECTION("Demi-taille : un quart des canaux par entrée, remis en place par SpaceToDepth") {
    const EncoderCache cache{.half = true};
    const auto window = with_cached_encoder(model, cache);
    INFO((window ? std::string() : window.error().detail));
    REQUIRE(window);
    const auto summary = scan_onnx(*window);
    REQUIRE(summary);
    REQUIRE(summary->inputs.size() == 1 + static_cast<std::size_t>(cache.frames));
    for (std::size_t k = 1; k < summary->inputs.size(); ++k)
      CHECK(summary->inputs[k].dims == Dims{1, cache.channels / 4, -1, -1});
    const auto graph = read_onnx_graph(*window);
    REQUIRE(graph);
    const auto spaces = std::ranges::count(op_types(*graph), std::string("SpaceToDepth"));
    CHECK(spaces == cache.frames);
    const auto* concat = named(*graph, "kirari_cache_concat");
    REQUIRE(concat != nullptr);
    REQUIRE(concat->inputs.size() == static_cast<std::size_t>(cache.frames));
    for (int k = 0; k < cache.frames; ++k) {
      const auto* space = named(*graph, concat->inputs[static_cast<std::size_t>(k)]);
      REQUIRE(space != nullptr);
      CHECK(space->op_type == "SpaceToDepth");
      CHECK(space->inputs == Names{feature_input_name(cache.features, k)});
    }
    CHECK(named(*graph, "/encode/Conv") == nullptr);
  }
}

TEST_CASE("Cache de l'encodeur : refus", "[onnx][tfix_cache]") {
  const Bytes model = mini_temporal();
  // Demi-taille : les traits se rangent par quatre canaux.
  CHECK(test::refusal(cached_encoder(model, EncoderCache{.channels = 6, .half = true})) ==
        RefusalCode::FieldOutOfRange);
  CHECK(test::refusal(with_cached_encoder(model, EncoderCache{.frames = 0})) == RefusalCode::FieldOutOfRange);
  // Un graphe où rien ne lit l'entrée ou la sortie attendue de l'encodeur : un autre export.
  CHECK(test::refusal(cached_encoder(model, EncoderCache{.source = "/absent"})) == RefusalCode::FieldMissing);
  CHECK(test::refusal(with_cached_encoder(model, EncoderCache{.encoded = "/absent"})) ==
        RefusalCode::FieldMissing);
  // Une fenêtre déjà découpée a ses entrées de traits : la redécouper les doublerait.
  const auto window = with_cached_encoder(model, EncoderCache{});
  REQUIRE(window);
  CHECK(test::refusal(with_cached_encoder(*window, EncoderCache{})) == RefusalCode::FormatUnsupported);
  const Bytes garbage(16, std::byte{0xFF});
  CHECK(test::refusal(cached_encoder(garbage, EncoderCache{})) == RefusalCode::ModelUnreadable);
}

TEST_CASE("Cache de l'encodeur : les deux modèles du lecteur se dérivent du vrai TemporalFix",
          "[onnx][tfix_cache]") {
  const auto file = std::filesystem::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s2_v1_op18_fp16.onnx";
  if (std::string_view(KIRARI_TFIX_MODEL_DIR).empty() || !std::filesystem::exists(file))
    SKIP("TemporalFix s2 absent");
  const auto bytes = read_onnx_bytes(file);
  REQUIRE(bytes);
  for (const bool half : {false, true}) {
    INFO((half ? "demi-taille" : "pleine taille"));
    const EncoderCache cache{.half = half};
    const auto encoder = cached_encoder(*bytes, cache);
    INFO((encoder ? std::string() : encoder.error().detail));
    REQUIRE(encoder);
    const auto encoder_inputs = scan_onnx(*encoder);
    REQUIRE(encoder_inputs);
    REQUIRE(encoder_inputs->inputs.size() == 1);
    CHECK(encoder_inputs->inputs[0].dims == Dims{1, 3, -1, -1});

    const auto frames = with_frame_inputs(*bytes, FrameSplit{.half = half});
    REQUIRE(frames);
    const auto frame_inputs = scan_onnx(*frames);
    REQUIRE(frame_inputs);
    const auto window = with_cached_encoder(*frames, cache);
    INFO((window ? std::string() : window.error().detail));
    REQUIRE(window);
    const auto window_inputs = scan_onnx(*window);
    REQUIRE(window_inputs);
    CHECK(window_inputs->inputs.size() ==
          frame_inputs->inputs.size() + static_cast<std::size_t>(cache.frames));
    CHECK(window_inputs->inputs.back().dims == Dims{1, feature_channels(cache), -1, -1});
    // Chaque image n'est encodée qu'une fois : aucun nœud de l'encodeur ne reste dans la fenêtre.
    const auto graph = read_onnx_graph(*window);
    REQUIRE(graph);
    CHECK(std::ranges::none_of(graph->nodes,
                               [](const OnnxFullNode& n) { return n.name.starts_with("/encode/"); }));
  }
}

}  // namespace
}  // namespace kirari::onnx
