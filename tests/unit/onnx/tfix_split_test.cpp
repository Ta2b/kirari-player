// Split of TemporalFix into five pieces (onnx/tfix_split.h): the manifest and its refusals, a miniature
// TemporalFix recognized and split, and, when the player's models are on the machine (KIRARI_TFIX_MODEL_DIR),
// the recognition and split of the real s1, s2 and s3, and their pieces read for the native kernels
// (--tfix-native).
#include "onnx/tfix_split.h"

#include <array>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/spec/tfix_fused.h"
#include "onnx/model_source.h"
#include "onnx/onnx_split.h"
#include "onnx/rife_native.h"
#include "rife_fake.h"
#include "support.h"

#ifndef KIRARI_TFIX_MODEL_DIR
#define KIRARI_TFIX_MODEL_DIR ""
#endif

namespace kirari::onnx {
namespace {

TEST_CASE("The manifest of the fused TemporalFix is read back", "[onnx][tfix_fused]") {
  const TfixFusedManifest window{.role = TfixRole::Window,
                                 .height = 540,
                                 .width = 960,
                                 .half = true,
                                 .pieces = {"a-bloc0.onnx", "a-bloc1.onnx", "a-bloc2.onnx", "a-conf.onnx"},
                                 .sizes = {1, 2, 3, 4},
                                 .digests = {}};
  const auto read = parse_tfix_manifest(format_tfix_manifest(window));
  REQUIRE(read);
  CHECK(read->role == TfixRole::Window);
  CHECK(read->height == 540);
  CHECK(read->width == 960);
  CHECK(read->half);
  CHECK(read->pieces == window.pieces);
  CHECK(read->sizes == window.sizes);

  TfixFusedManifest encoder = window;
  encoder.role = TfixRole::Encoder;
  CHECK_FALSE(parse_tfix_manifest(format_tfix_manifest(encoder)));  // one piece expected, four given
  encoder.pieces = {"a-encode.onnx"};
  encoder.sizes = {9};
  CHECK(parse_tfix_manifest(format_tfix_manifest(encoder)));
  TfixFusedManifest odd = window;
  odd.height = 541;
  CHECK_FALSE(parse_tfix_manifest(format_tfix_manifest(odd)));
  CHECK_FALSE(parse_tfix_manifest("kirari-tfix-fused 1\nrole window\nsize 540 960\n"));
  CHECK_FALSE(parse_tfix_manifest(format_tfix_manifest(window) + "unknown 1\n"));
  CHECK(is_tfix_fused_manifest("x/m.tfixfused"));
}

TEST_CASE("TemporalFix: an export that is not in FP16 is refused before splitting", "[onnx][tfix_fused]") {
  // The pieces are cut in FP16: an FP32 export would give inputs of the wrong type.
  const std::string fp32 = test::onnx({.inputs = {{.elem_type = 1}}});
  CHECK(test::refusal(analyze_tfix(test::as_bytes(fp32))) == RefusalCode::InputMismatch);
  // In FP16, the refusal comes from the graph, which is not TemporalFix's.
  const std::string fp16 = test::onnx({});
  const auto other = analyze_tfix(test::as_bytes(fp16));
  REQUIRE_FALSE(other);
  CHECK(other.error().code != RefusalCode::InputMismatch);
}

// A miniature TemporalFix: the names, operators, constants and attributes the analysis recognizes, without
// its weights; each piece is a chain of convolutions from the input boundary to the output one. Without it,
// the split was only covered on a machine that has the real models.
struct FakeTfix {
  int blocks = kernels::kTfixLevels;
  std::size_t first_concat = 5;  // inputs of block 0's Concat
  std::size_t conf_concat = 9;   // inputs of the head's Concat
  int grids = 5;                 // GridSample
  float sub_6 = 0.60009765625F;  // constant of the blend
  std::string resize_mode = "linear";
  std::int64_t align_corners = 0;
  bool fp32 = false;
  bool uniform_blur = false;  // 1/25 everywhere in place of the binomial kernel
};

Bytes fake_tfix(const FakeTfix& f) {
  Bytes graph;
  const auto add = [&](const Bytes& n) { delimited(graph, 1, n); };
  const auto f32 = [](std::span<const float> values) {
    Bytes raw(values.size() * 4);
    std::memcpy(raw.data(), values.data(), raw.size());
    return raw;
  };
  delimited(graph, 5, tensor("w", 1, 1, floats({0.0F})));
  delimited(graph, 5, tensor("scales", 1, 4, floats({1.0F, 1.0F, 2.0F, 2.0F})));
  const std::vector<Attr> linear{
      {.name = "mode", .str = f.resize_mode, .is_text = true},
      {.name = "coordinate_transformation_mode", .str = "half_pixel", .is_text = true}};
  const auto conv = [&](const std::string& name, const std::string& in) {
    add(node(name, "Conv", {in, "w"}, {name + "_output_0"}));
    return name + "_output_0";
  };
  const auto concat = [&](const std::string& name, std::size_t arity) {
    add(node(name, "Concat", std::vector<std::string>(arity, "x"), {name + "_output_0"},
             {{.name = "axis", .num = 1}}));
    return name + "_output_0";
  };
  // The encoder: Reshape, convolutions, ×2 Resize.
  add(node("/Reshape_1", "Reshape", {"x", "w"}, {"/Reshape_1_output_0"}));
  const std::string proj = conv("/encode/proj/Conv", conv("/encode/cnn0/Conv", "/Reshape_1_output_0"));
  add(node("/encode/Resize", "Resize", {proj, "", "scales"}, {"/encode/Resize_output_0"}, linear));
  // The flow blocks: input Concat, then conv0 … out_conv.
  for (int b = 0; b < f.blocks; ++b) {
    const std::string prefix = std::format("/aligner/blocks.{}/", b);
    const std::string in = concat(prefix + "Concat", b == 0 ? f.first_concat : 2);
    conv(prefix + "out_conv/Conv", conv(prefix + "conv0/conv0.0/conv0.0.0/Conv", in));
  }
  // The confidence head.
  const std::string head = concat("/conf_head/Concat", f.conf_concat);
  conv("/conf_head/net/net.2/Conv", conv("/conf_head/net/net.0/net.0.0/Conv", head));
  // The times of the supports and the constants of the blend.
  delimited(graph, 5, tensor("times", 1, kernels::kTfixSupports, f32(kernels::kTfixTime)));
  add(node("/Expand", "Expand", {"times", "w"}, {"/Expand_output_0"}));
  const std::pair<const char*, float> mix[] = {
      {"/Sub_6", f.sub_6}, {"/Mul_16", 12.0F}, {"/Add_7", 1.0F}, {"/Add_8", 0.5F}, {"/Mul_19", 4.0F}};
  for (const auto& [name, value] : mix) {
    const std::string constant = std::string(name) + "_c";
    delimited(graph, 5, tensor(constant, 1, 1, f32(std::span(&value, 1))));
    add(node(name, std::string(name).substr(1, 3), {"x", constant}, {std::string(name) + "_output_0"}));
  }
  // The blurs before the reductions: one 5 × 5 kernel per channel.
  std::array<float, 25> blur{};
  constexpr std::array<float, 5> kTaps{1.0F, 4.0F, 6.0F, 4.0F, 1.0F};
  for (std::size_t i = 0; i < blur.size(); ++i)
    blur[i] = f.uniform_blur ? 1.0F / 25.0F : kTaps[i / 5] * kTaps[i % 5] / 256.0F;
  delimited(graph, 5, tensor_dims("blur", {1, 1, 5, 5}, f32(blur)));
  for (const char* name : {"/aligner/Conv", "/aligner/Conv_1", "/aligner/Conv_2", "/aligner/Conv_3", "/Conv",
                           "/Conv_1", "/Conv_2", "/Conv_3"})
    add(node(name, "Conv", {"x", "blur"}, {std::string(name) + "_output_0"}));
  for (int g = 0; g < f.grids; ++g) {
    add(node(std::format("/GridSample_{}", g), "GridSample", {"x", "x"}, {std::format("/grid_{}", g)},
             {{.name = "mode", .str = "bilinear", .is_text = true},
              {.name = "align_corners", .num = f.align_corners}}));
  }
  delimited(graph, 11, value_info("x", f.fp32 ? 1 : 10, {1, 3, 68, 120}));
  delimited(graph, 12, value_info("/conf_head/net/net.2/Conv_output_0", 10, {}));
  Bytes model;
  integer(model, 1, 9);
  delimited(model, 7, graph);
  Bytes opset;
  integer(opset, 2, 18);
  delimited(model, 8, opset);
  return model;
}

TEST_CASE("Miniature TemporalFix: recognized, split into five pieces, each deviation refused",
          "[onnx][tfix_fused]") {
  const Bytes model = fake_tfix({});
  const auto split = analyze_tfix(model);
  REQUIRE(split);
  CHECK(split->block_input == std::vector<std::string>{"/aligner/blocks.0/Concat_output_0",
                                                       "/aligner/blocks.1/Concat_output_0",
                                                       "/aligner/blocks.2/Concat_output_0"});
  CHECK(split->block_output.size() == 3);
  CHECK(split->block_output[2] == "/aligner/blocks.2/out_conv/Conv_output_0");

  const auto window = split_tfix(model, *split, TfixRole::Window, 68, 120);
  REQUIRE(window);
  REQUIRE(window->size() == 4);
  const char* names[] = {"bloc0", "bloc1", "bloc2", "conf"};
  for (std::size_t i = 0; i < 4; ++i) {
    INFO((*window)[i].name);
    CHECK((*window)[i].name == names[i]);
    const auto piece = read_onnx_graph((*window)[i].model);
    REQUIRE(piece);
    CHECK(piece->nodes.size() == 2);  // the two convolutions, neither the Concat nor what follows
    const auto inputs = scan_onnx((*window)[i].model);
    REQUIRE(inputs);
    REQUIRE(inputs->inputs.size() == 1);
    CHECK(inputs->inputs[0].dims.front() == kernels::kTfixSupports);
  }
  const auto encoder = split_tfix(model, *split, TfixRole::Encoder, 68, 120);
  REQUIRE(encoder);
  REQUIRE(encoder->size() == 1);
  const auto encode = scan_onnx((*encoder)[0].model);
  REQUIRE(encode);
  CHECK(encode->inputs[0].dims == std::vector<std::int64_t>{1, kernels::kTfixImage, 68, 120});
  CHECK(read_onnx_graph((*encoder)[0].model)->outputs == std::vector<std::string>{"/encode/Resize_output_0"});
  CHECK(test::refusal(split_tfix(model, *split, TfixRole::Window, 67, 120)) == RefusalCode::ShapeInvalid);

  // Each link the kernels hard-code: a deviation, a refusal that names it.
  const auto refused = [](const FakeTfix& f, std::string_view what) {
    const auto got = analyze_tfix(fake_tfix(f));
    REQUIRE_FALSE(got);
    INFO(got.error().detail);
    CHECK(got.error().detail.find(what) != std::string::npos);
  };
  refused({.blocks = 4}, "more than three blocks");
  refused({.blocks = 2}, "block 2");
  refused({.first_concat = 4}, "block 0: input Concat");
  refused({.conf_concat = 8}, "confidence head");
  refused({.grids = 4}, "4 GridSample");
  refused({.sub_6 = 0.6F}, "/Sub_6");
  refused({.resize_mode = "nearest"}, "Resize");
  refused({.align_corners = 1}, "GridSample other");
  refused({.uniform_blur = true}, "blur other");
  CHECK(test::refusal(analyze_tfix(fake_tfix({.fp32 = true}))) == RefusalCode::InputMismatch);
}

TEST_CASE("The TemporalFix models of the catalog split into pieces", "[onnx][onnx][tfix_fused]") {
  const std::filesystem::path dir = std::filesystem::path(KIRARI_TFIX_MODEL_DIR);
  bool any = false;
  for (const std::string_view file :
       {"temporalfix_s1_v1.1_op18_fp16.onnx", "temporalfix_s2_v1_op18_fp16.onnx",
        "temporalfix_s3_v1_op18_fp16.onnx"}) {
    const std::filesystem::path path = dir / file;
    if (std::string_view(KIRARI_TFIX_MODEL_DIR).empty() || !std::filesystem::is_regular_file(path)) continue;
    any = true;
    INFO(path.string());
    auto bytes = read_onnx_bytes(path);
    REQUIRE(bytes);
    const auto split = analyze_tfix(*bytes);
    REQUIRE(split);
    const auto window = split_tfix(*bytes, *split, TfixRole::Window, 68, 120);
    REQUIRE(window);
    CHECK(window->size() == 4);
    const auto encoder = split_tfix(*bytes, *split, TfixRole::Encoder, 68, 120);
    REQUIRE(encoder);
    CHECK(encoder->size() == 1);
    CHECK_FALSE(split_tfix(*bytes, *split, TfixRole::Window, 67, 120));
    // The native kernels: the encoder cut before its Resize, then chains of 3 × 3 convolutions (the separable
    // ones folded).
    const SplitTensor from{.name = split->encode_input, .dims = {1, 3, 68, 120}};
    const SplitTensor to{.name = split->encode_last};
    const auto cut = extract_subgraph((*encoder)[0].model, std::span(&from, 1), std::span(&to, 1), "e");
    REQUIRE(cut);
    const auto encode = rife_native_layers(*cut);
    REQUIRE(encode);
    CHECK(encode->size() == 4);
    CHECK(conv_chain_check(*encode, kernels::kTfixImage, kernels::kTfixTraits));
    const int ins[] = {kernels::kTfixX0, kernels::kTfixX, kernels::kTfixX, kernels::kTfixConf};
    const std::size_t counts[] = {7, 7, 7, 3};
    for (std::size_t i = 0; i < window->size(); ++i) {
      const auto layers = rife_native_layers((*window)[i].model);
      REQUIRE(layers);
      CHECK(layers->size() == counts[i]);
      CHECK(conv_chain_check(*layers, ins[i], i < 3 ? kernels::kTfixY : 1));
    }
  }
  if (!any) SKIP("the player's TemporalFix models are missing (KIRARI_TFIX_MODEL_DIR)");
}

}  // namespace
}  // namespace kirari::onnx

TEST_CASE("native TemporalFix: one role at a time, the encoder alone or the window alone", "[onnx][tfix]") {
  using kirari::kernels::tfix_native_encoder;
  const std::array encoder{true, false, false, false, false};
  const std::array window{false, true, true, true, true};
  CHECK(tfix_native_encoder(encoder) == true);
  CHECK(tfix_native_encoder(window) == false);
  const std::array both{true, true, true, true, true};
  const std::array none{false, false, false, false, false};
  const std::array hole{false, true, false, true, true};
  CHECK_FALSE(tfix_native_encoder(both).has_value());
  CHECK_FALSE(tfix_native_encoder(none).has_value());
  CHECK_FALSE(tfix_native_encoder(hole).has_value());
  CHECK_FALSE(tfix_native_encoder(std::array{true, false}).has_value());
}
