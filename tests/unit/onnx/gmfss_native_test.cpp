// GMFSS's fusion cut for the native GridNet (onnx/gmfss_fused.h, onnx/gmfss_native.h): the manifest read back
// and its refusals, the check of a hand-written network and its cut into pieces, the IFNet found in a
// miniature fusion of both exports, and on the exported fusion when it is there (KIRARI_RIFE_MODEL_DIR): the
// GridNet read, its pieces and the extracted IFNet.
#include "onnx/gmfss_native.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "onnx/gmfss_fused.h"
#include "onnx/model_source.h"
#include "rife_fake.h"

#ifndef KIRARI_RIFE_MODEL_DIR
#define KIRARI_RIFE_MODEL_DIR ""
#endif

namespace kirari::onnx {
namespace {

const std::string kDigest(64, 'a');

GmfssGridConv conv(int cin, int cout, int stride = 1, bool transposed = false) {
  const std::size_t taps = transposed ? 16 : 9;
  return {.transposed = transposed,
          .cin = cin,
          .cout = cout,
          .stride = stride,
          .weights = std::vector<float>(taps * static_cast<std::size_t>(cin * cout), 0.5F),
          .bias = std::vector<float>(static_cast<std::size_t>(cout), 0.0F)};
}

// The four inputs, a descent, an ascent through a transposed convolution, then the tail up to the image.
GmfssGrid small_grid() {
  GmfssGrid grid;
  grid.tensors = {
      {0, 16}, {0, 128}, {1, 256}, {2, 384}, {1, 64}, {0, 64}, {kGmfssFullLevel, 64}, {kGmfssFullLevel, 8}};
  grid.steps.push_back({.conv = conv(9, 64, 2), .from = 0, .to = 4});
  grid.steps.push_back({.conv = conv(64, 64, 2, true), .from = 4, .to = 5});
  grid.steps.push_back({.conv = conv(64, 256), .from = 5, .to = 6, .shuffle = true});
  grid.steps.push_back({.conv = conv(64, 3), .from = 6, .to = 7});
  return grid;
}

// A miniature fusion, with the exports' names and operators: the IFNet (half0, half1, time) returns image,
// the Concat of the images [image0, image, image1] goes through the decomposed PReLU to the GridNet's first
// convolution (head: the name of its weight). images: the Concat's inputs (3, or 4 like the base fusion).
Bytes mini_fusion(const std::string& image, const std::string& head, int images = 3) {
  Bytes graph;
  const auto add = [&](const Bytes& n) { delimited(graph, 1, n); };
  add(node("/ifnet/Sub", "Sub", {"half1", "half0"}, {"/ifnet/Sub_output_0"}));
  add(node("/ifnet/Mul", "Mul", {"/ifnet/Sub_output_0", "time"}, {"/ifnet/Mul_output_0"}));
  add(node("/ifnet/Add_16", "Add", {"half0", "/ifnet/Mul_output_0"}, {image}));
  add(node("/Slice", "Identity", {"warped0_1"}, {"/Slice_output_0"}));
  add(node("/Slice_1", "Identity", {"warped1_1"}, {"/Slice_1_output_0"}));
  std::vector<std::string> concat{"/Slice_output_0", image, "/Slice_1_output_0"};
  if (images == 4) concat.insert(concat.begin(), "half0");
  add(node("/Concat", "Concat", concat, {"/Concat_output_0"}, {Attr{.name = "axis", .num = 1}}));
  const std::string prelu = "/fusionnet/residual_model_head0/residual_model_head0.0/";
  add(node(prelu + "Relu", "Relu", {"/Concat_output_0"}, {prelu + "Relu_output_0"}));
  add(node(prelu + "Neg", "Neg", {"/Concat_output_0"}, {prelu + "Neg_output_0"}));
  add(node(prelu + "Relu_1", "Relu", {prelu + "Neg_output_0"}, {prelu + "Relu_1_output_0"}));
  add(node(prelu + "Mul", "Mul", {"slope", prelu + "Relu_1_output_0"}, {prelu + "Mul_output_0"}));
  add(node(prelu + "Sub", "Sub", {prelu + "Relu_output_0", prelu + "Mul_output_0"},
           {prelu + "Sub_output_0"}));
  add(node("/fusionnet/residual_model_head0/residual_model_head0.1/Conv", "Conv",
           {prelu + "Sub_output_0", head, "gmfss.fusionnet.residual_model_head0.1.bias"}, {"out"}));
  delimited(graph, 5, tensor_dims("slope", {1}, floats({0.25F})));
  Bytes ones;
  for (int i = 0; i < 3 * images; ++i) {
    const Bytes one = floats({1.0F});
    ones.insert(ones.end(), one.begin(), one.end());
  }
  delimited(graph, 5, tensor_dims(head, {1, 3 * images, 1, 1}, ones));
  delimited(graph, 5, tensor_dims("gmfss.fusionnet.residual_model_head0.1.bias", {1}, floats({0.0F})));
  for (const char* input : {"half0", "half1", "warped0_1", "warped1_1"})
    delimited(graph, 11, value_info(input, 10, {1, 3, 32, 32}));
  delimited(graph, 11, value_info("time", 10, {1, 1, 1, 1}));
  delimited(graph, 12, value_info("out", 10, {1, 1, 32, 32}));
  Bytes model;
  integer(model, 1, 8);
  delimited(model, 7, graph);
  return model;
}

}  // namespace

TEST_CASE("GMFSS natif : le manifeste se relit, un manifeste abîmé est refusé", "[onnx][gmfss]") {
  const GmfssFusedManifest manifest{.height = 384,
                                    .width = 640,
                                    .pieces = {"fusion.onnx", "fusion-ifnet.onnx"},
                                    .sizes = {10, 20},
                                    .digests = {kDigest, kDigest}};
  const std::string text = format_gmfss_manifest(manifest);
  const auto parsed = parse_gmfss_manifest(text);
  REQUIRE(parsed);
  CHECK(parsed->height == 384);
  CHECK(parsed->width == 640);
  CHECK(parsed->pieces == manifest.pieces);
  CHECK(parsed->sizes == manifest.sizes);
  CHECK(parsed->digests == manifest.digests);
  CHECK(is_gmfss_fused_manifest("a/b.gmfssfused"));
  CHECK_FALSE(is_gmfss_fused_manifest("a/b.onnx"));
  GmfssFusedManifest odd = manifest;
  odd.height = 380;  // not a multiple of 32
  CHECK_FALSE(parse_gmfss_manifest(format_gmfss_manifest(odd)));
  GmfssFusedManifest alone = manifest;
  alone.pieces.pop_back();  // the IFNet is missing
  CHECK_FALSE(parse_gmfss_manifest(format_gmfss_manifest(alone)));
  CHECK_FALSE(parse_gmfss_manifest(text + "piece ../fusion.onnx\n"));
  // "." is not a file: refused as in the manifests of RIFE, DistilDRBA and TemporalFix.
  CHECK_FALSE(parse_gmfss_manifest(format_gmfss_manifest(alone) + "piece .\n"));
  CHECK_FALSE(parse_gmfss_manifest(text + "inconnu 1\n"));
}

TEST_CASE("GMFSS natif : un réseau qui se tient passe, ses fautes sont refusées", "[onnx][gmfss]") {
  const auto ok = gmfss_grid_check(small_grid());
  INFO((ok ? std::string() : ok.error().detail));
  CHECK(ok);
  GmfssGrid unread = small_grid();
  unread.steps[1].from = 5;  // reads its own output
  CHECK_FALSE(gmfss_grid_check(unread));
  GmfssGrid early = small_grid();
  early.steps[0].from = 5;  // reads a tensor not written yet
  CHECK_FALSE(gmfss_grid_check(early));
  GmfssGrid size = small_grid();
  size.steps[0].conv.stride = 1;  // the output is not at half
  CHECK_FALSE(gmfss_grid_check(size));
  GmfssGrid phase_skip = small_grid();
  phase_skip.steps[1].skip = 5;
  CHECK_FALSE(gmfss_grid_check(phase_skip));
  GmfssGrid channels = small_grid();
  channels.steps[3].conv = conv(32, 3);  // 32 channels for a tensor of 64
  CHECK_FALSE(gmfss_grid_check(channels));
  CHECK_FALSE(gmfss_grid(std::vector<std::byte>(16, std::byte{0x7f})));
}

TEST_CASE("GMFSS natif : les morceaux du GridNet suivent la structure, une autre forme n'est pas coupée",
          "[onnx][gmfss]") {
  // The descent writes row 1; the tail starts from the ascent, which feeds the PixelShuffle.
  CHECK(gmfss_grid_pieces(small_grid()) ==
        std::vector<int>{1, kGmfssQueuePiece, kGmfssQueuePiece, kGmfssQueuePiece});
  GmfssGrid flat = small_grid();
  flat.steps[2].shuffle = false;  // no PixelShuffle
  CHECK(gmfss_grid_pieces(flat).empty());
  GmfssGrid first = small_grid();
  first.steps.erase(first.steps.begin(), first.steps.begin() + 2);  // the PixelShuffle first
  CHECK(gmfss_grid_pieces(first).empty());
  GmfssGrid full = small_grid();
  full.tensors[4].level = kGmfssFullLevel;  // a convolution before the tail writes at double
  CHECK(gmfss_grid_pieces(full).empty());
  GmfssGrid deep = small_grid();
  deep.tensors[4].level = 3;  // a fourth row
  CHECK(gmfss_grid_pieces(deep).empty());
}

TEST_CASE("GMFSS natif : l'IFNet se trouve et s'extrait dans les fusions des deux exports", "[onnx][gmfss]") {
  constexpr std::string_view kHead = "gmfss.fusionnet.residual_model_head0.1.weight";
  // ifnet_rife.py names the image "rife"; export_gmfss.py (union's IFNet in the fusion) leaves it the name of
  // its last node.
  for (const std::string image : {"rife", "/ifnet/Add_16_output_0"}) {
    INFO(image);
    const Bytes fusion = mini_fusion(image, std::string(kHead));
    const auto found = gmfss_ifnet_tensor(fusion);
    INFO((found ? std::string() : found.error().detail));
    REQUIRE(found);
    CHECK(*found == image);
    const auto ifnet = gmfss_ifnet(fusion, 32, 32);
    INFO((ifnet ? std::string() : ifnet.error().detail));
    REQUIRE(ifnet);
    const auto graph = read_onnx_graph(*ifnet);
    REQUIRE(graph);
    CHECK(graph->outputs == std::vector<std::string>{image});
    REQUIRE(graph->nodes.size() == 3);  // Sub, Mul, Add: nothing of the GridNet
    CHECK(graph->nodes.back().op_type == "Add");
  }
  // Without a union GridNet, or in front of a base fusion (four images): refused, no native fusion.
  const auto headless = gmfss_ifnet_tensor(mini_fusion("rife", "gmfss.fusionnet.autre.weight"));
  REQUIRE_FALSE(headless);
  CHECK(headless.error().code == RefusalCode::FieldMissing);
  const auto base = gmfss_ifnet(mini_fusion("rife", std::string(kHead), 4), 32, 32);
  REQUIRE_FALSE(base);
  CHECK(base.error().code == RefusalCode::FieldMissing);
}

TEST_CASE("GMFSS natif : le GridNet et les quatre blocs de l'IFNet se lisent dans la fusion exportée",
          "[onnx][gmfss]") {
  const std::filesystem::path dir(KIRARI_RIFE_MODEL_DIR);
  const auto model = dir / "gmfss_fortuna_union_fusion.onnx";
  if (!std::filesystem::exists(model)) SKIP("fusion GMFSS Fortuna Union absente");
  const auto fusion = read_onnx_bytes(model);
  REQUIRE(fusion);

  SECTION("Le GridNet et son découpage") {
    const auto grid = gmfss_grid(*fusion);
    INFO((grid ? std::string() : grid.error().detail));
    REQUIRE(grid);
    CHECK(grid->steps.size() == 2 * 21 + 3);
    CHECK(grid->tensors.back().level == kGmfssFullLevel);
    CHECK(grid->steps[2].conv.in_slope == 0.25F);  // residual_model_head0.0 (after the two of head1)
    // 14 convolutions in row 0, 16 in row 1, 12 in row 2. The tail contains the PixelShuffle and the
    // convolutions around it.
    const std::vector<int> pieces = gmfss_grid_pieces(*grid);
    REQUIRE(pieces.size() == grid->steps.size());
    std::vector<int> count(kGmfssGridPieces, 0);
    for (const int p : pieces) ++count[static_cast<std::size_t>(p)];
    CHECK(count == std::vector<int>{14, 16, 12, 3});
    CHECK(std::all_of(pieces.end() - 3, pieces.end(), [](int p) { return p == kGmfssQueuePiece; }));
    CHECK(grid->steps[grid->steps.size() - 2].shuffle);
  }

  SECTION("L'IFNet extrait et ses quatre blocs") {
    const auto derived = gmfss_ifnet(*fusion, 384, 640);
    REQUIRE(derived);
    CHECK(derived->size() < fusion->size());
    const auto blocks = gmfss_ifnet_blocks(*derived, 384, 640);
    INFO((blocks ? std::string() : blocks.error().detail));
    REQUIRE(blocks);
    constexpr std::array<int, 4> sources{7, 12, 12, 12};
    constexpr std::array<int, 4> first{96, 64, 48, 32};
    for (std::size_t b = 0; b < blocks->size(); ++b) {
      INFO("bloc " << b);
      const auto& layers = (*blocks)[b];
      REQUIRE(layers.size() == 11);
      CHECK(layers[0].cin == sources[b]);
      CHECK(layers[0].cout == first[b]);
      CHECK(layers[0].stride == 2);
      CHECK(layers[1].cout == 2 * first[b]);
      CHECK(layers[1].stride == 2);
      const auto channels = static_cast<std::size_t>(2 * first[b]);
      for (std::size_t r = 2; r < 10; ++r) {
        CHECK(layers[r].stride == 1);
        CHECK(layers[r].scale.size() == channels);
        CHECK(layers[r].slope == std::vector<float>(channels, 0.2F));
      }
      const auto& tail = layers.back();
      CHECK(tail.transposed);
      CHECK(tail.cout == 24);
      CHECK(tail.kernel == 4);
      CHECK(tail.stride == 2);
      CHECK(tail.weights.size() == 16 * 24 * channels);
    }
    CHECK_FALSE(gmfss_ifnet_blocks(*derived, 384, 672));
  }
}

}  // namespace kirari::onnx
