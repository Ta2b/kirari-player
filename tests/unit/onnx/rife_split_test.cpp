// Split of RIFE into six pieces (onnx/rife_split.h): the extraction of a piece of graph on a hand-written
// model, the recognition of RIFE's structure on a graph that copies its names, operators and constants, its
// refusals, and, when the player's models are on the machine, the split of RIFE 4.25 and 4.22 lite.
#include "onnx/rife_split.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/sha256.h"
#include "onnx/model_source.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"
#include "rife_fake.h"
#include "support.h"

#ifndef KIRARI_RIFE_MODEL_DIR
#define KIRARI_RIFE_MODEL_DIR ""
#endif

namespace kirari::onnx {
namespace {

using Bytes = std::vector<std::byte>;

TEST_CASE("A graph piece is extracted with its constants and weights", "[onnx][onnx][rife_fused]") {
  Bytes graph;
  const auto add = [&](const Bytes& n) { delimited(graph, 1, n); };
  add(node("n0", "Relu", {"x"}, {"a"}));
  add(node("n1", "Add", {"a", "w"}, {"b"}));
  add(node("n2", "Mul", {"b", "w2"}, {"c"}));
  add(node("n3", "Sigmoid", {"c"}, {"y"}));
  add(node("n4", "Relu", {"x"}, {"unused"}));
  delimited(graph, 5, tensor("w", 1, 1, floats({2.0F})));
  delimited(graph, 5, tensor("w2", 1, 1, floats({3.0F})));
  delimited(graph, 5, tensor("w_unused", 1, 1, floats({4.0F})));
  delimited(graph, 11, value_info("x", 10, {1, 3}));
  delimited(graph, 12, value_info("y", 10, {1, 3}));
  Bytes model;
  integer(model, 1, 8);
  delimited(model, 7, graph);

  const SplitTensor in{.name = "b", .elem_type = 10, .dims = {1, 4, 8, 8}};
  const SplitTensor out{.name = "y", .elem_type = 10};
  const auto cut = extract_subgraph(model, std::span(&in, 1), std::span(&out, 1), "piece");
  REQUIRE(cut);
  const auto parsed = read_onnx_graph(*cut);
  REQUIRE(parsed);
  REQUIRE(parsed->nodes.size() == 2);  // n2 and n3: everything that precedes input b is cut
  CHECK(parsed->nodes[0].name == "n2");
  CHECK(parsed->nodes[1].name == "n3");
  CHECK(
      parsed->constants.contains("w2"));  // the initializer that serves is kept, the one that does not is cut
  CHECK_FALSE(parsed->constants.contains("w_unused"));
  const auto summary = scan_onnx(*cut);
  REQUIRE(summary);
  REQUIRE(summary->inputs.size() == 1);
  CHECK(summary->inputs[0].name == "b");
  CHECK(summary->inputs[0].dims == std::vector<std::int64_t>{1, 4, 8, 8});

  // An output nobody produces, a tensor no input or constant provides.
  const SplitTensor nothing{.name = "nothing", .elem_type = 10};
  CHECK(test::refusal(extract_subgraph(model, std::span(&in, 1), std::span(&nothing, 1), "p")) ==
        RefusalCode::ModelMismatch);
  const SplitTensor other{.name = "x", .elem_type = 10, .dims = {1}};
  CHECK(extract_subgraph(model, std::span(&other, 1), std::span(&out, 1), "p").has_value());
  const SplitTensor lost{.name = "zzz", .elem_type = 10, .dims = {1}};
  CHECK(test::refusal(extract_subgraph(model, std::span(&lost, 1), std::span(&out, 1), "p")) ==
        RefusalCode::ModelMismatch);

  // Several pieces from one decoding: those of as many extractions, and none if one is refused.
  std::vector<SplitPiece> pieces{{.name = "piece", .inputs = {in}, .outputs = {out}},
                                 {.name = "p", .inputs = {other}, .outputs = {out}}};
  const auto both = extract_subgraphs(model, pieces);
  REQUIRE(both);
  REQUIRE(both->size() == 2);
  CHECK(both->at(0) == *cut);
  CHECK(both->at(1) == extract_subgraph(model, std::span(&other, 1), std::span(&out, 1), "p"));
  pieces.push_back({.name = "p", .inputs = {in}, .outputs = {nothing}});
  CHECK(test::refusal(extract_subgraphs(model, pieces)) == RefusalCode::ModelMismatch);
}

TEST_CASE("A graph with the structure of RIFE is recognized and split", "[onnx][onnx][rife_fused]") {
  const Fake fake;
  const Bytes model = fake_rife(fake);
  const auto split = analyze_rife(model);
  REQUIRE(split);
  CHECK(split->plan.blocks == 4);
  CHECK(split->plan.reduce[0] == 8);
  CHECK(split->plan.reduce[1] == 4);
  CHECK(split->plan.reduce[2] == 2);
  CHECK(split->plan.reduce[3] == 1);
  CHECK(split->encode_input == "/Reshape_output_0");
  CHECK(split->encode_output == "/encode/cnn3/ConvTranspose_output_0");
  CHECK(split->block_input[0] == "/block0/Resize_output_0");
  CHECK(split->block_input[3] == "/Concat_4_output_0");  // d = 1: no input Resize
  CHECK(split->block_output[2] == "/block2/lastconv/lastconv.0/ConvTranspose_output_0");

  const auto pieces = split_rife(model, *split, 128, 256);
  REQUIRE(pieces);
  REQUIRE(pieces->size() == 5);
  CHECK((*pieces)[0].name == "encode");
  CHECK((*pieces)[4].name == "bloc3");
  const auto summary = scan_onnx((*pieces)[2].model);  // block 1: 28 channels at 1/4
  REQUIRE(summary);
  REQUIRE(summary->inputs.size() == 1);
  CHECK(summary->inputs[0].name == "/block1/Resize_output_0");
  CHECK(summary->inputs[0].dims == std::vector<std::int64_t>{1, 28, 32, 64});
  const auto encode = scan_onnx((*pieces)[0].model);
  REQUIRE(encode);
  CHECK(encode->inputs[0].dims == std::vector<std::int64_t>{1, 3, 128, 256});
  // A size the kernels do not accept: refused before any split.
  CHECK(test::refusal(split_rife(model, *split, 100, 256)) == RefusalCode::ShapeInvalid);
}

TEST_CASE("A graph that departs from RIFE is not split", "[onnx][onnx][rife_fused]") {
  Fake wrong_scale;
  wrong_scale.resize_in_scale_override = 0.3;
  CHECK(test::refusal(analyze_rife(fake_rife(wrong_scale))) == RefusalCode::ModelMismatch);
  Fake wrong_grid;
  wrong_grid.align_corners = 0;
  CHECK(test::refusal(analyze_rife(fake_rife(wrong_grid))) == RefusalCode::ModelMismatch);
  Fake wrong_sizes;
  wrong_sizes.wrong_split_sizes = true;
  CHECK(test::refusal(analyze_rife(fake_rife(wrong_sizes))) == RefusalCode::ModelMismatch);
  Fake last_reduces;
  last_reduces.reduce = {8, 4, 2};  // the last block must get back to full resolution
  CHECK_FALSE(analyze_rife(fake_rife(last_reduces)).has_value());
  // A wrong FP16 constant on the flow (1/8 instead of 1/4 in front of block 1) is seen.
  Fake wrong_flow;
  wrong_flow.flow_scale_override = 0.125;
  CHECK(test::refusal(analyze_rife(fake_rife(wrong_flow))) == RefusalCode::ModelMismatch);
  const Bytes broken{std::byte{0x3a}, std::byte{0xff}};
  CHECK_FALSE(analyze_rife(broken).has_value());
}

TEST_CASE("A graph with RIFE's names but another glue is not split (B04-01)", "[onnx][onnx][rife_fused]") {
  // The module names and the constants are RIFE's; it is the links the kernels redo that change. Each must be
  // seen: otherwise the split would give, without any error, wrong intermediate images.
  Fake fake;
  std::string_view which;
  bool by_glue_check = true;  // these defects are refused earlier, by the recognition of the mask or the flow
  SECTION("unwarped encoding") {
    fake.unwarped_encodings = true;
    which = "warped";
  }
  SECTION("non-accumulated flow") {
    fake.flow_not_accumulated = true;
    which = "flow";
    by_glue_check = false;  // the flow's 1/d Mul is already refused before the glue
  }
  SECTION("blend without mask") {
    fake.blend_without_mask = true;
    which = "mask";
    by_glue_check = false;
  }
  SECTION("grid independent of the flow") {
    fake.grid_ignores_flow = true;
    which = "grid";
  }
  const auto split = analyze_rife(fake_rife(fake));
  REQUIRE_FALSE(split.has_value());
  REQUIRE(test::refusal(split) == RefusalCode::ModelMismatch);
  if (by_glue_check) CHECK(split.error().detail.find("kernel glue") != std::string::npos);
  CHECK(split.error().detail.find(which) != std::string::npos);
  // The same graph, without a defect, is recognized (the check does not refuse everything).
  CHECK(analyze_rife(fake_rife(Fake{})).has_value());
}

TEST_CASE("A tensor's constants are also read in int64_data, int32_data and float_data (B04-03)",
          "[onnx][onnx]") {
  // A tool that re-saves an ONNX sometimes stores its constants elsewhere than in raw_data.
  const auto model_with = [](const Bytes& init) {
    Bytes graph;
    delimited(graph, 1, node("n", "Mul", {"x", "c"}, {"y"}));
    delimited(graph, 5, init);
    Bytes out;
    integer(out, 1, 8);
    delimited(out, 7, graph);
    return out;
  };
  const auto constant_of = [&](const Bytes& init, const char* name) -> std::vector<double> {
    const auto graph = read_onnx_graph(model_with(init));
    REQUIRE(graph);
    const auto found = graph->constants.find(name);
    return found == graph->constants.end() ? std::vector<double>{} : found->second;
  };
  // Packed int64_data: dims {4}, type INT64, values 6 1 2 2.
  Bytes packed64;
  integer(packed64, 1, 4);
  integer(packed64, 2, 7);
  Bytes values;
  for (const std::uint64_t v : {6U, 1U, 2U, 2U}) varint(values, v);
  delimited(packed64, 7, values);
  delimited(packed64, 8, text("c"));
  CHECK(constant_of(packed64, "c") == std::vector<double>{6, 1, 2, 2});
  // Unpacked int64_data: one field per value.
  Bytes loose64;
  integer(loose64, 1, 2);
  integer(loose64, 2, 7);
  integer(loose64, 7, 4);
  integer(loose64, 7, 1);
  delimited(loose64, 8, text("c"));
  CHECK(constant_of(loose64, "c") == std::vector<double>{4, 1});
  // int32_data: the bits of an FP16 (0x3C00 = 1.0; 0x4000 = 2.0).
  Bytes halves;
  integer(halves, 1, 2);
  integer(halves, 2, 10);
  Bytes bits;
  varint(bits, 0x3C00);
  varint(bits, 0x4000);
  delimited(halves, 5, bits);
  delimited(halves, 8, text("c"));
  CHECK(constant_of(halves, "c") == std::vector<double>{1.0, 2.0});
  // Unpacked float_data: one fixed32 per value (tag 0x25, then 4 bytes).
  Bytes loose_floats;
  integer(loose_floats, 1, 2);
  integer(loose_floats, 2, 1);
  for (const float v : {0.5F, 3.0F}) {
    loose_floats.push_back(static_cast<std::byte>(0x25));
    const auto raw = std::bit_cast<std::uint32_t>(v);
    for (unsigned i = 0; i < 4; ++i) loose_floats.push_back(static_cast<std::byte>((raw >> (8 * i)) & 0xFFU));
  }
  delimited(loose_floats, 8, text("c"));
  CHECK(constant_of(loose_floats, "c") == std::vector<double>{0.5, 3.0});
  // A truncated packed dimension (last byte with the continuation bit) is refused, not half read.
  Bytes truncated;
  Bytes dims;
  dims.push_back(static_cast<std::byte>(0x84));  // "4" with the continuation bit, without the continuation
  delimited(truncated, 1, dims);
  integer(truncated, 2, 7);
  delimited(truncated, 8, text("c"));
  const auto refused = read_onnx_graph(model_with(truncated));
  REQUIRE_FALSE(refused.has_value());
  REQUIRE(test::refusal(refused) == RefusalCode::ModelUnreadable);
}

// The FP16 ↔ FP32 Casts around the Resizes do not count: the kernels redo these operations. A first block
// finer than 1/8 is no longer taken.
TEST_CASE("The Casts around the Resizes do not count, a block beyond 1/8 is refused",
          "[onnx][onnx][rife_fused]") {
  Fake cast;
  cast.reduce = {8, 8, 4, 2, 1};  // RIFE 4.25
  cast.casts = true;
  const Bytes model = fake_rife(cast);
  const auto split = analyze_rife(model);
  REQUIRE(split);
  CHECK(split->plan == kernels::RifeFusedPlan{.blocks = 5, .reduce = {8, 8, 4, 2, 1}});
  CHECK(split->block_input[0] == "/block0/Resize_output_0/cast16");
  CHECK(split_rife(model, *split, 128, 256).has_value());

  Fake too_deep = cast;
  too_deep.reduce = {16, 8, 4, 2, 1};
  CHECK_FALSE(analyze_rife(fake_rife(too_deep)).has_value());
}

TEST_CASE("The manifest of a fused RIFE is written, read back and refuses the unexpected",
          "[onnx][rife_fused]") {
  RifeFusedManifest manifest{
      .output = RifeFusedOutput::Motion,
      .height = 192,
      .width = 320,
      .plan = {.blocks = 4, .reduce = {8, 4, 2, 1}},
      .pieces = {"a-encode.onnx", "a-bloc0.onnx", "a-bloc1.onnx", "a-bloc2.onnx", "a-bloc3.onnx"}};
  const auto parsed = parse_manifest(format_manifest(manifest));
  REQUIRE(parsed);
  CHECK(parsed->output == RifeFusedOutput::Motion);
  CHECK(parsed->height == 192);
  CHECK(parsed->width == 320);
  CHECK(parsed->plan == manifest.plan);
  CHECK(parsed->pieces == manifest.pieces);
  CHECK(parsed->sizes.empty());  // a manifest from before the sizes is still read
  for (const RifeFusedOutput out : {RifeFusedOutput::Image, RifeFusedOutput::ImageCubic}) {
    RifeFusedManifest other = manifest;
    other.output = out;
    CHECK(parse_manifest(format_manifest(other))->output == out);
  }
  manifest.sizes = {10, 20, 30, 40, 50};
  const auto sized = parse_manifest(format_manifest(manifest));
  REQUIRE(sized);
  CHECK(sized->sizes == manifest.sizes);
  RifeFusedManifest uneven = manifest;
  uneven.sizes.pop_back();  // as many sizes as pieces, or none
  CHECK_FALSE(parse_manifest(format_manifest(uneven)));
  manifest.sizes.clear();
  {
    // Trailing text after the size: refused, as the TemporalFix and GMFSS manifests refuse it.
    std::string text = format_manifest(manifest);
    const std::size_t at = text.find("size 192 320\n");
    REQUIRE(at != std::string::npos);
    REQUIRE(parse_manifest(text));
    text.replace(at, 13, "size 192 320 xyz\n");
    CHECK_FALSE(parse_manifest(text));
  }
  CHECK(is_rife_fused_manifest("x/y-image.rifefused"));
  CHECK_FALSE(is_rife_fused_manifest("x/y.onnx"));

  // A piece outside the folder, a wrong number of pieces, a size or a split the kernels refuse.
  RifeFusedManifest escaping = manifest;
  escaping.pieces[2] = "../other.onnx";
  CHECK_FALSE(parse_manifest(format_manifest(escaping)));
  RifeFusedManifest short_list = manifest;
  short_list.pieces.pop_back();
  CHECK_FALSE(parse_manifest(format_manifest(short_list)));
  RifeFusedManifest odd_size = manifest;
  odd_size.height = 100;
  CHECK_FALSE(parse_manifest(format_manifest(odd_size)));
  RifeFusedManifest long_tail = manifest;
  long_tail.plan.reduce[3] = 2;
  CHECK_FALSE(parse_manifest(format_manifest(long_tail)));
  CHECK_FALSE(parse_manifest("kirari-rife-fused 2\noutput image\nsize 192 320\n"));
  CHECK_FALSE(parse_manifest(""));
  CHECK_FALSE(parse_manifest("kirari-rife-fused 1\nunknown 1\n"));
}

TEST_CASE("The derivation writes six pieces and their manifest once, then reads them back",
          "[onnx][rife_fused]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / "kirari-rife-split-test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const Bytes model = fake_rife(Fake{});
  const fs::path source = dir / "fake_rife.onnx";
  {
    std::ofstream out(source, std::ios::binary);
    out.write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
  }
  const fs::path folder = dir / "modeles";
  const auto manifest = derive_rife_fused(source, folder, 128, 256, RifeFusedOutput::Image);
  REQUIRE(manifest);
  CHECK(manifest->extension() == ".rifefused");
  CHECK(manifest->filename().string().find("fusion3-128x256") != std::string::npos);
  // Read then closed: under Windows, a file left open cannot be replaced (the derivation rewrites the
  // manifest).
  std::string content;
  {
    std::ifstream text(*manifest);
    content.assign(std::istreambuf_iterator<char>(text), std::istreambuf_iterator<char>());
  }
  const auto parsed = parse_manifest(content);
  REQUIRE(parsed);
  REQUIRE(parsed->pieces.size() == 5);
  for (const std::string& piece : parsed->pieces) CHECK(fs::file_size(folder / piece) > 0);
  // The pieces carry the size: another size or the other output does not rewrite the previous pieces.
  const auto motion = derive_rife_fused(source, folder, 128, 256, RifeFusedOutput::Motion);
  REQUIRE(motion);
  CHECK(*motion != *manifest);
  const auto stamp = fs::last_write_time(folder / parsed->pieces[1]);
  const auto again = derive_rife_fused(source, folder, 128, 256, RifeFusedOutput::Image);
  REQUIRE(again);
  CHECK(*again == *manifest);
  // In parentheses: Catch does not try to print the durations (libc++: __int128, ambiguous).
  CHECK((fs::last_write_time(folder / parsed->pieces[1]) == stamp));
  // A lost piece: the derivation redoes it instead of returning a manifest that lies.
  fs::remove(folder / parsed->pieces[2]);
  REQUIRE(derive_rife_fused(source, folder, 128, 256, RifeFusedOutput::Image));
  CHECK(fs::file_size(folder / parsed->pieces[2]) > 0);
  // The manifest carries the size of each piece; a piece truncated since then (disk, antivirus) is rewritten
  // at the next derivation, instead of being kept "because it exists".
  REQUIRE(parsed->sizes.size() == parsed->pieces.size());
  const auto whole = fs::file_size(folder / parsed->pieces[3]);
  CHECK(whole == parsed->sizes[3]);
  fs::resize_file(folder / parsed->pieces[3], whole / 2);
  REQUIRE(derive_rife_fused(source, folder, 128, 256, RifeFusedOutput::Image));
  CHECK(fs::file_size(folder / parsed->pieces[3]) == whole);
  // A manifest from before the sizes is not trusted: the pieces are redone and the manifest rewritten with
  // them.
  {
    std::ofstream old(*manifest, std::ios::trunc);
    old << format_manifest(RifeFusedManifest{.output = RifeFusedOutput::Image,
                                             .height = 128,
                                             .width = 256,
                                             .plan = parsed->plan,
                                             .pieces = parsed->pieces});
  }
  fs::resize_file(folder / parsed->pieces[1], 5);
  REQUIRE(derive_rife_fused(source, folder, 128, 256, RifeFusedOutput::Image));
  std::string rewritten;
  {
    std::ifstream text(*manifest);
    rewritten.assign(std::istreambuf_iterator<char>(text), std::istreambuf_iterator<char>());
  }
  CHECK(parse_manifest(rewritten)->sizes.size() == 5);
  CHECK(fs::file_size(folder / parsed->pieces[1]) == parsed->sizes[1]);
  // A size the kernels do not accept: refused, nothing written for it.
  const auto odd = derive_rife_fused(source, folder, 100, 256, RifeFusedOutput::Image);
  REQUIRE_FALSE(odd);
  REQUIRE(test::refusal(odd) == RefusalCode::ShapeInvalid);
  // A model that is not a recognized RIFE: refused, so that playback keeps the whole engine.
  Fake other;
  other.align_corners = 0;
  const Bytes strange = fake_rife(other);
  const fs::path strange_file = dir / "strange.onnx";
  {
    std::ofstream out(strange_file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(strange.data()), static_cast<std::streamsize>(strange.size()));
  }
  const auto refused = derive_rife_fused(strange_file, folder, 128, 256, RifeFusedOutput::Image);
  REQUIRE_FALSE(refused);
  REQUIRE(test::refusal(refused) == RefusalCode::ModelMismatch);
  CHECK_FALSE(derive_rife_fused(dir / "absent.onnx", folder, 128, 256, RifeFusedOutput::Image));
  std::error_code ignored;
  fs::remove_all(dir, ignored);
}

#ifndef _WIN32
// A model name legal under Linux but not under Windows: its pieces were written, then their manifest was
// refused at each opening by the piece-name guard. The stem's forbidden characters now become "_".
TEST_CASE("A model named with a Windows-forbidden character derives readable pieces", "[onnx][rife_fused]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / "kirari-rife-split-name-test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const Bytes model = fake_rife(Fake{});
  const fs::path source = dir / "rife:4.25.onnx";
  {
    std::ofstream out(source, std::ios::binary);
    out.write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
  }
  const auto manifest = derive_rife_fused(source, dir / "models", 128, 256, RifeFusedOutput::Image);
  REQUIRE(manifest);
  CHECK(manifest->filename().string().starts_with("rife_4.25-"));
  CHECK(load_rife_manifest(*manifest).has_value());
  std::error_code ignored;
  fs::remove_all(dir, ignored);
}
#endif

// The player's real models, when they are on the machine (KIRARI_RIFE_MODEL_DIR): RIFE 4.25 cut into 5 blocks
// reduced 8, 8, 4, 2, 1, 4.22 lite into 4 blocks reduced 8, 4, 2, 1.
TEST_CASE("The RIFE models of the catalog split into six pieces", "[onnx][onnx][rife_fused]") {
  const std::filesystem::path dir = KIRARI_RIFE_MODEL_DIR;
  struct Known {
    std::string_view file;
    std::vector<int> reduce;
  };
  const std::vector<Known> known{{"rife_v4.25.onnx", {8, 8, 4, 2, 1}},
                                 {"rife_v4.22_lite.onnx", {8, 4, 2, 1}}};
  bool any = false;
  for (const Known& each : known) {
    const std::filesystem::path path = dir / each.file;
    if (dir.empty() || !std::filesystem::is_regular_file(path)) continue;
    any = true;
    INFO(path.string());
    const auto bytes = read_onnx_bytes(path);
    REQUIRE(bytes);
    const auto split = analyze_rife(*bytes);
    REQUIRE(split);
    REQUIRE(split->plan.blocks == static_cast<int>(each.reduce.size()));
    for (std::size_t i = 0; i < each.reduce.size(); ++i) CHECK(split->plan.reduce[i] == each.reduce[i]);
    const auto pieces = split_rife(*bytes, *split, 256, 384);
    REQUIRE(pieces);
    CHECK(pieces->size() == each.reduce.size() + 1);
    std::size_t nodes = 0;
    for (const RifePiece& piece : *pieces) {
      const auto graph = read_onnx_graph(piece.model);
      REQUIRE(graph);
      nodes += graph->nodes.size();
      for (const OnnxFullNode& n : graph->nodes) {
        // No full-resolution operation in the pieces: all of that is redone by the kernels.
        CHECK(n.op_type != "GridSample");
        CHECK(n.op_type != "Resize");
        CHECK(n.op_type != "DepthToSpace");
      }
    }
    CHECK(nodes > 100);
  }
  if (!any) SKIP("the player's RIFE models are missing (KIRARI_RIFE_MODEL_DIR)");
}

// A derived piece already present is never rewritten as long as kRifeFusedDerivation does not change. This
// test hashes the pieces of a built graph: if the split produces something else (extract_subgraph, the
// analysis, value_info), it fails until kRifeFusedDerivation goes up, and the expected fingerprint with it.
// Without that, an existing installation would keep the old pieces and a new one would have the new ones.
TEST_CASE("The RIFE pieces do not change without their version going up (A04-07)", "[onnx][rife_fused]") {
  namespace fs = std::filesystem;
  const fs::path dir = kirari::test::scratch_root() / "kirari-rife-fingerprint";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const Bytes model = fake_rife(Fake{});
  const fs::path source = dir / "modele.onnx";
  {
    std::ofstream out(source, std::ios::binary);
    out.write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
  }
  const auto manifest = derive_rife_fused(source, dir / "modeles", 128, 256, RifeFusedOutput::Image);
  REQUIRE(manifest);
  std::string content;
  {
    std::ifstream text(*manifest);
    content.assign(std::istreambuf_iterator<char>(text), std::istreambuf_iterator<char>());
  }
  const auto parsed = parse_manifest(content);
  REQUIRE(parsed);
  std::string hashes;
  for (const std::string& piece : parsed->pieces) {
    const auto sha = kirari::core::sha256_file(manifest->parent_path() / piece);
    REQUIRE(sha);
    hashes += *sha;
  }
  const std::string fingerprint = kirari::core::sha256_hex(hashes);
  INFO("fingerprint of the pieces: " << fingerprint);
  CHECK(std::string(kRifeFusedDerivation) == "fusion3");
  CHECK(fingerprint == "e48e872256365e95505145e9ab4bfffdff35d120054f1bcf31953c672ef2329e");
  std::error_code ignored;
  fs::remove_all(dir, ignored);
}

}  // namespace
}  // namespace kirari::onnx
