// GMFSS in pieces for the Vulkan backend (onnx/gmfss_pieces.h): the manifest read back and its refusals; and
// on the exported graphs when they are there (KIRARI_RIFE_MODEL_DIR), the pieces of the pair and of the
// fusion with their tensors, kept from one derivation to the next, and a model that the kernels do not redo.
#include "onnx/gmfss_pieces.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/utf8_path.h"
#include "onnx/gmfss_fusion_pieces.h"
#include "onnx/gmfss_pair_pieces.h"
#include "onnx/model_source.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"

#ifndef KIRARI_RIFE_MODEL_DIR
#define KIRARI_RIFE_MODEL_DIR ""
#endif

namespace kirari::onnx {
namespace {

namespace fs = std::filesystem;

GmfssPiecesManifest manifest() {
  const std::string digest(64, 'b');
  return {.height = 384,
          .width = 640,
          .pieces = {"pair.onnx", "encode.onnx", "backbone.onnx", "mask.onnx", "metric.onnx"},
          .sizes = {10, 20, 30, 40, 50},
          .digests = std::vector<std::string>(5, digest)};
}

// The tensors of a piece, inputs then outputs, are those that its cut names, the inputs with their shape.
bool holds(const OnnxSummary& graph, const SplitPiece& cut) {
  return std::ranges::equal(graph.inputs, cut.inputs,
                            [](const OnnxInput& a, const SplitTensor& b) {
                              return a.name == b.name && a.elem_type == b.elem_type && a.dims == b.dims;
                            }) &&
         std::ranges::equal(graph.outputs, cut.outputs, {}, {}, &SplitTensor::name);
}

constexpr int kHeight = 64, kWidth = 96;

// An exported graph copied in a folder where the test derives it; empty without it.
fs::path exported(const kirari::test::ScratchDir& dir, const char* file) {
  const fs::path models(KIRARI_RIFE_MODEL_DIR);
  if (models.empty() || !fs::is_regular_file(models / file)) return {};
  fs::copy_file(models / file, dir.path() / "graph.onnx");
  return dir.path() / "graph.onnx";
}

// The pieces of a manifest hold the tensors of their cuts. Returns their bytes in all.
std::size_t check_pieces(const GmfssPiecesManifest& manifest, const fs::path& dir,
                         std::span<const SplitPiece> cuts) {
  CHECK(manifest.height == kHeight);
  CHECK(manifest.width == kWidth);
  CHECK(manifest.pieces.front() == "graph.onnx");
  REQUIRE(manifest.pieces.size() == 1 + cuts.size());
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < cuts.size(); ++i) {
    INFO(manifest.pieces[1 + i]);
    const auto piece = read_onnx_bytes(dir / core::path_from_utf8(manifest.pieces[1 + i]));
    REQUIRE(piece);
    CHECK(piece->size() == manifest.sizes[1 + i]);
    bytes += piece->size();
    const auto graph = scan_onnx(*piece);
    REQUIRE(graph);
    CHECK(holds(*graph, cuts[i]));
  }
  return bytes;
}

// Another model is refused, and leaves nothing behind it.
void check_unknown(const Refusal& refused, const fs::path& dir) {
  INFO(refused.detail);
  CHECK(refused.code == RefusalCode::ModelMismatch);
  CHECK(std::ranges::none_of(fs::directory_iterator(dir), [](const fs::directory_entry& entry) {
    return entry.path().filename().string().starts_with("graph-");
  }));
}

}  // namespace

TEST_CASE("GMFSS in pieces: the manifest is read back, a damaged one is refused", "[onnx][gmfss]") {
  const GmfssPiecesManifest m = manifest();
  const std::string text = format_gmfss_pieces(kGmfssPairCut, m);
  const auto parsed = parse_gmfss_pieces(kGmfssPairCut, text);
  REQUIRE(parsed);
  CHECK(parsed->height == m.height);
  CHECK(parsed->width == m.width);
  CHECK(parsed->pieces == m.pieces);
  CHECK(parsed->sizes == m.sizes);
  CHECK(parsed->digests == m.digests);
  CHECK(is_manifest_of(kGmfssPairCut, "a/b.gmfsspieces"));
  CHECK_FALSE(is_manifest_of(kGmfssPairCut, "a/b.gmfsspair"));

  const auto replaced = [&](std::string_view line, std::string_view by) {
    std::string changed = text;
    const std::size_t at = changed.find(line);
    REQUIRE(at != std::string::npos);
    changed.replace(at, line.size(), by);
    return changed;
  };
  CHECK_FALSE(parse_gmfss_pieces(kGmfssPairCut, replaced("piece mask.onnx\n", "")));  // a piece missing
  CHECK_FALSE(parse_gmfss_pieces(kGmfssPairCut, text + "piece fusion.onnx\n"));       // one too many
  CHECK_FALSE(parse_gmfss_pieces(kGmfssPairCut, text + "motion 256 448\n"));          // unknown field
  CHECK_FALSE(
      parse_gmfss_pieces(kGmfssPairCut, replaced("piece mask.onnx", "piece ../a")));  // not a file name
  CHECK_FALSE(parse_gmfss_pieces(kGmfssPairCut, replaced("size 384 640\n", "")));     // no size
  CHECK_FALSE(parse_gmfss_pieces(kGmfssPairCut, replaced("size 384 640", "size 384 630")));  // not of 32
  CHECK_FALSE(parse_gmfss_pieces(kGmfssPairCut, replaced("kirari-gmfss-pieces 1", "kirari-gmfss-pieces 2")));
}

TEST_CASE("GMFSS in pieces: the exported pair is cut", "[onnx][gmfss]") {
  const kirari::test::ScratchDir dir("gmfss-pair"), other_dir("gmfss-other");
  const fs::path pair = exported(dir, "gmfss_fortuna_union_pair.onnx");
  if (pair.empty()) SKIP("GMFSS pair missing from KIRARI_RIFE_MODEL_DIR");
  const auto derived = derive_gmfss_pair_pieces(pair, kHeight, kWidth);
  INFO((derived ? "" : derived.error().detail));
  REQUIRE(derived);
  CHECK(derived->parent_path() == dir.path());
  const auto cut = load_gmfss_pieces(kGmfssPairCut, *derived);
  REQUIRE(cut);
  const std::array pieces{
      gmfss_piece(GmfssPiece::Encode, kHeight, kWidth), gmfss_piece(GmfssPiece::Backbone, kHeight, kWidth),
      gmfss_piece(GmfssPiece::Mask, kHeight, kWidth), gmfss_piece(GmfssPiece::Metric, kHeight, kWidth)};
  // Each holds its own weights, and the transformer's are in none.
  CHECK(check_pieces(*cut, dir.path(), pieces) < fs::file_size(pair));

  // Already there and intact: kept. A damaged piece is made again.
  const fs::path mask = dir.path() / core::path_from_utf8(cut->pieces[3]);
  const auto written = fs::last_write_time(mask);
  CHECK(derive_gmfss_pair_pieces(pair, kHeight, kWidth) == *derived);
  CHECK((fs::last_write_time(mask) == written));  // libc++'s instants do not print
  std::ofstream(mask, std::ios::binary) << "bytes";
  CHECK(derive_gmfss_pair_pieces(pair, kHeight, kWidth) == *derived);
  CHECK(fs::file_size(mask) == cut->sizes[3]);

  const auto odd = derive_gmfss_pair_pieces(pair, kHeight, kWidth + 16);
  REQUIRE_FALSE(odd);
  CHECK(odd.error().code == RefusalCode::ShapeInvalid);
  const fs::path other = exported(other_dir, "gmfss_fortuna_union_fusion.onnx");
  if (other.empty()) return;
  const auto unknown = derive_gmfss_pair_pieces(other, kHeight, kWidth);
  REQUIRE_FALSE(unknown);
  check_unknown(unknown.error(), other_dir.path());
}

TEST_CASE("GMFSS in pieces: the exported fusion is cut", "[onnx][gmfss]") {
  const kirari::test::ScratchDir dir("gmfss-fusion"), other_dir("gmfss-other");
  const fs::path fusion = exported(dir, "gmfss_fortuna_union_fusion.onnx");
  if (fusion.empty()) SKIP("GMFSS fusion missing from KIRARI_RIFE_MODEL_DIR");
  const auto bytes = read_onnx_bytes(fusion);
  REQUIRE(bytes);
  const auto names = gmfss_fusion_tensors(*bytes, kHeight, kWidth);
  REQUIRE(names);
  const auto derived = derive_gmfss_fusion_pieces(fusion, kHeight, kWidth);
  INFO((derived ? "" : derived.error().detail));
  REQUIRE(derived);
  const auto cut = load_gmfss_pieces(kGmfssFusionCut, *derived);
  REQUIRE(cut);
  // The manifest of a cut is not that of the other one.
  CHECK(is_manifest_of(kGmfssFusionCut, *derived));
  CHECK_FALSE(is_manifest_of(kGmfssPairCut, *derived));
  CHECK_FALSE(load_gmfss_pieces(kGmfssPairCut, *derived));
  std::vector<SplitPiece> pieces;
  for (const auto piece : {GmfssFusionPiece::Block0, GmfssFusionPiece::Block1, GmfssFusionPiece::Block2,
                           GmfssFusionPiece::Block3, GmfssFusionPiece::Grid})
    pieces.push_back(gmfss_piece(piece, *names, kHeight, kWidth));
  check_pieces(*cut, dir.path(), pieces);

  const fs::path other = exported(other_dir, "gmfss_fortuna_union_pair.onnx");
  if (other.empty()) return;
  const auto unknown = derive_gmfss_fusion_pieces(other, kHeight, kWidth);
  REQUIRE_FALSE(unknown);
  check_unknown(unknown.error(), other_dir.path());
}

}  // namespace kirari::onnx
