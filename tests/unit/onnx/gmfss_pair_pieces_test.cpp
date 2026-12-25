// GMFSS's pair in pieces for the Vulkan backend (onnx/gmfss_pair_pieces.h): the manifest read back and its
// refusals; and on the exported pair when it is there (KIRARI_RIFE_MODEL_DIR), the three pieces with their
// tensors, kept from one derivation to the next, and a model that the kernels do not redo.
#include "onnx/gmfss_pair_pieces.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/utf8_path.h"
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
          .pieces = {"pair.onnx", "encode.onnx", "mask.onnx", "metric.onnx"},
          .sizes = {10, 20, 30, 40},
          .digests = std::vector<std::string>(4, digest)};
}

// The tensors of a piece, inputs then outputs, are those that its cut names, the inputs with their shape.
bool holds(const OnnxSummary& graph, const SplitPiece& cut) {
  return std::ranges::equal(graph.inputs, cut.inputs,
                            [](const OnnxInput& a, const SplitTensor& b) {
                              return a.name == b.name && a.elem_type == b.elem_type && a.dims == b.dims;
                            }) &&
         std::ranges::equal(graph.outputs, cut.outputs, {}, {}, &SplitTensor::name);
}

}  // namespace

TEST_CASE("GMFSS in pieces: the manifest is read back, a damaged one is refused", "[onnx][gmfss]") {
  const GmfssPiecesManifest m = manifest();
  const std::string text = format_gmfss_pieces_manifest(m);
  const auto parsed = parse_gmfss_pieces_manifest(text);
  REQUIRE(parsed);
  CHECK(parsed->height == m.height);
  CHECK(parsed->width == m.width);
  CHECK(parsed->pieces == m.pieces);
  CHECK(parsed->sizes == m.sizes);
  CHECK(parsed->digests == m.digests);
  CHECK(is_gmfss_pieces_manifest("a/b.gmfsspieces"));
  CHECK_FALSE(is_gmfss_pieces_manifest("a/b.gmfsspair"));

  const auto replaced = [&](std::string_view line, std::string_view by) {
    std::string changed = text;
    const std::size_t at = changed.find(line);
    REQUIRE(at != std::string::npos);
    changed.replace(at, line.size(), by);
    return changed;
  };
  CHECK_FALSE(parse_gmfss_pieces_manifest(replaced("piece mask.onnx\n", "")));          // a piece missing
  CHECK_FALSE(parse_gmfss_pieces_manifest(text + "piece fusion.onnx\n"));               // one too many
  CHECK_FALSE(parse_gmfss_pieces_manifest(text + "motion 256 448\n"));                  // unknown field
  CHECK_FALSE(parse_gmfss_pieces_manifest(replaced("piece mask.onnx", "piece ../a")));  // not a file name
  CHECK_FALSE(parse_gmfss_pieces_manifest(replaced("size 384 640\n", "")));             // no size
  CHECK_FALSE(parse_gmfss_pieces_manifest(replaced("size 384 640", "size 384 630")));   // not of 32
  CHECK_FALSE(parse_gmfss_pieces_manifest(replaced("kirari-gmfss-pieces 1", "kirari-gmfss-pieces 2")));
}

TEST_CASE("GMFSS in pieces: the exported pair is cut", "[onnx][gmfss]") {
  const fs::path models(KIRARI_RIFE_MODEL_DIR);
  if (models.empty() || !fs::is_regular_file(models / "gmfss_fortuna_union_pair.onnx"))
    SKIP("GMFSS pair missing from KIRARI_RIFE_MODEL_DIR");
  const kirari::test::ScratchDir dir("gmfss-pieces");
  const fs::path pair = dir.path() / "pair.onnx";
  fs::copy_file(models / "gmfss_fortuna_union_pair.onnx", pair);
  constexpr int kHeight = 64;
  constexpr int kWidth = 96;
  const auto derived = derive_gmfss_pieces(pair, kHeight, kWidth);
  INFO((derived ? "" : derived.error().detail));
  REQUIRE(derived);
  CHECK(derived->parent_path() == dir.path());
  const auto cut = load_gmfss_pieces_manifest(*derived);
  REQUIRE(cut);
  CHECK(cut->height == kHeight);
  CHECK(cut->width == kWidth);
  CHECK(cut->pieces.front() == "pair.onnx");
  std::size_t bytes = 0;
  constexpr std::array kPieces{GmfssPiece::Encode, GmfssPiece::Mask, GmfssPiece::Metric};
  for (std::size_t i = 0; i < kPieces.size(); ++i) {
    INFO(piece_name(kPieces[i]));
    const auto piece = read_onnx_bytes(dir.path() / core::path_from_utf8(cut->pieces[1 + i]));
    REQUIRE(piece);
    CHECK(piece->size() == cut->sizes[1 + i]);
    bytes += piece->size();
    const auto graph = scan_onnx(*piece);
    REQUIRE(graph);
    CHECK(holds(*graph, gmfss_piece(kPieces[i], kHeight, kWidth)));
  }
  CHECK(bytes < fs::file_size(pair));  // each holds its own weights, and the transformer's are in none

  // Already there and intact: kept. A damaged piece is made again.
  const fs::path mask = dir.path() / core::path_from_utf8(cut->pieces[2]);
  const auto written = fs::last_write_time(mask);
  CHECK(derive_gmfss_pieces(pair, kHeight, kWidth) == *derived);
  CHECK(fs::last_write_time(mask) == written);
  std::ofstream(mask, std::ios::binary) << "bytes";
  CHECK(derive_gmfss_pieces(pair, kHeight, kWidth) == *derived);
  CHECK(fs::file_size(mask) == cut->sizes[2]);

  const auto odd = derive_gmfss_pieces(pair, kHeight, kWidth + 16);
  REQUIRE_FALSE(odd);
  CHECK(odd.error().code == RefusalCode::ShapeInvalid);
  const fs::path fusion = models / "gmfss_fortuna_union_fusion.onnx";
  if (!fs::is_regular_file(fusion)) return;
  const fs::path other = dir.path() / "other.onnx";
  fs::copy_file(fusion, other);
  const auto unknown = derive_gmfss_pieces(other, kHeight, kWidth);
  REQUIRE_FALSE(unknown);
  CHECK(unknown.error().code == RefusalCode::ModelMismatch);
  CHECK(std::ranges::none_of(fs::directory_iterator(dir.path()), [](const fs::directory_entry& entry) {
    return entry.path().filename().string().starts_with("other-");
  }));
}

}  // namespace kirari::onnx
