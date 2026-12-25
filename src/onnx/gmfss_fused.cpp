#include "onnx/gmfss_fused.h"

#include <algorithm>
#include <deque>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <utility>

#include "core/file_sync.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "onnx/derived_files.h"
#include "onnx/model_source.h"
#include "onnx/onnx_scan.h"
#include "onnx/onnx_split.h"

namespace kirari::onnx {
namespace {

constexpr std::string_view kHeader = "kirari-gmfss-fused";
constexpr std::size_t kPieces = 2;

// The first convolution of a head of union's GridNet, and at most the nodes between it and the Concat that
// the head reads: the PReLU the export decomposes (Relu, Neg, Mul, Sub), one Cast at most.
constexpr std::string_view kHeadWeight = "gmfss.fusionnet.residual_model_head{}.1.weight";
constexpr std::size_t kHeadReach = 8;

// A "key rest" line of the manifest; nothing: read.
std::optional<std::string> read_field(std::string_view key, std::string_view rest,
                                      GmfssFusedManifest& manifest, bool& header, bool& size) {
  if (key == kHeader) {
    if (rest != "1") return "version " + std::string(rest);
    header = true;
  } else if (key == "size") {
    if (auto problem = read_size(rest, manifest.height, manifest.width)) return problem;
    size = true;
  } else if (const auto piece = read_piece_line(key, rest, manifest); !piece) {
    return piece.error();
  } else if (!*piece) {
    return "field \"" + std::string(key) + "\" unknown";
  }
  return std::nullopt;
}

// The Concat that a head of the GridNet reads: going up from its first convolution, the first one met.
std::expected<const OnnxFullNode*, Refusal> head_concat(const OnnxGraph& graph, std::size_t head) {
  std::map<std::string_view, const OnnxFullNode*, std::less<>> producer;
  for (const OnnxFullNode& node : graph.nodes)
    for (const std::string& output : node.outputs) producer.emplace(output, &node);
  const std::string weight = std::format(kHeadWeight, head);
  const auto first = std::ranges::find_if(graph.nodes, [&](const OnnxFullNode& node) {
    return node.op_type == "Conv" && node.inputs.size() >= 2 && node.inputs[1] == weight;
  });
  if (first == graph.nodes.end())
    return refuse(RefusalCode::ModelMismatch,
                  std::format("GMFSS: no union GridNet in the fusion (residual_model_head{} missing)", head));
  std::deque<std::string_view> pending{first->inputs[0]};
  std::set<std::string_view, std::less<>> seen;
  std::size_t reached = 0;
  while (!pending.empty() && reached < kHeadReach) {
    const std::string_view tensor = pending.front();
    pending.pop_front();
    if (!seen.insert(tensor).second) continue;
    const auto found = producer.find(tensor);
    if (found == producer.end()) continue;  // graph input or constant
    const OnnxFullNode& node = *found->second;
    ++reached;
    if (node.op_type == "Concat") {
      // The images of the first head, [image0, IFNet, image1]; the features of both sides for the others.
      if (node.inputs.size() != (head == 0 ? 3U : 2U)) break;
      return &node;
    }
    pending.insert(pending.end(), node.inputs.begin(), node.inputs.end());
  }
  return refuse(RefusalCode::ModelMismatch,
                std::format("GMFSS: no Concat of both sides before head {} of the GridNet", head));
}

}  // namespace

std::string format_gmfss_manifest(const GmfssFusedManifest& manifest) {
  std::string text = std::format("{} 1\n", kHeader);
  text += std::format("size {} {}\n", manifest.height, manifest.width);
  for (const std::string& piece : manifest.pieces) text += std::format("piece {}\n", piece);
  text += format_sizes(manifest.sizes);
  text += format_digests(manifest.digests);
  return text;
}

std::expected<GmfssFusedManifest, Refusal> parse_gmfss_manifest(std::string_view text) {
  const auto bad = [](std::string detail) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, "native GMFSS: manifest: " + std::move(detail)});
  };
  GmfssFusedManifest manifest;
  bool header = false;
  bool size = false;
  while (const auto line = next_manifest_line(text)) {
    if (auto problem = read_field(line->key, line->rest, manifest, header, size))
      return bad(std::move(*problem));
  }
  if (!header || !size) return bad("header or size missing");
  if (!gmfss_fusion_size_valid(manifest.height, manifest.width))
    return bad("size that the kernels do not take");
  if (manifest.pieces.size() != kPieces) return bad("the fusion and the IFNet expected");
  if (manifest.sizes.size() != kPieces || manifest.digests.size() != kPieces)
    return bad("one size and one fingerprint per piece expected");
  return manifest;
}

std::expected<GmfssFusedManifest, Refusal> load_gmfss_manifest(const std::filesystem::path& path) {
  return load_manifest(path, "native GMFSS", parse_gmfss_manifest);
}

bool is_gmfss_fused_manifest(const std::filesystem::path& path) {
  return path.extension() == kGmfssFusedExtension;
}

std::expected<std::string, Refusal> gmfss_ifnet_tensor(std::span<const std::byte> fusion) {
  auto graph = read_onnx_graph(fusion);
  if (!graph) return std::unexpected(std::move(graph.error()));
  auto images = head_concat(*graph, 0);
  if (!images) return std::unexpected(std::move(images.error()));
  return (*images)->inputs[1];
}

std::expected<std::array<std::string, kGmfssGridInputs>, Refusal> gmfss_grid_inputs(
    std::span<const std::byte> fusion) {
  auto graph = read_onnx_graph(fusion);
  if (!graph) return std::unexpected(std::move(graph.error()));
  std::array<std::string, kGmfssGridInputs> names;
  for (std::size_t head = 0; head < names.size(); ++head) {
    auto concat = head_concat(*graph, head);
    if (!concat) return std::unexpected(std::move(concat.error()));
    names[head] = (*concat)->outputs[0];
  }
  return names;
}

std::expected<std::vector<std::byte>, Refusal> gmfss_ifnet(std::span<const std::byte> fusion, int height,
                                                           int width) {
  auto image = gmfss_ifnet_tensor(fusion);
  if (!image) return std::unexpected(std::move(image.error()));
  const std::vector<SplitTensor> inputs{
      {.name = "half0", .dims = {1, 3, height, width}},
      {.name = "half1", .dims = {1, 3, height, width}},
      {.name = "time", .dims = {1, 1, 1, 1}},
  };
  const std::vector<SplitTensor> outputs{{.name = std::move(*image)}};
  return extract_subgraph(fusion, inputs, outputs, "gmfss_ifnet");
}

std::expected<std::filesystem::path, Refusal> derive_gmfss_fused(const std::filesystem::path& fusion,
                                                                 int height, int width) {
  if (!gmfss_fusion_size_valid(height, width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("native GMFSS: fusion of {}x{}, multiples of 32 expected", width, height));
  auto sha = core::sha256_file_known(fusion);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::filesystem::path dir = fusion.parent_path();
  const std::string stem = std::format("{}-{}-{}x{}-{}", piece_stem(fusion), kGmfssFusedDerivation, height,
                                       width, sha->substr(0, 16));
  std::filesystem::path manifest_path =
      dir / core::path_from_utf8(std::format("{}{}", stem, kGmfssFusedExtension));
  const auto lock = derivation_lock(dir);
  if (!lock) return std::unexpected(lock.error());
  // Already derived: the manifest is written last, its presence says the IFNet is there.
  if (const auto text = read_manifest(manifest_path)) {
    if (const auto parsed = parse_gmfss_manifest(*text);
        parsed && parsed->height == height && parsed->width == width && pieces_intact(dir, *parsed))
      return manifest_path;
  }
  // The fusion is a piece under its own name, which the manifest reader checks like the derived ones.
  const std::string fusion_name = core::to_utf8(fusion.filename());
  if (auto portable = portable_piece(fusion_name); !portable)
    return std::unexpected(std::move(portable.error()));
  auto bytes = read_onnx_bytes(fusion);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  auto ifnet = gmfss_ifnet(*bytes, height, width);
  if (!ifnet) return std::unexpected(std::move(ifnet.error()));
  // The fusion first, as it is; then the derived IFNet.
  GmfssFusedManifest manifest{
      .height = height, .width = width, .pieces = {fusion_name}, .sizes = {bytes->size()}, .digests = {*sha}};
  if (auto kept = keep_piece(dir, std::format("{}-ifnet.onnx", stem), *ifnet, manifest); !kept)
    return std::unexpected(std::move(kept.error()));
  if (auto written = write_manifest(manifest_path, format_gmfss_manifest(manifest)); !written)
    return std::unexpected(std::move(written.error()));
  return manifest_path;
}

std::expected<std::vector<std::byte>, Refusal> read_gmfss_piece(const std::filesystem::path& dir,
                                                                const std::string& piece,
                                                                const std::string& digest) {
  // The fingerprint of the bytes read, not a remembered one keyed by size and date: a piece replaced at the
  // same size and date (a restore that keeps the dates) is caught, and the file is read once.
  auto bytes = read_onnx_bytes(dir / core::path_from_utf8(piece));
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  if (core::sha256_hex(byte_text(*bytes)) != digest)
    return refuse(RefusalCode::ModelUnreadable, std::format("native GMFSS: {} changed", piece));
  return bytes;
}

}  // namespace kirari::onnx
