// GMFSS Fortuna Union's fusion cut for the native kernels (docs/engines.md): its IFNet (half0, half1, time →
// the IFNet's image) extracted into a small model, which the CUDA backend reads back in blocks
// (gmfss_ifnet_blocks), and the GridNet redone by the CUDA kernels with the weights of the whole fusion.
// Nothing is built: a refusal moves GMFSS to Vulkan (nets/gmfss/backend_fused.cpp).
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "kernels/spec/gmfss.h"
#include "onnx/gmfss_grid.h"
#include "onnx/onnx_split.h"
#include "onnx/rife_native.h"

namespace kirari::onnx {

// The manifest (".gmfssfused") the backend reads to build and load the native fusion: the fusion's size (half
// of the padded planes), then its two files in the manifest's folder, the whole fusion and the IFNet, with
// their sizes and SHA-256 digests.
inline constexpr std::string_view kGmfssFusedExtension = ".gmfssfused";

struct GmfssFusedManifest {
  int height = 0;
  int width = 0;
  std::vector<std::string> pieces;  // the whole fusion, then the IFNet
  std::vector<std::uint64_t> sizes;
  std::vector<std::string> digests;
};

// The kernels accept a fusion whose two sides are multiples of 32 (the GridNet's quarter in whole pixels,
// GMFSS's padded planes being multiples of 64), and at most 4K: the fusion alone like the pair
// (gmfss_pair_split.h).
constexpr bool gmfss_fusion_size_valid(int height, int width) {
  return height >= 32 && width >= 32 && height % 32 == 0 && width % 32 == 0 && height <= 2176 &&
         width <= 3840;
}

std::string format_gmfss_manifest(const GmfssFusedManifest& manifest);
// Refused: FieldOutOfRange (absent or unknown field, size not a multiple of 32, number of pieces).
std::expected<GmfssFusedManifest, Refusal> parse_gmfss_manifest(std::string_view text);
// The manifest of file path, read then parsed. Refused: FileUnreadable, those of parse_gmfss_manifest.
std::expected<GmfssFusedManifest, Refusal> load_gmfss_manifest(const std::filesystem::path& path);

bool is_gmfss_fused_manifest(const std::filesystem::path& path);

// The IFNet's image in the fusion, whatever its export: the second of the three images of the Concat that the
// GridNet's first convolution reads (residual_model_head0, after its PReLU): [image0, IFNet, image1],
// tools/gmfss/gmfss_graph.py Fusion.grid. "rife" for ifnet_rife.py, "/ifnet/Add_16_output_0" for
// export_gmfss.py. Refused: those of read_onnx_graph, ModelMismatch (no union GridNet, or not this Concat).
std::expected<std::string, Refusal> gmfss_ifnet_tensor(std::span<const std::byte> fusion);

// What the GridNet reads in the fusion, whatever its export: the output of the Concat before the first
// convolution of each of its heads. x0: the three images; x1 to x3: the features of both sides at each level.
// Refused: those of read_onnx_graph, ModelMismatch.
std::expected<std::array<std::string, kGmfssGridInputs>, Refusal> gmfss_grid_inputs(
    std::span<const std::byte> fusion);

// The IFNet of a height × width fusion: half0 and half1 (1 × 3 × h × w), time (1 × 1 × 1 × 1) toward the
// IFNet's image (gmfss_ifnet_tensor). Refused: those of gmfss_ifnet_tensor and extract_subgraph.
std::expected<std::vector<std::byte>, Refusal> gmfss_ifnet(std::span<const std::byte> fusion, int height,
                                                           int width);

// The four blocks of convolutions of Fortuna Union's original IFNet (kernels/spec/gmfss.h), each from its
// first Conv to its ConvTranspose, before the PixelShuffle: their boundaries in a graph that holds it, the
// whole fusion or the IFNet derived by gmfss_ifnet, for half images of height × width. What the blocks read
// and what follows them are recognized too. Refused: ShapeInvalid (not multiples of 32), ModelMismatch
// (another IFNet), those of read_onnx.
std::expected<std::array<SplitPiece, kernels::kGmfssIfnetBlocks>, Refusal> gmfss_ifnet_pieces(
    std::span<const std::byte> graph, int height, int width);

// The layers of these blocks in the IFNet derived by gmfss_ifnet. Refused besides: ModelMismatch (another
// input or output, other layers).
using GmfssIfnetBlocks = std::array<std::vector<RifeNativeLayer>, kernels::kGmfssIfnetBlocks>;
std::expected<GmfssIfnetBlocks, Refusal> gmfss_ifnet_blocks(std::span<const std::byte> ifnet, int height,
                                                            int width);

// Version of the derivation: it goes into the file names.
inline constexpr std::string_view kGmfssFusedDerivation = "natif1";

// The IFNet and the manifest of fusion fusion (with fixed shape height × width), written next to it; what is
// already there and stays intact is kept. Returns the manifest's path. Refused: ModelUnreadable, those of
// gmfss_ifnet, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_gmfss_fused(const std::filesystem::path& fusion,
                                                                 int height, int width);

// Piece piece of folder dir (a ".gmfssfused" or ".gmfsspair" manifest), read back if it still has the
// fingerprint digest: the backend reads the native networks' weights there. Refused: ModelUnreadable (changed
// or unreadable), those of read_onnx_bytes.
std::expected<std::vector<std::byte>, Refusal> read_gmfss_piece(const std::filesystem::path& dir,
                                                                const std::string& piece,
                                                                const std::string& digest);

}  // namespace kirari::onnx
