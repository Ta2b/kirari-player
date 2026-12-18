// GMFSS Fortuna Union's pair for the native CUDA kernels (docs/interpolation.md): a manifest (".gmfsspair")
// that sets the fusion's size and the motion's, and names the FP16 pair whose weights the kernels read, with
// its size and SHA-256.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

// The GMFlow flows the kernels read: level 1/2/3, then the reverse direction.
inline constexpr int kGmfssPairFlows = 6;

// The manifest (".gmfsspair") the backend reads: the fusion's size and the FP16 pair whose weights are read,
// in the manifest's folder, with its size and SHA-256.
inline constexpr std::string_view kGmfssPairExtension = ".gmfsspair";

struct GmfssPairManifest {
  int height = 0;
  int width = 0;
  // The size at which GMFlow estimates the motion in direct CUDA (motion at 720p); 0: the fusion's.
  int motion_height = 0;
  int motion_width = 0;
  std::vector<std::string> pieces;  // the weights' pair, alone
  std::vector<std::uint64_t> sizes;
  std::vector<std::string> digests;
};

std::string format_gmfss_pair_manifest(const GmfssPairManifest& manifest);
// Refused: FieldOutOfRange (absent or unknown field, another version, size not a multiple of 32, another
// number of pieces).
std::expected<GmfssPairManifest, Refusal> parse_gmfss_pair_manifest(std::string_view text);
// The manifest of file path, read then parsed. Refused: FileUnreadable, those of parse_gmfss_pair_manifest.
std::expected<GmfssPairManifest, Refusal> load_gmfss_pair_manifest(const std::filesystem::path& path);

bool is_gmfss_pair_manifest(const std::filesystem::path& path);

// Version of the derivation: it goes into the file names. "natif1" added a "flow" that TensorRT built; its
// files are erased at the next derivation.
inline constexpr std::string_view kGmfssPairDerivation = "natif2";

// The manifest of pair pair (FP16), written next to it: the caller passes the copy derived into its derived
// folder (static_gmfss), never the installed pair. A manifest already there and intact is kept. Returns its
// path. motion_height × motion_width (0: the fusion) goes into the manifest and into its name. Refused:
// ShapeInvalid (size), ModelUnreadable, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_gmfss_pair(const std::filesystem::path& pair, int height,
                                                                int width, int motion_height = 0,
                                                                int motion_width = 0);

}  // namespace kirari::onnx
