// A model derived from a shipped ONNX (RIFE's motion variant, DistilDRBA at the fixed size): written once in
// the player's data folder, never next to the model nor in the repository, under a name that carries the
// source model's fingerprint.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

// The transformations' version: to be raised with any fix of one of them.
inline constexpr int kDerivedModelVersion = 2;

using ModelTransform =
    std::function<std::expected<std::vector<std::byte>, Refusal>(std::span<const std::byte> model)>;

// dir/<source name>-<suffix>-t<kDerivedModelVersion>-<first 16 digits of source's SHA-256>.onnx, created by
// transform if it is missing or no longer has the bytes whose SHA-256 is kept next to it (<file>.sha256),
// written next to it then renamed: never a half-written file. The old derivatives of the same source and the
// same suffix are then removed. Refusals: transform's, ModelUnreadable, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derived_model(const std::filesystem::path& source,
                                                            std::string_view suffix,
                                                            const std::filesystem::path& dir,
                                                            const ModelTransform& transform);

// The sizes kept per family of fixed-size derivatives: one per played video definition, about 10 MB each for
// DistilDRBA.
inline constexpr int kDerivedSizesKept = 4;

// Purge of a family's fixed-size derivatives: the files of dir named <family><w>x<h>-<rest>. used is the one
// that has just served, and its date is refreshed. sha16 is the source's fingerprint (16 hexadecimal digits);
// empty, the one that ends used's name, before the extension (nothing is removed if it is not one). The files
// whose name does not carry this fingerprint (replaced source) and those of an earlier version of the family
// ("<model>-fusion2-" for "<model>-fusion3-") are removed; of the others, only the keep most recently served
// sizes remain. Returns the number of removed files; a deletion failure is ignored.
int purge_sized_derivatives(const std::filesystem::path& dir, std::string_view family,
                            const std::filesystem::path& used, int keep = kDerivedSizesKept,
                            std::string_view sha16 = {});

}  // namespace kirari::app::play
