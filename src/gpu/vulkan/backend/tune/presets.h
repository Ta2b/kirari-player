// Preset tables of the Vulkan engine, in the manner of MIOpen (its "find-db" shipped per architecture) but as
// a short list, like CLBlast: for each layer signature, the three best variants recorded on a card of the
// family, with their time relative to the fastest. Key of a table: family × driver type × candidates version
// × lowering version; a table of another candidates or lowering version is ignored. The tables are generated
// from the autotuner cache (tune/presets.cpp, tools/vk/presets_from_cache.py); this file only keeps their
// shape and the lookup, without a device.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net {

// The variants kept per signature: enough for a neighbouring card to find a variant that agrees, and for the
// short list of an unknown card (TuneMode::ShortList), which only measures them.
inline constexpr std::size_t kPresetRanks = 3;

struct PresetChoice {
  std::string_view variant;  // empty: rank absent
  std::string_view tuning;   // as in the cache: "64,2,1"
  double relative = 1.0;     // median relative to that of the fastest of the layer
};

// The ranks in the order the autotuner ranks them: its choice first (at close speed, the variant with float
// sums wins), then the others by increasing time.
struct PresetEntry {
  std::uint64_t signature = 0;
  std::array<PresetChoice, kPresetRanks> ranked{};
};

// driver: the driver under which the table was recorded; nothing, a table valid for all (RADV and the AMD
// driver rank the matrix variants differently).
struct PresetTable {
  GpuFamily family = GpuFamily::Unknown;
  std::optional<DriverKind> driver;
  std::string_view candidates;  // candidate_set() of the recorded card
  std::uint32_t lowering = 0;   // kLoweringVersion of the recording
  std::span<const PresetEntry> entries;
  // The identity of the recording, for the log and a release guard that would compare it: the driver versions
  // (DeviceProfile::driver_build) and the cards of the source caches. Chooses nothing.
  std::string_view driver_build;
  std::string_view cards;
};
std::span<const PresetTable> preset_tables();

// The family whose table serves a family without a table. Deduced, not measured: Ampere and Blackwell take
// Ada (same tensor cores with 16 × 16 × 16 tiles, same shader compiler in the driver); RDNA 3 and 4 take RDNA
// 2 (AmdBeforeRdna3), whose table carries no matrix variant: its ranks only serve the layers without matrices
// (drops_matrices, short_list).
std::optional<GpuFamily> neighbour_family(GpuFamily family);

// The tables that serve a card: its family's, the neighbour's. A table of the family or of the neighbour, for
// the right driver, but of another candidates or lowering version, is ignored and reported in `ignored` (one
// log line each). A table tied to the driver goes before a table valid for all.
struct PresetSelection {
  const PresetTable* own = nullptr;
  const PresetTable* neighbour = nullptr;
  std::vector<std::string> ignored;
};
PresetSelection select_presets(std::span<const PresetTable> tables, GpuFamily family, DriverKind driver,
                               std::string_view candidates, std::uint32_t lowering);

// One log line: the family's table and the neighbour's that were kept, with their identity, or the absence of
// a table (default choice, without measurement).
std::string describe(const PresetSelection& selection, GpuFamily family);

// The ranks of a signature in the table, in its order, reduced to those that are among the candidates;
// unreadable settings are ignored.
std::vector<KernelChoice> ranked_choices(const PresetTable& table, std::uint64_t signature,
                                         std::span<const KernelChoice> candidates);

// What the table recorded for `chosen` at a signature: its time and that of the best rank that `rounds` does
// not flag, both relative to the fastest rank of the layer, as measured on the table's card. Nothing when the
// table lacks either for this layer.
struct TableGain {
  double chosen = 1.0;
  double exact = 1.0;
};
std::optional<TableGain> table_gain(const PresetTable& table, std::uint64_t signature,
                                    const KernelChoice& chosen, bool (*rounds)(const KernelChoice&));

// A variant on cooperative matrices: coopmat and its variations, vertical Winograd (cN_wino, float16 or float
// sums).
bool matrix_variant(const KernelChoice& choice);

// Do a neighbour's ranks remove the matrices? True when the layer's candidates carry some (the card has them,
// allowed) and the ranks none: an RDNA 2 table served to a Radeon 860M (RDNA 3.5).
bool drops_matrices(std::span<const KernelChoice> ranks, std::span<const KernelChoice> candidates);

// The short list (TuneMode::ShortList) of a layer that only the neighbour knows: the direct kernel, reference
// of the outputs, then the ranks, then the first matrix candidate when the ranks have none.
std::vector<KernelChoice> short_list(std::span<const KernelChoice> ranks,
                                     std::span<const KernelChoice> candidates);

// The settings of a choice as in the cache ("64,2,1") and the reverse; an unreadable value: nothing.
std::string tuning_text(const KernelChoice& choice);
std::optional<std::vector<std::uint32_t>> tuning_of(std::string_view text);

}  // namespace kirari::gpu::vk::net
