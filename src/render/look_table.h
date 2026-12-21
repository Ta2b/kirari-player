// The single-table look (GradeParams::look_table): the whole stack, softened toe and domains included,
// evaluated on the GPU at the 129³ nodes of a 3D table, then read with a single trilinear lookup per pixel
// instead of walking the nineteen slots. Internal to render: Grade puts it in place of the look hook.
//
// The table is built by a compute pass at the first render that asks for it, and redone at the render that
// follows a change of strength, LUT or domain, without re-reading a hook. The look pass itself (16 × 16
// tiles, --clean-looks neighborhood) is the text of anime-hdr-look.hook, where only ajl_look() reads the
// table: the exact path stays that of the tests and of the double-precision computations (output_tune,
// sample_chain).
//
// An approximation: at 129 points, a few 10-bit PQ codes at worst on the stack's folds (saturated blue), a
// fraction of a code on average.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string_view>

#include <libplacebo/shaders/custom.h>

#include "core/types.h"
#include "render/cube_lut.h"

namespace kirari::render {

// Nodes per axis: 4 per cell of the 33-point LUTs, whose grid thus falls on nodes (the first LUT of the stack
// is exact there). 129³ × 16 bytes: 34 MB of video memory.
inline constexpr int kLookTableSize = 129;

class LookTable {
 public:
  // Refusal if the GPU has no rgba32f format readable with trilinear filtering and writable by a compute
  // pass.
  static std::expected<std::unique_ptr<LookTable>, Refusal> create(pl_gpu gpu,
                                                                   pl_hook_stage stage = PL_HOOK_OUTPUT);
  ~LookTable();
  LookTable(const LookTable&) = delete;
  LookTable& operator=(const LookTable&) = delete;
  LookTable(LookTable&&) = delete;
  LookTable& operator=(LookTable&&) = delete;

  // The look hook text as Grade gives it to libplacebo (marks replaced) and its distinct LUTs, in the order
  // of its textures AJG_LUT, AJG_LUT2… Remakes the LUT textures; the table will be redone.
  std::expected<void, Refusal> set_looks(std::string_view look_hook_text,
                                         std::span<const CubeLut* const> textures);

  // The look's //!PARAM, as Grade writes them into the exact hook.
  struct Inputs {
    std::array<float, kLookSlots> mixes{};
    float white = 203.0F;
    float pq = 0.0F;
    float toe = 0.0F;
    float gamma = 2.4F;
    float clean = 0.0F;
    bool on = false;
    friend bool operator==(const Inputs&, const Inputs&) = default;
  };
  void set_inputs(const Inputs& inputs);

  const pl_hook* hook() const;
  // The table builds since creation (tests).
  std::uint64_t builds() const;
  // A build or a pass failed at render time: libplacebo then drops the hook for the renderer's life, and the
  // look would vanish without a word (Grade falls back on the exact hook).
  bool failed() const;

 private:
  struct Impl;
  explicit LookTable(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::render
