// RIFE's motion variant in the gpu stage (upscale_stage.h): the motion of the pair, estimated by RIFE and
// warped at the output (kernels/spec/warp.h).
//
// One pass at the middle of the pair, whose maximum motion says whether it is enough for the whole pair;
// otherwise one pass at each instant. Without "keep the poses", a pair with a single instant outside the
// middle only has the pass of that instant. When the previous pair moved a lot, the middle pass is skipped:
// RIFE runs at every instant from the start (×3: two passes instead of three), and the maximum motion of the
// first instant, scaled to the middle and read back without waiting at the next pair, says whether it takes
// the middle pass back. Without the poses, every other pair waits for the maximum motion of its own middle,
// with the poses as without: decided on the previous pair, the first strong pair after a calm one kept the
// extrapolated middle (doubled outlines).
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>

#include "chain/run/host_waits.h"
#include "chain/run/upscale_grid.h"
#include "chain/run/upscale_rife.h"
#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_span.h"
#include "chain/run/upscale_warp.h"
#include "core/cadence.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

class RifeMotion {
 public:
  RifeMotion(StageShared& shared, RifePasses& passes, SpanStage& span, const OutputPlan& plan)
      : shared_(shared), passes_(passes), span_(span), plan_(plan) {}
  std::expected<void, Refusal> allocate();

  // --- The arriving frame ---

  // Keep the poses (kernels/spec/poses.h): how much the last pair moved. follows: the arriving pair really
  // comes after it; held: the arriving pair is a held drawing (identical), which does not move.
  void new_pair(bool follows, bool held);
  // The last pair is a held drawing; and the one before it.
  bool last_held() const { return now_ == PairMotion::Still; }
  bool before_held() const { return before_ == PairMotion::Still; }
  // Strong motion of the last measured pair.
  bool strong() const { return strong_; }
  // The measurement in flight read back (without waiting: a pair has passed).
  std::expected<void, Refusal> settle();
  // A cut or a jump: neither the motion nor the encoding of the frames before it serves any more.
  void forget();
  // Another pair of motions: the previous pair's serves to keep the poses.
  void next_middle() { mid_ ^= 1U; }
  // The first instant RIFE will estimate, for RifePasses::prepare; its rife_time corrects a wrong forecast.
  float first_instant() const;
  // The pair decided and its passes queued at its arrival (upscale_early.cpp), if allowed and possible.
  std::expected<void, Refusal> early(bool allowed);

  // --- Outputs ---

  // The intermediate frame of output `output` of the plan, from the two sources into out. first: the first
  // one of the pair that is computed, which decides the pair if its arrival did not.
  std::expected<void, Refusal> interpolate(std::uint32_t output, bool first, const WarpSources& from,
                                           const Target& out);

  void log() const;
  void log_early() const;
  void log_waits() { waits_.log("from motion"); }

 private:
  struct Buffers {
    std::unique_ptr<gpu::TensorBuffer> flow;  // 1 × 4 × ph × pw
    std::unique_ptr<gpu::TensorBuffer> mask;  // 1 × 1, same size
  };
  // Unknown after a cut, a jump, a non-interpolated pair: the warp is then the simple one.
  enum class PairMotion : std::uint8_t { Unknown, Still, Moving };

  std::expected<void, Refusal> allocate(Buffers& into) const;  // those it does not have yet
  gpu::Motion motion_of(const Buffers& buffers) const;
  // A pass at instant t into the buffers of into; returns into.
  std::expected<gpu::Motion, Refusal> run(float t, const gpu::Motion& into);
  // The pass of output `output`: the one queued at arrival, or run now.
  std::expected<gpu::Motion, Refusal> instant_motion(std::uint32_t output, float t);
  std::optional<gpu::Motion> early_buffers(std::uint32_t output);

  // The motion goes straight to instant t, without a middle pass: without "keep the poses", when the previous
  // pair moved a lot (several instants), or when the pair has only one instant, outside the middle.
  bool goes_direct(float t) const;
  // What the pair decides (direct_, single_run_, poses_, strong motion, and the middle pass).
  std::expected<void, Refusal> decide(float t);
  std::expected<void, Refusal> decide_with_poses(const gpu::Motion& middle, float t);
  std::expected<void, Refusal> decide_on_middle(const gpu::Motion& middle);
  // Does instant t take a RIFE pass of its own, once the pair is decided? False for the middle and the
  // instants derived from it (poses, calm pair).
  bool own_pass(float t) const;
  // The decided pair in the log's count, by the RIFE passes its instants take.
  void count_passes();

  // The maximum motion of a pass, launched for the next pair; scale: into the maximum motion at the middle.
  void measure_for_next(const gpu::Motion& motion, float scale);
  // At the first instant t of a pair taken from the start.
  void measure_direct(const gpu::Motion& motion, float t);
  // With the poses, a pair with an instant outside the middle waits for its own middle measurement. True if
  // the result is already available, also for the next pair.
  std::expected<bool, Refusal> measure_own_pair(const gpu::Motion& middle, float t);
  void keep_measure(float biggest);
  std::expected<float, Refusal> read_back(std::uint64_t ticket, const gpu::Motion& motion);

  StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  RifePasses& passes_;
  SpanStage& span_;
  const OutputPlan& plan_;

  std::array<Buffers, 2> mids_;  // at the middle of the pair, in turn
  std::uint32_t mid_ = 0;        // that of the current pair
  Buffers other_;                // that of an instant other than the middle

  PairMotion before_ = PairMotion::Unknown;
  PairMotion now_ = PairMotion::Unknown;
  bool poses_ = false;       // keep the poses for the current pair (setting read at its start)
  bool single_run_ = false;  // the current pair has only one pass, at the middle
  bool direct_ = false;      // the current pair runs RIFE at every instant, without a middle pass
  // Strong motion: decided on motion_, the maximum motion at the middle (RIFE pixels); middle_reaches
  // (rife_plan.h) also derives from it the instants of a strong pair that the middle still serves
  // (PlaySettings::strong_middle). Forgotten at a cut or a jump.
  bool strong_ = false;
  float motion_ = 0.0F;
  struct Pending {
    std::uint64_t ticket = 0;  // 0: none
    float scale = 1.0F;
    bool known = false;  // false after a cut or a jump: read back, but ignored
  };
  Pending pending_;
  bool measures_ahead_ = true;  // false if the backend has no flow_max_start

  // Passes at arrival: one buffer per output, allocated at the first pair that wants them.
  struct Early {
    std::array<Buffers, core::kMaxInstantsPerPair> buffers;
    std::array<std::optional<gpu::Motion>, core::kMaxInstantsPerPair> runs;  // per output of the pair
    bool ready = false;    // the pair is decided at its arrival
    bool refused = false;  // an allocation refused: the passes come back to the slot
    std::uint64_t pairs = 0;
    std::uint64_t passes = 0;
  };
  Early early_;

  std::uint64_t single_pairs_ = 0;
  std::uint64_t multi_pairs_ = 0;
  std::uint64_t direct_pairs_ = 0;    // of which without a middle pass
  std::uint64_t strong_derived_ = 0;  // instants of strong pairs derived from the middle (strong_middle)
  HostWaits waits_;                   // readbacks of the maximum motion
};

}  // namespace kirari::app::play
