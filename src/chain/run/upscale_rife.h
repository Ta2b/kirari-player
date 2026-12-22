// RIFE's passes in the gpu stage (upscale_stage.h), image or motion variant: the input, whose frames are
// written once per pair, on the measurement lane and in the other of the two inputs, then the instant alone;
// and what the fused RIFE has already encoded.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>

#include "chain/run/upscale_shared.h"
#include "chain/run/upscale_smooth.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"

namespace kirari::app::play {

class RifePasses {
 public:
  RifePasses(StageShared& shared, const SmoothHold& smooth) : shared_(shared), smooth_(smooth) {}
  // copies: the inputs in turn, one written while the other is still read (backend with several lanes).
  std::expected<void, Refusal> allocate(std::uint32_t copies);

  // The frames of the input are those of the previous pair.
  void new_pair() { in_pair_ = false; }
  // The pair's frames and instant t into the other input, before the pair's work: they are written while RIFE
  // is still reading the previous pair's.
  std::expected<void, Refusal> prepare(float t);
  // A pass of engine at instant t.
  std::expected<void, Refusal> run(gpu::Engine& engine, float t, std::span<gpu::Tensor> results);
  // RIFE's image at instant t, cropped into into.
  std::expected<void, Refusal> image(float t, const gpu::Tensor& into);
  // A cut or a jump: the encoding of the frames before it no longer serves.
  void forget() { encoded_ = {}; }
  std::uint64_t runs() const { return runs_; }
  void log() const;

 private:
  // The frames of each input by their number, A then B; 0 for a frame that is not a source as ingested
  // (smoothed B) or a failed write.
  using Images = std::array<std::uint64_t, 2>;
  struct Encoded {
    const gpu::Engine* engine = nullptr;  // null: nothing certain (start, cut, jump, failed pass)
    std::uint32_t buffer = 0;
    Images images{};
  };
  const gpu::Tensor& input() const { return inputs_[pair_]->tensor(); }
  // Without rewriting the grid if it is already there (rife_pair), otherwise everything (rife_input).
  std::expected<void, Refusal> write_pair(float t);
  // Instant t alone (rife_time) when the pair's frames are there and the backend can; nothing if it is too.
  std::expected<void, Refusal> write_instant(float t);
  // Tells the engine what its previous pass already encoded: the same frames in the same buffer, at another
  // instant (next_times_only), or the following pair, A being the B of its previous pass
  // (next_pair_follows).
  void announce(gpu::Engine& engine);

  StageShared& shared_;
  const UpscaleSetup& setup_ = shared_.setup;
  const SourceFrames& frames_ = shared_.frames;
  const SmoothHold& smooth_;
  std::uint32_t copies_ = 1;
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> inputs_;  // 1 × rife_planes × ph × pw
  std::unique_ptr<gpu::TensorBuffer> out_;                    // image variant: 1 × 3 × ph × pw
  std::uint32_t pair_ = 0;                                    // the input of the current pair
  std::array<Images, 2> images_{};
  std::array<bool, 2> mesh_{};  // the input holds the grid, written by a rife_input
  bool in_pair_ = false;        // the input holds the current pair's frames
  float in_t_ = 0.0F;           // and this instant
  bool time_op_ = true;         // false if the backend has no rife_time
  bool pair_op_ = true;         // false if the backend has no rife_pair
  Encoded encoded_;             // the last pass carried through
  std::uint64_t runs_ = 0;
  std::uint64_t kept_ = 0;       // passes announced without an encoder (same pair)
  std::uint64_t followed_ = 0;   // passes announced with only B to encode
  std::uint64_t after_gap_ = 0;  // A and B encoded: the previous pair had no pass
  std::uint64_t cold_ = 0;       // A and B encoded: start, cut, jump, another engine, smoothed B
};

}  // namespace kirari::app::play
