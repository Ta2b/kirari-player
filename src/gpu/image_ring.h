// The images that an engine that interpolates keeps encoded from one call to the next, CUDA or Vulkan: the
// two of a pair for RIFE, the three of a trio for DistilDRBA. They turn in as many slots. When a call starts
// from the last images of the previous one, as announced (Engine::next_times_only, next_pair_follows), only
// its last image is encoded, in the slot of the one that leaves; when it takes the same ones, none is.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace kirari::gpu {

// From: where the images of a call come from, comparable: addresses, or views of buffers.
template <class From>
class ImageRing {
 public:
  using Inputs = From;
  // The encoder's work at a call: all the images, the last one, none.
  enum class Encode : std::uint8_t { kAll, kLast, kNone };
  struct Pass {
    Encode encode = Encode::kAll;
    unsigned first = 0;  // the slot of the first image, those of the others after it
  };
  // The calls by encoder work, since the start.
  struct Counts {
    std::uint64_t all = 0;
    std::uint64_t last = 0;
    std::uint64_t none = 0;
  };

  explicit ImageRing(unsigned images) : images_(images) {}

  // The announcement of the next call.
  void announce_same() { hint_ = Hint::kSame; }
  void announce_follows() { hint_ = Hint::kFollows; }
  void drop_hint() { hint_ = Hint::kNone; }

  // The pass that the next call will make on inputs, as announced.
  Pass coming(const Inputs& inputs) const {
    if (kept_ && hint_ == Hint::kSame && kept_->inputs == inputs)
      return {.encode = Encode::kNone, .first = kept_->first};
    if (kept_ && hint_ == Hint::kFollows)
      return {.encode = Encode::kLast, .first = (kept_->first + 1) % images_};
    return {};
  }
  // The pass of a call on inputs, which uses up its announcement and is taken to end well: forget() if it
  // does not.
  Pass next(const Inputs& inputs) {
    const Pass pass = coming(inputs);
    drop_hint();
    kept_ = Kept{.inputs = inputs, .first = pass.first};
    ++counts_[static_cast<std::size_t>(pass.encode)];
    return pass;
  }
  // The inputs of the last call, if it ended well.
  const Inputs* last() const { return kept_ ? &kept_->inputs : nullptr; }
  // Nothing of what the slots hold is known any more.
  void forget() {
    kept_.reset();
    drop_hint();
  }

  // The first image, in the order of time, that a pass encodes, with all those after it; past the last: none.
  unsigned from(const Pass& pass) const {
    return pass.encode == Encode::kAll ? 0 : pass.encode == Encode::kLast ? images_ - 1 : images_;
  }
  // Of an image of a pass, in the order of time: its slot, whether the encoder writes it.
  unsigned slot(const Pass& pass, unsigned image) const { return (pass.first + image) % images_; }
  bool encodes(const Pass& pass, unsigned image) const { return image >= from(pass); }
  Counts counts() const { return {.all = counts_[0], .last = counts_[1], .none = counts_[2]}; }

 private:
  enum class Hint : std::uint8_t { kNone, kSame, kFollows };
  struct Kept {
    Inputs inputs{};
    unsigned first = 0;
  };
  unsigned images_;
  Hint hint_ = Hint::kNone;
  std::optional<Kept> kept_;  // of the last call, if it ended well
  std::array<std::uint64_t, 3> counts_{};
};

}  // namespace kirari::gpu
