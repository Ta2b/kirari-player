// What an engine that interpolates still holds of its previous pass, told to it before the next one: the same
// images at another instant (gpu::Engine::next_times_only), or those that follow, the last of the previous
// pass being the first of this one (next_pair_follows). Judged on the numbers of the images
// (WorkFrame::serial): equal numbers are the same pixels.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/log.h"
#include "gpu/backend.h"

namespace kirari::app::play {

// Count: the images that a pass reads, in the order of time.
template <std::size_t Count>
class KeptEncodings {
 public:
  // 0: an image without a number (not a source as ingested, or a failed write).
  using Images = std::array<std::uint64_t, Count>;

  // Before the pass of engine on images, which it reads in the input number buffer. If the backend refuses
  // the pass: forget.
  void announce(gpu::Engine& engine, const Images& images, std::uint32_t buffer = 0) {
    // Another engine in between has its own encodings: nothing is announced.
    const bool same_engine = engine_ == &engine;
    const bool known = !std::ranges::contains(images, 0U);
    if (same_engine && known && buffer_ == buffer && images_ == images) {
      engine.next_times_only();
      ++kept_;
    } else if (same_engine && follow(images)) {
      engine.next_pair_follows();
      ++followed_;
    } else if (same_engine && known) {
      ++after_gap_;
    } else {
      ++cold_;
    }
    engine_ = &engine;
    buffer_ = buffer;
    images_ = images;
  }
  // Nothing certain any more: a cut, a jump, a refused pass.
  void forget() { engine_ = nullptr; }

  void log(std::string_view who) const {
    if (kept_ + followed_ + after_gap_ + cold_ == 0) return;
    log_channel("gpu")->info(
        "{}: encodings reused on {} passes, the last image alone encoded on {}, all of them on {} after a "
        "pair without a pass and {} cold",
        who, kept_, followed_, after_gap_, cold_);
  }

 private:
  bool follow(const Images& images) const {
    const auto known = [](std::uint64_t number) { return number != 0; };
    return std::equal(images_.begin() + 1, images_.end(), images.begin()) &&
           std::all_of(images.begin(), images.end() - 1, known);
  }

  const gpu::Engine* engine_ = nullptr;  // of the previous pass; null: nothing certain
  std::uint32_t buffer_ = 0;
  Images images_{};
  std::uint64_t kept_ = 0;       // passes announced without an encoder
  std::uint64_t followed_ = 0;   // passes announced with only the last image to encode
  std::uint64_t after_gap_ = 0;  // everything encoded: the previous pair had no pass (held, skipped)
  std::uint64_t cold_ = 0;       // everything encoded: start, cut, jump, another engine, unnumbered image
};

}  // namespace kirari::app::play
