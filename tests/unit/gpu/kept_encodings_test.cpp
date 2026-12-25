// The images that an engine that interpolates keeps encoded from one call to the next (gpu/image_ring.h):
// what a call encodes depending on what was announced, and in which slots.
#include <array>
#include <cstddef>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "gpu/image_ring.h"

namespace kirari::gpu {
namespace {

using Ring = ImageRing<std::array<int, 2>>;

constexpr Ring::Inputs kOneBuffer{1, 2}, kAnother{3, 4};

// The slots of an engine, each with the number of the image that was encoded there.
class Slots {
 public:
  explicit Slots(unsigned images) : ring(images), held_(images, -1) {}

  // A call on the images first, first + 1…: how many it encodes. Each must then be in its slot.
  int call(const Ring::Inputs& inputs, int first) {
    const Ring::Pass pass = ring.next(inputs);
    int encoded = 0;
    for (unsigned i = 0; i < held_.size(); ++i) {
      if (!ring.encodes(pass, i)) continue;
      held_[ring.slot(pass, i)] = first + static_cast<int>(i);
      ++encoded;
    }
    for (unsigned i = 0; i < held_.size(); ++i)
      CHECK(held_[ring.slot(pass, i)] == first + static_cast<int>(i));
    return encoded;
  }

  Ring ring;

 private:
  std::vector<int> held_;
};

TEST_CASE("Kept encodings: a call only encodes what the announced one does not have", "[gpu]") {
  const unsigned images = GENERATE(2U, 3U);  // RIFE's pair, DistilDRBA's trio
  const int all = static_cast<int>(images);
  Slots slots(images);
  CHECK(slots.call(kOneBuffer, 0) == all);
  slots.ring.announce_same();
  CHECK(slots.call(kOneBuffer, 0) == 0);
  // One image further, more times than there are slots, in the two buffers in turn, then once more the same.
  for (int first = 1; first < 6; ++first) {
    slots.ring.announce_follows();
    CHECK(slots.call(first % 2 == 0 ? kOneBuffer : kAnother, first) == 1);
  }
  slots.ring.announce_same();
  CHECK(slots.call(kAnother, 5) == 0);
  CHECK(slots.ring.counts().all == 1);
  CHECK(slots.ring.counts().last == 5);
  CHECK(slots.ring.counts().none == 2);
}

TEST_CASE("Kept encodings: nothing is reused without an announcement that holds", "[gpu]") {
  Slots slots(3);
  // Before any call.
  slots.ring.announce_follows();
  CHECK(slots.call(kOneBuffer, 0) == 3);
  CHECK((slots.ring.last() != nullptr && *slots.ring.last() == kOneBuffer));
  // An announcement serves once.
  slots.ring.announce_same();
  CHECK(slots.call(kOneBuffer, 0) == 0);
  CHECK(slots.call(kOneBuffer, 7) == 3);
  // The same images, in another buffer than the previous call: not what was announced.
  slots.ring.announce_same();
  CHECK(slots.call(kAnother, 7) == 3);
  // The refusal of a call, before or after the engine was asked for its pass.
  slots.ring.announce_follows();
  slots.ring.drop_hint();
  CHECK(slots.call(kAnother, 20) == 3);
  slots.ring.forget();
  CHECK(slots.ring.last() == nullptr);
  slots.ring.announce_follows();
  CHECK(slots.call(kAnother, 21) == 3);
}

}  // namespace
}  // namespace kirari::gpu
