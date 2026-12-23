// The recording sets of the fused engines (compute/recording_sets.h): found by their views, the least
// recently served evicted first, and forgotten when one of their buffers is destroyed, even if its handle
// then comes back for another buffer. Without a device: dummy handles and sets without recordings.
#include "gpu/vulkan/compute/recording_sets.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::gpu::vk;

namespace {

// A non-dispatchable handle: a pointer on 64 bits, an integer elsewhere (destroyed_log.h, handle_word).
template <class Handle = VkBuffer>
Handle fake_buffer(std::uint64_t word) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<Handle>(static_cast<std::uintptr_t>(word));
  } else {
    return static_cast<Handle>(word);
  }
}

BufferView view(std::uint64_t word, VkDeviceSize offset = 0) {
  return BufferView{.buffer = fake_buffer(word), .offset = offset, .size = 64};
}

struct FakeSet {
  std::array<BufferView, 2> io{};
  std::vector<std::uint64_t>* retired_log = nullptr;
  void retire(RetiredRecordings&) const {
    retired_log->push_back(kirari::gpu::vk::handle_word(io[0].buffer));
  }
};

struct Sets {
  DestroyedLog log;
  RetiredRecordings retired;
  std::vector<std::uint64_t> retired_log;
  RecordingSets<FakeSet> sets{log, 2};

  FakeSet* keep(std::uint64_t first, std::uint64_t second) {
    auto set = std::make_unique<FakeSet>();
    set->io = {view(first), view(second)};
    set->retired_log = &retired_log;
    return sets.keep(std::move(set), retired);
  }
  FakeSet* find(std::uint64_t first, std::uint64_t second) {
    const std::array io{view(first), view(second)};
    return sets.find(io);
  }
};

TEST_CASE("recording sets: found by their views, the least recently used evicted",
          "[vk_compute][recording_sets][no_device]") {
  Sets s;
  CHECK(s.find(1, 2) == nullptr);
  FakeSet* a = s.keep(1, 2);
  FakeSet* b = s.keep(3, 4);
  CHECK(s.find(1, 2) == a);
  CHECK(s.find(3, 4) == b);
  CHECK(s.find(2, 1) == nullptr);
  // Same buffer, other offset: another view.
  const std::array shifted{view(1, 64), view(2)};
  CHECK(s.sets.find(shifted) == nullptr);
  // a served after b: at full capacity, b goes.
  CHECK(s.find(1, 2) == a);
  s.keep(5, 6);
  CHECK(s.retired_log == std::vector<std::uint64_t>{3});
  CHECK(s.find(3, 4) == nullptr);
  CHECK(s.find(1, 2) == a);
}

TEST_CASE("recording sets: a destroyed buffer makes its sets forgotten, once",
          "[vk_compute][recording_sets][no_device]") {
  Sets s;
  s.keep(1, 2);
  FakeSet* other = s.keep(3, 4);
  s.sets.forget_destroyed(s.retired);
  CHECK(s.retired_log.empty());
  s.log.note(2);
  s.sets.forget_destroyed(s.retired);
  CHECK(s.retired_log == std::vector<std::uint64_t>{1});
  CHECK(s.sets.gone(view(2)));
  CHECK_FALSE(s.sets.gone(view(3)));
  CHECK(s.find(1, 2) == nullptr);
  CHECK(s.find(3, 4) == other);
  // Handle 2 comes back for another buffer: without a new destruction, it is no longer reported destroyed and
  // its new set stays.
  FakeSet* again = s.keep(1, 2);
  s.sets.forget_destroyed(s.retired);
  CHECK_FALSE(s.sets.gone(view(2)));
  CHECK(s.find(1, 2) == again);
}

TEST_CASE("recording sets: an overflowed log makes everything forgotten",
          "[vk_compute][recording_sets][no_device]") {
  Sets s;
  s.keep(1, 2);
  s.keep(3, 4);
  for (std::size_t i = 0; i <= DestroyedLog::kCapacity; ++i) s.log.note(1000 + i);
  s.sets.forget_destroyed(s.retired);
  CHECK(s.retired_log.size() == 2);
  CHECK(s.sets.gone(view(7)));
  CHECK(s.find(1, 2) == nullptr);
  CHECK(s.find(3, 4) == nullptr);
}

}  // namespace
