// The sets of recordings that the fused engines (RIFE, DistilDRBA, TemporalFix) keep per buffer views: found
// by their views, the least recently served removed first, and forgotten as soon as one of their buffers is
// destroyed, because its handle may already designate another buffer (destroyed_log.h). Each engine's copies
// had diverged: only NetEngine did this purge. NetEngine keeps its sets apart (profile timestamps, use
// counter).
#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/destroyed_log.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// Set: an io member (array of BufferView, null views included) and retire(RetiredRecordings&), which passes
// its recordings there.
template <class Set>
class RecordingSets {
 public:
  RecordingSets(const DestroyedLog& log, std::size_t capacity) : watch_(log), capacity_(capacity) {}

  // Frees the retired recordings that have stopped, then removes the sets one of whose buffers was destroyed
  // since the previous call. Afterwards, gone() says whether a view the engine keeps elsewhere (the input of
  // the previous call) is affected.
  void forget_destroyed(RetiredRecordings& retired) {
    retired.collect();
    if (!watch_.advance()) return;
    std::erase_if(sets_, [&](const std::unique_ptr<Set>& set) {
      const bool gone =
          std::ranges::any_of(set->io, [&](const BufferView& v) { return watch_.gone(v.buffer); });
      if (gone) set->retire(retired);
      return gone;
    });
  }

  bool gone(const BufferView& view) const { return watch_.gone(view.buffer); }

  // The set of these views, moved to the end of the list; nullptr otherwise.
  Set* find(std::span<const BufferView> io) {
    const auto found = std::ranges::find_if(
        sets_, [&](const std::unique_ptr<Set>& set) { return std::ranges::equal(set->io, io); });
    if (found == sets_.end()) return nullptr;
    std::rotate(found, found + 1, sets_.end());
    return sets_.back().get();
  }

  // The set of these views, kept from now on, without a recording, if there was none.
  Set& of(const decltype(Set::io)& io, RetiredRecordings& retired) {
    if (Set* found = find(io)) return *found;
    auto set = std::make_unique<Set>();
    set->io = io;
    return *keep(std::move(set), retired);
  }

  // Keeps set at the end of the list; at full capacity, the least recently served is removed first.
  Set* keep(std::unique_ptr<Set> set, RetiredRecordings& retired) {
    if (sets_.size() >= capacity_) {
      sets_.front()->retire(retired);
      sets_.erase(sets_.begin());
    }
    sets_.push_back(std::move(set));
    return sets_.back().get();
  }

 private:
  DestroyedWatch watch_;
  std::size_t capacity_;
  std::vector<std::unique_ptr<Set>> sets_;
};

}  // namespace kirari::gpu::vk
