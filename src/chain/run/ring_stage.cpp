// The gpu thread of the vertical slice: the contract is in ring_stage.h.
#include "chain/run/ring_stage.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <type_traits>
#include <utility>
#include <variant>

#include "chain/run/stage_blame.h"
#include "core/clock.h"
#include "core/thread.h"
#include "core/thread_role.h"
#include "core/trace.h"

namespace kirari::app::play {

// --- Life cycle and input ---

RingStage::RingStage(VideoStageInit init, std::uint32_t slots, std::uint32_t generation,
                     std::size_t extra_frames)
    : init_(std::move(init)),
      generation_(generation),
      max_frames_(kMaxFrames + extra_frames),
      inbox_(StageInbox::Bounds{max_frames_, slots, 16, 4, 4}),
      released_(slots, 0),
      free_(slots, true) {}

RingStage::~RingStage() {
  stop();
}

void RingStage::stop() {
  thread_.request_stop();
  if (thread_.joinable()) thread_.join();
}

std::expected<void, Refusal> RingStage::start(std::string_view name) {
  auto thread =
      start_thread(name, init_.report, [this](const std::stop_token& stop, const ThreadReport& report) {
        set_thread_role(ThreadRole::Playback);
        run(stop, report);
      });
  if (!thread) return std::unexpected(std::move(thread.error()));
  thread_ = std::move(*thread);
  return {};
}

bool RingStage::try_push(DecodedFrame&& frame) {
  if (in_flight_.fetch_add(1) >= max_frames_ || !inbox_.try_push(std::move(frame))) {
    --in_flight_;
    return false;
  }
  return true;
}

bool RingStage::post(const Flush& flush) {
  if (!inbox_.try_push(Flush{flush})) return false;
  posted_epoch_.store(flush.epoch);
  return true;
}

bool RingStage::post(const StreamEnd& end) {
  // Before the message, which only wakes the thread: it then finds the end already there.
  const std::int64_t before = end_epoch_.exchange(end.epoch);
  if (inbox_.try_push(StreamEnd{end})) return true;
  end_epoch_.store(before);
  return false;
}

// --- Thread loop ---

void RingStage::run(const std::stop_token& stop, const ThreadReport& report) {
  while (true) {
    // Waiting for a slot: woken every kHealthAfterUs to ask the subclass whether the device still answers;
    // otherwise, a plain wait.
    auto message = [&] {
      if (slot_wait_since_us_ == 0) return inbox_.wait(stop);
      KIRARI_TRACE("ring.slot_wait");
      return inbox_.wait_for(stop, std::chrono::microseconds(kHealthAfterUs));
    }();
    if (!message) {
      if (stop.stop_requested()) return;
      if (slot_wait_since_us_ != 0 && !failed_ && host_now_us() - slot_wait_since_us_ >= kHealthAfterUs) {
        if (auto healthy = health(); !healthy) {
          fail(report, healthy.error());
          slot_wait_since_us_ = 0;
          emit(report);  // the failed stage drops what is waiting
        }
      }
      continue;
    }
    bool quit = false;
    const auto take = [&](StageInbox::Message& taken) {
      std::visit(
          [&](auto& m) {
            using M = std::decay_t<decltype(m)>;
            if constexpr (std::is_same_v<M, DecodedFrame>) {
              pending_.push_back(std::move(m));
            } else if constexpr (std::is_same_v<M, SlotFree>) {
              // A SlotFree from another ring, or outside the slots, is ignored (core/ring.h).
              if (m.generation == generation_ && m.slot < free_.size()) {
                free_[m.slot] = true;
                released_[m.slot] = m.semaphore_value;
              }
            } else if constexpr (std::is_same_v<M, Flush>) {
              epoch_ = m.epoch;
              gap_ = false;  // the frames that a Same output announced will not come
            } else if constexpr (std::is_same_v<M, Command>) {
              quit = quit || std::holds_alternative<cmd::Quit>(m);
            }
          },
          taken);
    };
    take(*message);
    // Everything already waiting before producing: the next frame that arrived behind the head is then in
    // pending_, and outputs() can ingest and measure it ahead (next()).
    while (!quit) {
      auto more = inbox_.try_pop();
      if (!more) break;
      take(*more);
    }
    if (quit) return;
    emit(report);
  }
}

// --- Emission to the ring ---

void RingStage::fail(const ThreadReport& report, const Refusal& refusal) {
  failed_ = true;  // a refused frame stops the video: the OSD says so, main stops playback
  if (refusal.code == RefusalCode::SourceResized) {  // main reopens the chain at the new size
    resized_ = pending_.front();
    resized_->data.reset();  // the decoder's buffer goes back to its pool
    report(refusal);
    return;
  }
  // Fatal for main through its key, the code kept: DeviceLost says "restart" and triggers the restart. The
  // stage named by the refusal stays in the key: main only removes that one.
  Refusal fatal = refusal;
  fatal.key = fatal_stage_key(refusal.key);
  report(fatal);
}

RingFrame RingStage::ring_frame(const Output& produced, const DecodedFrame& frame, std::uint32_t slot,
                                std::uint64_t ready, std::int64_t submitted_us) const {
  const SourceAt source = produced.shown.value_or(source_at(frame));
  // Before the frame, the output comes from its pair: the source that follows is the frame.
  const bool own = produced.left == frame.id && produced.right == frame.id;
  const DecodedFrame* follows = own ? next() : &frame;
  const bool as_is = produced.left == produced.right;
  const core::Ratio renewed = produced.again.num != 0 ? produced.again : produced.t;
  return RingFrame{.slot = slot,
                   .generation = generation_,
                   .pts_us = produced.pts_us,
                   .source_us = as_is ? source.pts_us : kNoPts,
                   .file_us = as_is ? source.file_us : produced.file_us,
                   .next_file_us = follows != nullptr ? follows->file_us : kNoPts,
                   .between = as_is ? std::nullopt : produced.between,
                   .left = produced.left,
                   .right = produced.right,
                   .pair = produced.before_pair ? produced.right : frame.id,
                   .t_num = produced.t.num,
                   .t_den = produced.t.den,
                   .repeated = produced.repeated,
                   .uninterpolated = produced.uninterpolated || gap_,
                   .planned_gap_us = planned_gap_us(front_done_),
                   .spacing_us = spacing_us(),
                   .debanded = produced.debanded,
                   .graded = produced.graded,
                   .epoch = frame.epoch,
                   .ready_value = ready,
                   .submitted_us = submitted_us,
                   .sample_aspect = source.sample_aspect,
                   .grain = source.grain,
                   .grain_salt = grain_salt(renewed.num, renewed.den)};
}

bool RingStage::waits_ahead() const {
  const std::size_t wanted = frames_ahead();
  if (wanted == 0) return false;
  // A frame from another epoch behind the head: the head's epoch ends, nothing more will come.
  for (std::size_t i = 1; i < pending_.size(); ++i) {
    if (pending_[i].epoch != pending_[0].epoch) return false;
  }
  if (pending_.size() > wanted) return false;
  return !(ended() && in_flight_.load() <= pending_.size());  // end of stream: all are there
}

void RingStage::slot_found() {
  if (slot_wait_since_us_ != 0) {
    const std::int64_t waited = host_now_us() - slot_wait_since_us_;
    ++slot_waits_.count;
    slot_waits_.total_us += waited;
    slot_waits_.longest_us = std::max(slot_waits_.longest_us, waited);
  }
  slot_wait_since_us_ = 0;
}

std::uint32_t RingStage::next_free_slot() const {
  // A slot returned early does not jump ahead of the others. The round restarts after the last written slot.
  const auto count = static_cast<std::uint32_t>(free_.size());
  for (std::uint32_t k = 0; k < count; ++k) {
    const std::uint32_t slot = (next_slot_ + k) % count;
    if (free_[slot]) return slot;
  }
  return count;
}

void RingStage::emit(const ThreadReport& report) {
  while (!pending_.empty()) {
    if (pending_.front().epoch < epoch_ || failed_) {  // from before the Flush, or failed stage: dropped
      pending_.pop_front();
      front_outputs_ = 0;
      --in_flight_;
      init_.credit();
      continue;
    }
    const DecodedFrame& frame = pending_.front();
    if (front_outputs_ == 0 && waits_ahead()) return;  // waits for the following ones
    if (front_outputs_ == 0 && pending_.size() > 1 && pending_[1].epoch == frame.epoch &&
        passed(frame, pending_[1])) {
      gap_ = false;  // a real miss, like a Late output
      pending_.pop_front();
      --in_flight_;
      init_.credit();
      continue;
    }
    if (front_outputs_ == 0) {
      auto count = outputs(frame);
      if (count && *count > kMaxOutputs) {
        count = std::unexpected(
            Refusal{RefusalCode::FieldOutOfRange,
                    std::format("{} outputs for one frame, {} at most", *count, kMaxOutputs)});
      }
      if (!count) {
        fail(report, count.error());
        continue;
      }
      front_outputs_ = std::max(*count, 1U);
      front_done_ = 0;
    }
    while (front_done_ < front_outputs_) {
      const Fate verdict = fate(frame, front_done_);
      if (verdict == Fate::Same) {
        skip(frame, front_done_);
        ++front_done_;
        gap_ = true;
        continue;
      }
      if (verdict == Fate::Late) {
        if (auto ok = late(frame, front_done_); !ok) {
          fail(report, ok.error());
          break;
        }
        ++front_done_;
        // An output missed after the intended gap: the next written one comes after a real miss.
        gap_ = false;
        continue;
      }
      const auto count = static_cast<std::uint32_t>(free_.size());
      const std::uint32_t slot = next_free_slot();
      if (slot == count) {  // waits for a SlotFree
        if (slot_wait_since_us_ == 0) slot_wait_since_us_ = host_now_us();
        return;
      }
      slot_found();
      const std::uint64_t ready = released_[slot] + 1;
      const std::int64_t submitted = host_now_us();
      auto produced = produce(frame, front_done_, slot, released_[slot], ready);
      if (!produced) {
        fail(report, produced.error());
        break;
      }
      const RingFrame ring = ring_frame(*produced, frame, slot, ready, submitted);
      gap_ = false;
      free_[slot] = false;
      next_slot_ = (slot + 1) % count;
      released_[slot] = ready;  // the slot is written: its next wait starts from ready + 1
      ++front_done_;
      if (!init_.ring->try_push(ring)) {
        // Main's inbox full: against the contract (bound = slots). The slot would never come back; the stage
        // stops and says so rather than freezing after a few losses.
        fail(report, Refusal{RefusalCode::SequenceOrder, "main mailbox full: RingFrame lost"});
        break;
      }
    }
    if (failed_) continue;
    pending_.pop_front();
    front_outputs_ = 0;
    --in_flight_;
    init_.credit();
  }
  slot_wait_since_us_ = 0;  // nothing waits for a slot anymore
}

}  // namespace kirari::app::play
