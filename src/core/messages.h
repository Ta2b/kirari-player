// Messages exchanged between threads through their Inbox. Part of core_types.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <variant>

namespace kirari {

// The consumer gives a slot back: the producer can retry try_push.
struct Credit {
  std::uint32_t count = 1;
};

// A ring slot returns to the gpu thread after the render that read it (protocol: core/ring.h).
struct SlotFree {
  std::uint32_t slot = 0;
  std::uint64_t semaphore_value = 0;  // value of the slot's semaphore to wait for on the GPU
  std::uint32_t generation = 0;       // ring generation; that of a replaced ring is ignored
};

// Empties the queues on a seek or a Plan change; frames of epoch < epoch are dropped.
struct Flush {
  std::uint32_t epoch = 0;
};

// The source delivered the last frame of the epoch: a stage waiting for the next one (DistilDRBA) then
// produces the last one without it.
struct StreamEnd {
  std::uint32_t epoch = 0;
};

// Opaque base of a Program (engines of a Plan), built by prepare, run by gpu.
class ProgramBase {
 public:
  virtual ~ProgramBase() = default;
  virtual std::uint64_t plan_hash() const = 0;
};

struct Install {
  std::shared_ptr<const ProgramBase> program;
};

// User commands, routed by app to the threads concerned.
namespace cmd {
struct Play {};
struct Pause {};
struct TogglePause {};
struct Seek {
  std::int64_t target_us = 0;
  bool exact = true;  // false: nearest keyframe
};
struct SeekRelative {
  std::int64_t delta_us = 0;
  bool exact = true;
};
struct StepFrame {
  int direction = 1;  // +1 forward, -1 backward
};
struct ProcessingOff {};
struct ToggleGrade {};
struct ToggleInterpolation {};
struct ToggleOsd {};
// The previous (−1) or next (+1) line of the displayed subtitle, like mpv's sub-seek.
struct SubtitleSeek {
  int direction = 1;
};
struct SetAudioDelay {
  std::int64_t delay_us = 0;
};
struct SetVolume {
  float gain = 1.0F;  // 0 to 2
};
struct Quit {};
}  // namespace cmd

using Command =
    std::variant<cmd::Play, cmd::Pause, cmd::TogglePause, cmd::Seek, cmd::SeekRelative, cmd::StepFrame,
                 cmd::ProcessingOff, cmd::ToggleGrade, cmd::ToggleInterpolation, cmd::ToggleOsd,
                 cmd::SubtitleSeek, cmd::SetAudioDelay, cmd::SetVolume, cmd::Quit>;

}  // namespace kirari
