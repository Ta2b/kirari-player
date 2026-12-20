// Shot-by-shot Auto (--shot-plan, docs/interpolation.md): the rhythm of each shot, read ahead by the
// pre-analysis (media/shot_rhythm.h), chooses its interpolation engine and its temporal stabilization,
// instead of a single choice for the whole video. DistilDRBA on limited animation (drawings held on twos, on
// threes, dialogue shots), RIFE on sakuga and animation on ones; TemporalFix only on shots with grain visible
// over large still areas, where SPAN flickers.
//
// Never a switch in the middle of a shot: the choice changes at a real cut (a shot that starts without a
// known cut, at the resume point of an analysis, keeps the previous one), and a shot too short to be judged
// also keeps the previous choice. The gpu stage (upscale_shot.cpp) reads the choice of the incoming frame.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"
#include "media/shot_cutter.h"

namespace kirari::app::play {

// Thresholds of the choice. Not measured: to be set with those of media/shot_rhythm.h, on the same clips, by
// counting the shots whose choice (engine, TemporalFix) changes against a choice made by eye, on both
// decoding paths.
namespace shot_plan {
inline constexpr std::uint32_t kMinPairs = 6;  // below, the shot keeps the previous choice
// Frames per drawing from which a shot counts as limited animation (on twos: 2).
inline constexpr float kLimitedCadence = 1.6F;
inline constexpr float kSakugaShare = 0.15F;  // share of strong pairs in a sakuga shot
inline constexpr float kFlickerStill = 0.3F;  // average share of still blocks in a flickering shot
inline constexpr float kFlickerGrain = 1.0F;  // and average grain of these blocks, 8-bit codes
}  // namespace shot_plan

enum class ShotMotion : std::uint8_t { Rife, Drba };

struct ShotChoice {
  ShotMotion motion = ShotMotion::Rife;
  bool temporal = true;  // TemporalFix on this shot (if it is loaded)
  bool judged = true;    // false: inherited from the previous shot (too short, or without a cut before it)
  friend bool operator==(const ShotChoice&, const ShotChoice&) = default;
};

// The choice of a shot judged on its rhythm.
ShotChoice judge_shot(const media::ShotRhythm& rhythm);
// The choices of consecutive shots, in order. The first shot, too short or without a cut, takes first.
std::vector<ShotChoice> plan_shots(std::span<const media::Shot> shots, ShotChoice first = {});
// "on twos (2.1 frames per drawing), 4 % strong pairs, grain 0.8 over 62 % still" for the log.
std::string rhythm_text(const media::ShotRhythm& rhythm);

// What the gpu stage plays (upscale_shot.cpp): the current engine and the counts for the final log.
struct ShotPlay {
  bool drba = false;          // DistilDRBA on the current shot, otherwise RIFE
  std::uint64_t to_drba = 0;  // switches, at cuts
  std::uint64_t to_rife = 0;
  std::uint64_t held_back = 0;  // another engine wanted without a known cut before it: kept
  std::uint64_t drba_frames = 0;
  std::uint64_t rife_frames = 0;
  std::uint64_t unknown_frames = 0;   // frames of a shot not analyzed yet
  std::uint64_t temporal_frames = 0;  // frames passed through TemporalFix, and skipped by the plan
  std::uint64_t temporal_skipped = 0;
};

// The gpu stage under shot-by-shot Auto (upscale_shot.cpp, upscale_stage.h): its interpolation engines
// counted (DistilDRBA and RIFE for one), and the refusal of a chain shape that the switch does not follow.
struct UpscaleSetup;
int estimators_of(const UpscaleSetup& setup);
std::expected<void, Refusal> check_by_shot(const UpscaleSetup& setup);

// The shots and their choices, shared between main (which sets them when the timeline changes) and the GPU
// thread (which reads the choice of each frame). Empty: no choice, the stage keeps its engine.
class ShotPlanBook {
 public:
  void set_shots(std::shared_ptr<const std::vector<media::Shot>> shots);
  // The choice of the shot that contains pts_us, if it is analyzed.
  std::optional<ShotChoice> at(std::int64_t pts_us) const;
  // Do the shots say there is a cut between a and b (cut_book.h, known_cut)? Nothing if they do not know.
  std::optional<bool> cut_between(std::int64_t a_us, std::int64_t b_us) const;
  bool active() const;
  // The rhythm of the shot that contains pts_us (rhythm_text), for the log; empty if it is not analyzed.
  std::string describe(std::int64_t pts_us) const;

 private:
  mutable std::mutex mutex_;
  std::shared_ptr<const std::vector<media::Shot>> shots_;
  std::vector<ShotChoice> choices_;
};

}  // namespace kirari::app::play
