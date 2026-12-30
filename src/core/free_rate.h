// "Fast" mode (free Auto): the measured service time per frame, back-pressure and fallback. Pure: the player
// passes instants (µs, host clock) and measurements, never a clock to read here.
//
// No steps, no multiplier, no target rate: the producer outputs a frame as soon as the GPU can deliver it at
// the instant it will be seen (core/free_grid.h). This class only sets the minimum spacing between two
// consecutive frames of a pair, `step_us`: the measured service time of a frame × 1.10, widened by
// back-pressure when frames are lost on screen.
//
// - Service time: the GPU time of one created frame (never the wait for a ring slot), an average that rises
//   quickly (a heavy scene: at most ×2 per measurement, kRiseCap) and falls slowly (it does not run away on a
//   lucky pass). A pair reduced to one interpolated frame is measured too; a pair that the spacing reduced to
//   its source alone measures nothing and lowers the estimate (`starved`), otherwise a GPU hitch would freeze
//   it above the source spacing and no pair would correct it any more.
// - Back-pressure: a frame skipped or missed on screen widens the spacing at once (× 1.12 per lost frame, at
//   most × 2); it only relaxes after 1 s without loss, then slowly (3 s).
// - No fallback: a pair that the spacing reduces to its source leaves the original frame on screen, and the
//   interpolated frame comes back as soon as the GPU keeps up. Cutting RIFE when it no longer keeps up at all
//   is the player's job (app/play/live/motion_cut.h).
// - Strong motion anticipated: a pair in strong motion costs much more per frame (RIFE at every instant
//   instead of the middle and the poses). Its service time is measured apart, and the player, which knows one
//   pair ahead that it will be heavy, plans its spacing on that time, before the chain falls behind. Without
//   a heavy measurement yet, the spacing is that of a calm pair × kHeavyGuess.
// - A step of the pair's own (GMFSS: its motion, before its first image) is measured apart from an image, and
//   the spacing comes from both and from the gap between sources. Shared out over the images, it held the
//   plan down: a pair of one image is worth the whole step, so the next pairs get one image too. On an R9700
//   at 165 Hz, 17.2 ms per pair and 9.2 per image: 1.27 images per pair and 34 fps, the card at half load.
#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>

namespace kirari::core {

struct FreeInfo {
  double fps = 0.0;             // frames planned per second (2 s window)
  int load_pct = -1;            // service time × rate as a % of one second of GPU; -1: unknown
  std::int64_t step_us = 0;     // the planned service spacing; 0: unknown
  std::int64_t service_us = 0;  // the measured service time of a frame; 0: unknown
  double pressure = 1.0;        // back-pressure (1: none)
  std::uint32_t lost = 0;       // frames lost since the start
};

class FreeRate {
 public:
  // LAB
  static inline const double kMargin =
      std::getenv("KIRARI_AB_MARGIN") != nullptr ? std::atof(std::getenv("KIRARI_AB_MARGIN")) : 1.10;
  static constexpr double kPressureStep = 1.12;
  static constexpr double kPressureMax = 2.0;
  static constexpr std::int64_t kCalmUs = 1'000'000;     // without loss before the pressure relaxes
  static constexpr std::int64_t kReleaseUs = 3'000'000;  // time constant of the relaxation
  // The displayed rate (FreeInfo::fps): the frames of the last 2 seconds, short enough to follow a plan
  // change, long enough not to jitter.
  static constexpr std::int64_t kInfoWindowUs = 2'000'000;
  static constexpr std::int64_t kSettleUs = 1'200'000;  // after a seek or resume: measurements ignored
  // Startup, after the mode is enabled (engines warming up): losses and starved pairs are ignored; the
  // service time follows each measurement halfway in both directions (kStartFollow), a measurement bounded to
  // kStartCapUs per frame. Ignored as after a seek, the measurements would leave 5 s at two frames per pair:
  // 48 fps at the VRR floor instead of 165, about ten frames per second fewer over a minute.
  static constexpr std::int64_t kStartUs = 5'000'000;
  static constexpr double kStartFollow = 0.5;
  // The average service time: quickly when a measurement rises (a heavy scene), slowly when it falls.
  static constexpr double kRise = 0.6;
  static constexpr double kFall = 0.12;
  // A measurement only counts at most kRiseCap times the estimate (outside startup). Log of a real playback
  // (RTX 4070 Ti, CUDA, TFix + SPAN + RIFE 4.25, 165 Hz): after an almost still shot (SPAN reused, median 0.4
  // ms, GPU load 0 to 5 %), passes of 23 to 66 ms; the planned spacing went from 6.1 to 24-50 ms and stayed
  // there 15 to 20 s, for lack of a measured pair during held drawings: 5 to 33 fps planned instead of 165.
  // That these passes come from the GPU leaving its idle clocks is deduced, not measured.
  static constexpr double kRiseCap = 2.0;
  // A pair measured after kColdUs without any pair (still shot, held drawings) does not raise the estimate:
  // the GPU is leaving its idle clocks. The same log with kRiseCap alone: these passes (24 to 44 ms) came
  // back one by one between still shots and doubled the spacing every time, 18 to 35 ms for 45 s, 112 fps in
  // motion instead of 150. A heavy scene chains its pairs: the second one measures it. The frames this pair
  // makes lose do not push back-pressure either during kColdLossUs (losses are read every 500 ms): in a later
  // log, pressure ×1.76 to ×2 at each exit from a still shot, on a passage watched several times.
  static constexpr std::int64_t kColdUs = 200'000;
  static constexpr std::int64_t kColdLossUs = 1'000'000;
  static constexpr std::int64_t kStartCapUs = 20'000;  // the spacing of half a pair at 24 fps, as without a
                                                       // measurement
  static constexpr std::int64_t kMaxSampleUs = 300'000;
  static constexpr std::int64_t kBucketUs = 250'000;
  static constexpr double kHeavyGuess = 2.0;  // heavy pair never measured: cost of a calm one × 2
  static constexpr double kScatter = 1.15;    // pair_cost: a measurement that far above says a heavier load
  // Share of interpolated images: slow, the grid alternates pairs of n and n + 1 of them.
  static constexpr double kShareFollow = 0.05;

  // The minimum spacing between two frames (period of the display or of the cap), in µs of real time.
  void set_min_gap(std::int64_t us) { min_gap_us_ = us; }
  std::int64_t min_gap_us() const { return min_gap_us_; }

  // The share of the estimate lost per starved pair: the slope of a lighter scene, toward zero.
  static constexpr double kStarvedDecay = 0.12;

  // A pair of `images` computed frames kept the GPU busy for `busy_us`. A single frame only counts if it is
  // interpolated: a lone source (cut, held drawing) says nothing about the cost of an interpolated frame, and
  // the caller must not pass it. `heavy`: a pair in strong motion, measured apart.
  void cost(int images, std::int64_t busy_us, std::int64_t now_us, bool heavy = false);
  // The same for a pair with a step of its own: `created` of its `images` are interpolated and kept the GPU
  // busy for `busy_us`, of which `first_us` until the end of the first one, that step included.
  void pair_cost(int images, int created, std::int64_t busy_us, std::int64_t first_us, std::int64_t now_us);
  // How many interpolated images the card makes per pair on average, margin and pressure included; 0: the
  // pair has no step of its own, or never measured.
  double created_per_pair(std::int64_t now_us) const;
  // The gap between the sources of the pair being planned, in µs of real time; 0: unknown.
  void set_source_gap(std::int64_t us) { source_gap_us_ = us; }
  // An interpolated pair where the spacing only left the source: nothing is measured, so nothing confirms the
  // estimate. It goes down by kStarvedDecay, until a pair carries an interpolated frame again and measures
  // it. `heavy`: the pair was planned on the strong-motion time.
  void starved(std::int64_t now_us, bool heavy = false);
  // `images` frames planned by the pair just prepared.
  void produced(int images, std::int64_t now_us);
  // `lost` frames skipped or missed on screen since the last call; those that closely follow a pair after the
  // GPU was idle (kColdLossUs) are counted without pushing back-pressure.
  void missed(std::int64_t now_us, std::int64_t lost);
  // Seek, resume, (re)load: cost measurements stop for kSettleUs.
  void settle(std::int64_t now_us);
  // Starts from zero (the mode was just enabled).
  void reset(std::int64_t now_us);

  // The service time of a frame, with margin and pressure, in µs of real time; at least the minimum spacing.
  // 0 while no measurement exists. `heavy`: for a pair announced in strong motion.
  std::int64_t step_us(std::int64_t now_us, bool heavy = false) const;
  // The same before the minimum spacing bounds it: what a frame takes the card.
  std::int64_t need_us(std::int64_t now_us, bool heavy = false) const;
  double pressure(std::int64_t now_us) const;
  FreeInfo info(std::int64_t now_us) const;

 private:
  struct Bucket {
    std::int64_t index = -1;  // now_us / kBucketUs; -1: empty
    int produced = 0;
  };
  Bucket& bucket(std::int64_t now_us);
  // Notes a measured pair: false if its measurement does not count. rise: at most how many times the estimate
  // the measurement is worth.
  bool measures(std::int64_t busy_us, std::int64_t now_us, double& rise);
  // The spacing at which a pair with a step of its own fits between two sources, margin and pressure
  // included.
  double paired_need(double margin) const;
  int produced_in(std::int64_t now_us, std::int64_t span_us) const;  // the frames of the slices of the
                                                                     // duration

  std::int64_t min_gap_us_ = 0;
  double service_us_ = 0.0;
  double pair_us_ = 0.0;  // the pair's own step; 0: none, or never measured
  // Share of the images of a measured pair that are interpolated: a source shown as is costs nothing, and
  // leaves its time to the others.
  double created_share_ = 1.0;
  bool pair_measured_ = false;  // since the last starved pair
  std::int64_t source_gap_us_ = 0;
  double heavy_us_ = 0.0;  // service time of a frame in strong motion; 0: never measured
  double pressure_ = 1.0;
  std::int64_t last_loss_us_ = 0;
  std::int64_t last_pair_us_ = 0;   // the last measured or starved pair
  std::int64_t cold_pair_us_ = -1;  // the last pair after the GPU was idle; -1: none
  std::int64_t settled_until_us_ = 0;
  std::int64_t started_until_us_ = 0;  // end of startup (kStartUs after reset)
  std::uint32_t lost_total_ = 0;
  std::array<Bucket, 24> buckets_{};
};

}  // namespace kirari::core
