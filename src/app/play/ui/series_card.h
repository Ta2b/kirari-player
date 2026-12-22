// The card at the top left that confirms a folder's series before updating the anime lists (list_tracker.h):
// "Sousou no Frieren (2023, 28 ep.)?" with Yes, Other season (AniList's other candidates, to choose in the
// card) and Not this folder. It appears at the start of an episode of a folder never confirmed, leaves on its
// own after kSeriesCardUs without an answer (time stops while the mouse is over it) and comes back at the
// next episode. The menu (settings_online.h) keeps a way to change it afterwards.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include "app/play/session/list_tracker.h"
#include "app/play/ui/motion.h"

namespace kirari::app::play {

inline constexpr std::int64_t kSeriesCardUs = 20'000'000;
inline constexpr std::int64_t kSeriesCardStepUs = 250'000;  // the most one round adds to the time on screen

struct SeriesAnswer {
  std::filesystem::path folder;
  std::optional<AniListSeries> chosen;  // nothing: "not this folder"
};

class SeriesCard {
 public:
  // A new episode: a card without an answer slides in again, for its whole time on screen.
  void new_file() {
    gone_ = false;
    seen_us_ = 0;
    motion_ = Appear{};
  }
  // The round: the tracking question (nothing: no card); masked, the menu open on top of it. True as long as
  // the card is on screen or moving: the interface is recomposed.
  bool follow(std::int64_t now_us, const std::optional<SeriesQuestion>& question, bool masked);
  // Sliding in or out, or not yet composed where it arrived: the only times the card itself needs new frames.
  bool due(std::int64_t now_us) const { return motion_.due(now_us); }
  // The interface has just been recomposed with the card as it is at this instant.
  void composed(std::int64_t now_us) { motion_.composed(now_us); }
  // Draws it at this corner; the answer given at this round. hovered: the mouse is over it.
  std::optional<SeriesAnswer> draw(std::int64_t now_us, float left, float top, float scale, bool& hovered);

 private:
  std::optional<SeriesQuestion> question_;
  std::size_t picked_ = 0;    // the offered candidate
  bool choosing_ = false;     // "Other season": the candidate list open
  bool gone_ = false;         // left without an answer for this episode
  std::int64_t seen_us_ = 0;  // time spent on screen without the mouse over it
  std::int64_t last_us_ = 0;
  bool hovered_ = false;
  Appear motion_;
};

}  // namespace kirari::app::play
