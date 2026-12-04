// La carte « Épisode suivant » de la fin d'un épisode, comme Netflix (lot 2) : en bas à droite, à la place
// du bouton « Skip », l'image du prochain épisode (next_preview.h), son titre, le temps avant l'enchaînement
// quand la lecture enchaînée est active, et deux boutons : « Play now » (comme N) et « Watch credits », qui
// la ferme pour cet épisode. Elle paraît dans l'ending, ou dans les kNextEpisodeLeadUs dernières secondes.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/session/input.h"
#include "app/play/ui/controls_draw.h"

namespace kirari::app::play {

inline constexpr std::int64_t kNextEpisodeLeadUs = 20'000'000;

// La carte est-elle due à cette position (épisode suivant connu, pas fermée) ?
bool next_card_due(const ControlsView& view, const std::string& next_episode);

struct NextCardView {
  std::string title;                         // l'épisode suivant
  std::optional<PreviewTile> image;          // rien : pas encore prête, ou vidéo sans aperçu
  std::optional<std::int64_t> starts_in_us;  // le temps avant l'enchaînement ; rien sans lecture enchaînée
};

struct NextCardResult {
  bool hovered = false;
  bool dismissed = false;  // « Watch credits »
};

// Où et comment la poser : right et bottom, ses bords en pixels ; alpha pendant son apparition ; inputs
// faux pendant qu'elle disparaît (ses boutons ne répondent plus).
struct NextCardPlace {
  float right = 0.0F;
  float bottom = 0.0F;
  float scale = 1.0F;
  float alpha = 1.0F;
  bool inputs = true;
};
NextCardResult draw_next_card(const NextCardView& card, const NextCardPlace& place,
                              std::vector<Input>& actions);

}  // namespace kirari::app::play
