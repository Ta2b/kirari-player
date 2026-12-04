// La carte « Épisode suivant » : dans l'ending ou les 20 dernières secondes, jamais sans épisode suivant.
#include "app/play/ui/next_card.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

const std::vector<ChapterMark> kChapters{{0, ""}, {1'300'000'000, "Ending"}, {1'390'000'000, "Preview"}};

ControlsView at(std::int64_t position_us, std::span<const ChapterMark> chapters = {}) {
  ControlsView view;
  view.duration_us = 1'420'000'000;
  view.position_us = position_us;
  view.chapters = chapters;
  return view;
}

TEST_CASE("Carte suivante : l'ending, puis les dernières secondes", "[app][next_card]") {
  CHECK_FALSE(next_card_due(at(1'000'000'000, kChapters), "Show - 03"));
  CHECK(next_card_due(at(1'310'000'000, kChapters), "Show - 03"));
  // L'aperçu après l'ending n'est pas un générique : la carte attend les 20 dernières secondes.
  CHECK_FALSE(next_card_due(at(1'395'000'000, kChapters), "Show - 03"));
  CHECK(next_card_due(at(1'405'000'000, kChapters), "Show - 03"));
  CHECK(next_card_due(at(1'405'000'000), "Show - 03"));
  CHECK_FALSE(next_card_due(at(1'405'000'000), ""));
}

}  // namespace
}  // namespace kirari::app::play
