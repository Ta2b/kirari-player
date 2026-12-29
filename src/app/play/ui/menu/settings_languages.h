// The Languages tab and the assistant's language choice: the simple choice (one's language, the original or
// dubbed version) and, in Advanced, the track preferences one by one.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "app/play/settings/settings.h"

namespace kirari::app::play {

// One's language and the wanted version; remakes the preferences (language_presets_for) when one of them
// changes. In Custom, choosing a version goes back to that version's preferences.
void simple_languages(std::string& own, LanguageVersion& version,
                      std::vector<media::LanguagePreset>& presets);
// The preferences one by one, from the first choice to the last: changing one moves the version to Custom.
void track_choices(std::vector<media::LanguagePreset>& presets, LanguageVersion& version);
// The choices shown, without the empty ones added at the end to fill the five boxes: saved, an empty choice
// matches any file and cuts the fallback to its default or forced subtitles. One moved up stays.
std::vector<media::LanguagePreset> without_padding(std::vector<media::LanguagePreset> presets);
// The arrows of a track choice (step −1: up, 1: down) among filled kept choices: they only reorder those. A
// blank box shown after them, moved up, became a choice that matches any file and cut the fallback to the
// choices it passed.
bool can_move_choice(std::size_t rank, int step, std::size_t filled);

// Languages: the simple choice, then the track choices in Advanced.
void languages_page(PlaySettings& d);

}  // namespace kirari::app::play
