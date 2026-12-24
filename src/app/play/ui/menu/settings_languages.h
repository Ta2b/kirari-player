// The Languages tab and the assistant's language choice: the simple choice (one's language, the original or
// dubbed version) and, in Advanced, the track preferences one by one.
#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "app/play/session/subtitle_sync.h"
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

// "Align to audio" (Languages > Subtitles): the alignment in progress or its result. Closing the menu stops
// it (SettingsPanel::close): a delay does not change out of sight of whoever requested it.
struct SubtitleSyncNote {
  SubtitleSyncJob job;
  std::filesystem::path file;  // the subtitles aligned or being aligned; others chosen: the note fades out
  std::string text;            // the result stated under the button; empty: nothing to say
};

// The end of the alignment: it puts the delay found into the draft, like the slider, so that the footer's
// "Undo" takes it back. SettingsPanel::draw takes it whatever the page shown. subtitles: those now chosen;
// others than the ones being aligned stop it.
void take_sync(PlaySettings& d, const std::filesystem::path& subtitles, SubtitleSyncNote& sync);

// Languages: the simple choice, the size, the delay and the alignment of subtitles, then Advanced. video: the
// file being played; subtitles: the chosen external subtitles (empty: none, or a container track). True as
// long as the delay slider is held: the delay applies on release.
bool languages_page(PlaySettings& d, const std::filesystem::path& video,
                    const std::filesystem::path& subtitles, SubtitleSyncNote& sync);

}  // namespace kirari::app::play
