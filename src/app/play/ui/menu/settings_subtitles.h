// The Subtitles page: where and when the lines show (size, position, delay, alignment on the audio), then
// their style (subs/subtitle_style.h). Everything applies live. The preferred languages stay in Languages.
#pragma once

#include <filesystem>
#include <string>

#include "app/play/session/subtitle_sync.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/font_field.h"

namespace kirari::app::play {

// "Sync to the audio" (Subtitles): the alignment in progress or its result. Closing the menu stops it
// (SettingsPanel::close): a delay does not change out of sight of whoever requested it.
struct SubtitleSyncNote {
  SubtitleSyncJob job;
  std::filesystem::path file;  // the subtitles aligned or being aligned; others chosen: the note fades out
  std::string text;            // the result stated under the button; empty: nothing to say
};

// The end of the alignment: it puts the delay found into the draft, like the slider, so that the footer's
// "Undo" takes it back. SettingsPanel::draw takes it whatever the page shown. subtitles: those now chosen;
// others than the ones being aligned stop it.
void take_sync(PlaySettings& d, const std::filesystem::path& subtitles, SubtitleSyncNote& sync);

// What the page knows of the playback.
struct SubtitlesPlaying {
  const std::filesystem::path& video;      // the file being played
  const std::filesystem::path& subtitles;  // the chosen external subtitles; empty: none, or a container track
  bool styled = false;                     // the chosen subtitles carry their own look (ASS)
};

// True as long as the delay slider is held: the delay applies on release.
bool subtitles_page(PlaySettings& d, const SubtitlesPlaying& playing, SubtitleSyncNote& sync,
                    FontPicker& fonts);

}  // namespace kirari::app::play
