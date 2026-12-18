// Undo / redo of the settings panel. The history only keeps what the user changes in the panel: the volume,
// the audio delay (- and = keys), the subtitle delay (z and x) and the statistics (Tab) also change outside
// it, and a change of this kind neither creates an entry nor goes back with "Undo".
#pragma once

#include <string>
#include <vector>

#include "app/play/settings/settings.h"

namespace kirari::app::play {

// What the player changed on its own between two rounds of the panel.
struct ExternalChange {
  bool volume = false;
  bool audio_delay = false;
  bool subtitle_delay = false;
  bool stats = false;
  bool any() const { return volume || audio_delay || subtitle_delay || stats; }
};

// running has changed since seen (the previous round): a setting "came from elsewhere" when running is not
// the value the draft already shows (a change from the panel also arrives in running, through the direct
// part, and that one stays undoable).
ExternalChange external_changes(const PlaySettings& seen, const PlaySettings& running,
                                const PlaySettings& draft);

class SettingsHistory {
 public:
  // The panel's opening: the settled state, without an entry.
  void reset(const PlaySettings& settled);
  bool can_undo() const { return !undo_.empty(); }
  bool can_redo() const { return !redo_.empty(); }
  // No slider is held: draft becomes the settled state, and the state from before an undo entry if it differs
  // (a drag only counts as one change). label: the changed setting, empty if it is not known; "Undo" and
  // "Redo" state it.
  void settle(const PlaySettings& draft, std::string label = {});
  // The setting "Undo" or "Redo" would take back; empty without an entry or without a label.
  const std::string& undo_label() const;
  const std::string& redo_label() const;
  // Undo: the state to take back; draft goes into "redo". Without an entry, draft returned as it is.
  PlaySettings undo(const PlaySettings& draft);
  PlaySettings redo(const PlaySettings& draft);
  // Settings changed outside the panel: their running value replaces that of all the kept states, so that
  // none replays them or counts them as a change.
  void adopt(const ExternalChange& changed, const PlaySettings& running);

 private:
  struct Step {
    PlaySettings state;
    std::string label;  // the setting this step changes
  };
  PlaySettings stable_;
  std::vector<Step> undo_;
  std::vector<Step> redo_;
};

}  // namespace kirari::app::play
