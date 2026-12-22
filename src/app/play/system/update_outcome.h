// What an installation or a rollback came to: the sentence update.toml keeps (UpdateState::notice and
// last_error) until a video or the settings page shows it. Kept in English, translated when it is shown: the
// launch that shows it may have another language than the one that wrote it. An older version, back after a
// rollback, shows the English sentence as it is.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace kirari::app::play {

enum class UpdateOutcome : std::uint8_t {
  Installed,
  NotInstalled,
  DoesNotStart,
  StoppedEarly,   // times launches ended before a video
  PlayedNothing,  // times launches without a video
  Interrupted,    // the installation was cut in the middle
};

std::string kept_outcome(UpdateOutcome outcome, std::string_view version, int times = 0);

// The kept text in the interface's language, a cause added in parentheses left as it is. Another text (a
// download error, a sentence an older version wrote already translated) comes out unchanged.
std::string shown_outcome(std::string_view kept);

}  // namespace kirari::app::play
