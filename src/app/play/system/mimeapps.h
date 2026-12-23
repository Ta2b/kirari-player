// The text of mimeapps.list, where a Linux desktop keeps the application the user chose for each file type
// (https://specifications.freedesktop.org/mime-apps-spec/latest/): who opens a type, the player's entry put
// first or taken out. Text in, text out: the file itself is read and written by default_player.cpp.
#pragma once

#include <span>
#include <string>
#include <string_view>

namespace kirari::app::play {

// The application mimeapps.list makes the default (the first of [Default Applications]) for the first of
// these types it names; empty when it names none of them.
std::string default_application(std::string_view mimeapps, std::span<const std::string_view> types);
// The text of mimeapps.list with the entry id as the default of each type, the applications already there
// after it.
std::string with_default_id(std::string_view mimeapps, std::string_view id,
                            std::span<const std::string_view> types);
// The text of mimeapps.list without the entry id in the type lists; an emptied list removes its line, the
// rest is returned as it is.
std::string without_desktop_id(std::string_view mimeapps, std::string_view id);

}  // namespace kirari::app::play
