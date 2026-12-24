// The text of mimeapps.list, where a Linux desktop keeps the application the user chose for each file type
// (https://specifications.freedesktop.org/mime-apps-spec/latest/): who opens a type, the player's entry put
// first or taken out. Text in, text out: the file itself is read and written by default_player.cpp.
#pragma once

#include <span>
#include <string>
#include <string_view>

#include "app/play/system/mime_names.h"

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
// KDE gives a line under another name of a type (video/x-m4v) the same rank as the type's own line
// (video/mp4), where it records the user's choice: an application left on the first hides the one chosen on
// the second.
// The text of mimeapps.list with the entry id under the canonical names only: its line under another name
// takes the canonical one when no line has it, and loses id otherwise.
std::string under_canonical_names(std::string_view mimeapps, std::string_view id, const MimeNames& names);
// The text of mimeapps.list without the default applications written under another name of these types.
std::string without_other_names(std::string_view mimeapps, std::span<const std::string_view> types,
                                const MimeNames& names);

}  // namespace kirari::app::play
