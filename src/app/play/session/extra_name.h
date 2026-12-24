// The names that are not an episode of their series: textless theme (NCOP, NCED), trailer, commercial, menu.
// Read by the order of a folder (episodes.h) and by the title of a dated name (episode_name.h).
#pragma once

#include <string_view>

namespace kirari::app::play {

// An extra and not an episode. NCOP, NCED and CREDITLESS say so everywhere. The other words are also title
// words ("Soma - 05 - The Menu", "S01E04 - Extra 1"): they only count if no episode number precedes them.
bool extra(std::string_view stem);

// The same for what follows the year of a series, "[NCOP]" in "Show (2019) [NCOP]", where a bracket can also
// name an episode apart from the series: "[OVA]", "[SP2]".
bool extra_after_year(std::string_view rest);

}  // namespace kirari::app::play
