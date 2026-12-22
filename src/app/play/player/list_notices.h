// What the list tracking has to say (list_news.h), on the video.
#pragma once

#include <cstdint>
#include <span>

#include "app/play/session/list_news.h"

namespace kirari::app::play {

class Controls;

// The news of one round. A trouble waits its turn in the notices; the lists that moved make a single short
// message, since a second one would replace the first.
void tell_lists(Controls& controls, std::span<const ListSent> news, std::int64_t now_us);

}  // namespace kirari::app::play
