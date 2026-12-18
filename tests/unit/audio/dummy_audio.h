// SDL3's "dummy" audio driver: it consumes the queue in real time, without hardware. Chosen by a hint set in
// the test, never by the environment.
#pragma once

#include <SDL3/SDL_hints.h>

namespace kirari::audio::test {

inline void use_dummy_audio() {
  // OVERRIDE: an exported SDL_AUDIODRIVER would otherwise take precedence over the hint (SDL_SetHint yields
  // to the environment).
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "dummy", SDL_HINT_OVERRIDE);
}

}  // namespace kirari::audio::test
