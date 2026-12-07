// Pilote audio « dummy » de SDL3 : il consomme la file en temps réel, sans
// matériel. Choisi par un indice posé dans le test, jamais par l'environnement.
#pragma once

#include <SDL3/SDL_hints.h>

namespace kirari::audio::test {

inline void use_dummy_audio() {
  // OVERRIDE : un SDL_AUDIODRIVER exporté passerait sinon devant l'indice (SDL_SetHint cède à
  // l'environnement).
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "dummy", SDL_HINT_OVERRIDE);
}

}  // namespace kirari::audio::test
