// Le décalage qui cale des sous-titres sur la parole d'un audio (la méthode de ffsubsync, MIT : chaque
// décalage est noté par la parole qui tombe pendant les répliques ; le meilleur l'emporte), à 10 ms près sur
// toute la plage ; la note de voix lissée sur 400 ms (speech.h) le rend sûr à quelques centièmes. Un décalage
// seul : une dérive (sous-titres faits pour une autre cadence) n'est pas corrigée.
//
// La netteté se juge contre le hasard : les mêmes répliques semées au hasard dans le fichier, cherchées de
// la même façon, ne doivent pas approcher la note trouvée. Le rapport des deux pics (meilleur décalage contre
// le meilleur de tout autre endroit) ne suffisait pas : mesuré sur Sintel, des répliques semées au hasard
// l'atteignaient plus souvent que les vraies.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

namespace kirari::audio {

struct CueSpan {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
};

struct OffsetFound {
  std::int64_t offset_us = 0;  // à ajouter aux sous-titres : positif, ils viennent plus tard
  double strength = 0.0;       // la note trouvée sur la meilleure des répliques semées au hasard
};

// Un calage moins net que cela est refusé : le hasard s'en approche, rien n'est sûr.
inline constexpr double kOffsetMinStrength = 1.3;

// voice : une note par trame de kSpeechFrameUs (speech.h). Rien si aucune réplique ne recoupe l'audio, si
// le calage n'est pas net (kOffsetMinStrength) ou si stop est demandé (vu à chaque décalage essayé : fermer
// le menu n'attend pas la fin du calcul).
std::optional<OffsetFound> best_offset(std::span<const float> voice, std::span<const CueSpan> cues,
                                       std::int64_t max_shift_us, const std::stop_token& stop = {});

}  // namespace kirari::audio
