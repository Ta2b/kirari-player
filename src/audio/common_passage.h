// Le plus long passage commun à deux empreintes audio (fingerprint.h) : l'opening ou l'ending de deux
// épisodes d'une même saison, à des instants différents dans chacun. Toutes les translations de l'une contre
// l'autre sont essayées ; à chacune, l'écart moyen sur une seconde glissante dit si le son est le même
// (quelques bits sur 32) ou non (16 en moyenne pour deux sons sans rapport).
#pragma once

#include <optional>
#include <stop_token>

#include "audio/fingerprint.h"

namespace kirari::audio {

struct PassageSpec {
  double min_s = 20.0;   // plus court : une réplique ou un bruitage communs, pas un générique
  double max_s = 150.0;  // plus long : autre chose qu'un générique (un récapitulatif rejoué)
  // Écart moyen permis sur une seconde, en bits sur 32 : deux sons sans rapport en sont à 16 ± 0,5, un même
  // générique sous un bruitage ou un autre mixage à 5 ou 6, avec des pointes à 9.
  double max_bits = 12.0;
};

// Un passage, en secondes depuis le début de chaque empreinte.
struct Passage {
  double a_start = 0.0;
  double a_end = 0.0;
  double b_start = 0.0;
  double b_end = 0.0;
};

// Le plus long passage commun, ses bords calés sur le silence le plus proche (à 1 s près) quand il y en a
// un ; rien s'il n'en existe pas d'aussi long que spec.min_s, s'il dépasse spec.max_s, ou si stop est
// demandé. Une trame silencieuse ne ressemble à aucune autre : deux silences ne font pas un passage commun.
std::optional<Passage> longest_common_passage(const Fingerprint& a, const Fingerprint& b,
                                              const PassageSpec& spec = {}, const std::stop_token& stop = {});

}  // namespace kirari::audio
