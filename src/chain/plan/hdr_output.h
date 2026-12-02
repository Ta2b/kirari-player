// La sortie HDR et la crête du grade, décidées à partir de la crête que l'écran annonce (screen/host_facts.h
// la relève). Des règles pures : le relevé reste du côté de l'écran, la décision ici (ADR 0017, décider
// séparé d'exécuter).
#pragma once

#include <optional>

#include "app/play/settings/settings.h"

namespace kirari::app::play {

// La crête « automatique » du grade : celle de l'écran bornée à 200-4000 nits (un écran HDR de 310 nits ne
// reçoit pas une cible de 400 ; un téléviseur de 3000 nits est exploité, B37-09) ; 1000 si inconnue.
int auto_peak_nits(std::optional<double> detected);
// Le HDR suit le système, sans réglage : la sortie est en HDR10 quand l'écran en reçoit (Windows ou le
// compositeur l'a activé) et que sa crête atteint kMinHdrPeakNits. En dessous, un écran qui se dit HDR mais
// n'a pas la lumière pour les éclats (300 nits) : l'image reste en SDR, gradée. HDR coupé dans le système sur
// un écran HDR : SDR aussi. --sdr force le SDR.
inline constexpr double kMinHdrPeakNits = 350.0;
bool system_hdr(std::optional<double> peak_nits);
// La sortie HDR voulue (Vidéo > Général) : Auto suit system_hdr ; Activé prend le HDR dès que le système en
// reçoit (peak_nits connu), même sous kMinHdrPeakNits ; Désactivé et --sdr (forced_sdr) gardent le SDR.
bool hdr_wanted(HdrMode mode, bool forced_sdr, std::optional<double> peak_nits);

}  // namespace kirari::app::play
