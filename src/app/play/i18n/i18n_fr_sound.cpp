// French table of the Audio tab (i18n_fr.h): output device, delay, synchronization. Each entry: (English key,
// French).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kSoundPage{
    Entry{"Audio delay", "Décalage audio"},
    Entry{"Audio delay: {} ms", "Décalage audio : {} ms"},
    Entry{"Audio delay of {}, which is not connected. A change is also heard on the output that replaces it.",
          "Décalage audio de {}, qui n'est pas connecté. Un changement s'entend aussi sur la sortie qui le "
          "remplace."},
    Entry{"{:.0f} fps: many TVs and phones refuse or stutter above 60.",
          "{:.0f} FPS : beaucoup de téléviseurs et de téléphones refusent ou saccadent au-delà de 60."},
    Entry{"Device", "Appareil"},
    Entry{"Display latency", "Latence de l'écran"},
    Entry{"System default ({})", "Celui du système ({})"},
    Entry{"System default", "Celui du système"},
    Entry{"System default follows the device the system picks, even when it changes. Recommended: system "
          "default.",
          "Celui du système suit l'appareil que le système choisit, même quand il change. Recommandé : celui "
          "du système."},
    Entry{"Output device", "Appareil de sortie"},
    Entry{"{} (not connected)", "{} (non connecté)"},
    Entry{"Reset to 0", "Remettre à 0"},
    Entry{"Sync", "Synchronisation"},
    Entry{"Sync playback to the display", "Caler la lecture sur l'écran"},
    Entry{"estimated", "estimée"},
    Entry{"{} channels on this device.", "{} canaux sur cet appareil."},
    Entry{"Night mode", "Mode nuit"},
    Entry{"Narrows the dynamic range: quiet voices come up, explosions and music come down, for late viewing "
          "or small speakers. 5.1 and 7.1 tracks are always mixed down to the device's channels. "
          "Recommended: off.",
          "Resserre la dynamique : les voix faibles montent, les explosions et la musique baissent, pour "
          "regarder tard ou sur de petits haut-parleurs. Les pistes 5.1 et 7.1 sont toujours mixées vers "
          "les canaux de l'appareil. Recommandé : désactivé."},
};

}  // namespace

std::span<const Entry> french_sound() {
  return kSoundPage;
}

}  // namespace kirari::app::play::i18n
