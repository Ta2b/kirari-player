// Table française de l'onglet Audio (i18n_fr.h) : appareil de sortie, délai, synchronisation. Chaque
// entrée : (clé anglaise, français).
#include <array>

#include "app/play/i18n/i18n_fr.h"

namespace kirari::app::play::i18n {
namespace {

constexpr std::array kSoundPage{
    Entry{"Audio delay (ms)", "Décalage audio (ms)"},
    Entry{"Audio delay: {} ms", "Décalage audio : {} ms"},
    Entry{"{:.0f} fps: many TVs and phones refuse or stutter above 60.",
          "{:.0f} i/s : beaucoup de téléviseurs et de téléphones refusent ou saccadent au-delà de 60."},
    Entry{"Device", "Appareil"},
    Entry{"Display latency (ms)", "Latence de l'écran (ms)"},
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
};

}  // namespace

std::span<const Entry> french_sound() {
  return kSoundPage;
}

}  // namespace kirari::app::play::i18n
