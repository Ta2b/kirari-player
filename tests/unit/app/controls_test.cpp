// État de la barre de lecture, sans ImGui ni fenêtre : visibilité, glissement sur la barre,
// volume, clics sur l'image, messages brefs et choix de recomposer l'interface.
#include "app/play/ui/controls.h"

#include <array>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "app/play/session/input.h"
#include "app/play/ui/motion.h"

namespace kirari::app::play {
namespace {

using Catch::Matchers::WithinAbs;

constexpr std::int64_t kMs = 1'000;
constexpr std::int64_t kS = 1'000'000;

TEST_CASE("Le temps s'affiche comme dans un lecteur", "[app][controls]") {
  CHECK(format_clock(0, 24 * 60 * kS) == "0:00");
  CHECK(format_clock(65 * kS + 900 * kMs, 24 * 60 * kS) == "1:05");
  CHECK(format_clock(23 * 60 * kS + 59 * kS, 24 * 60 * kS) == "23:59");
  CHECK(format_clock(65 * kS, 2 * 3600 * kS) == "0:01:05");  // même forme que la durée
  CHECK(format_clock(3723 * kS, 2 * 3600 * kS) == "1:02:03");
  CHECK(format_clock(kNoPts, 0) == "--:--");
  CHECK(format_clock(-1, 0) == "--:--");
}

// Un nom de cas ne commence pas par « -- » : CTest le passe à Catch2, qui le lirait comme une option.
TEST_CASE("Pause à --pause-at : la première image source à l'instant demandé, pas un instant interpolé",
          "[app][controls]") {
  ControlsView view{.position_us = 980 * kS + 20 * kMs, .on_source = false};
  CHECK_FALSE(pause_reached(view, 980 * kS));  // interpolée : la lecture continue
  view.on_source = true;
  CHECK(pause_reached(view, 980 * kS));
  CHECK_FALSE(pause_reached(view, 981 * kS));  // pas encore
  view.paused = true;
  CHECK_FALSE(pause_reached(view, 980 * kS));                      // déjà en pause
  CHECK_FALSE(pause_reached(ControlsView{.on_source = true}, 0));  // position inconnue
}

TEST_CASE("Les sous-titres du bas montent au-dessus de la barre visible", "[app][controls]") {
  CHECK(subtitle_lift(1400.0F, 1440.0F, 190.0F) == 150.0F);
  CHECK(subtitle_lift(1200.0F, 1440.0F, 190.0F) == 0.0F);  // déjà au-dessus
  CHECK(subtitle_lift(1400.0F, 1440.0F, 0.0F) == 0.0F);    // barre cachée
}

TEST_CASE("Fraction de la barre et temps se répondent, bornés", "[app][controls]") {
  CHECK(fraction_of(30 * kS, 120 * kS) == 0.25);
  CHECK(fraction_of(200 * kS, 120 * kS) == 1.0);
  CHECK(fraction_of(kNoPts, 120 * kS) == 0.0);
  CHECK(fraction_of(10 * kS, 0) == 0.0);  // durée inconnue
  CHECK(time_at(0.5, 120 * kS) == 60 * kS);
  CHECK(time_at(-0.2, 120 * kS) == 0);
  CHECK(time_at(1.7, 120 * kS) == 120 * kS);
  CHECK(time_at(0.5, 0) == 0);
}

// Essai du 10 décembre 2026 : au passage à l'épisode suivant, la carte qui s'efface calculait durée − kNoPts
// (UBSan : « signed integer overflow: 2652000 - -9223372036854775808 »).
TEST_CASE("Le temps restant est inconnu tant que la position l'est, jamais négatif", "[app][controls]") {
  CHECK(remaining_us(30 * kS, 120 * kS) == 90 * kS);
  CHECK(remaining_us(kNoPts, 120 * kS) == kNoPts);
  CHECK(format_clock(remaining_us(kNoPts, 120 * kS), 120 * kS) == "--:--");
  CHECK(remaining_us(200 * kS, 120 * kS) == 0);
  CHECK(remaining_us(-5 * kS, 120 * kS) == 120 * kS);  // un pts négatif (décalage du conteneur) : le début
  CHECK(remaining_us(10 * kS, 0) == 0);                // durée inconnue
}

TEST_CASE("La barre paraît au mouvement de la souris et s'efface après l'inactivité", "[app][controls]") {
  Controls controls;
  CHECK(controls.opacity(0, false) == 0.0F);  // jamais montrée
  controls.activity(10 * kS);
  CHECK(controls.opacity(10 * kS, false) == 0.0F);  // début du fondu
  CHECK_THAT(controls.opacity(10 * kS + kFadeUs / 2, false), WithinAbs(0.5, 1e-3));
  CHECK(controls.opacity(10 * kS + kFadeUs, false) == 1.0F);
  CHECK(controls.opacity(10 * kS + kHideAfterUs, false) == 1.0F);
  CHECK_THAT(controls.opacity(10 * kS + kHideAfterUs + kFadeUs / 2, false), WithinAbs(0.5, 1e-3));
  CHECK(controls.opacity(10 * kS + kHideAfterUs + kFadeUs, false) == 0.0F);
  CHECK(controls.cursor_hidden(10 * kS + kHideAfterUs + kFadeUs, false));
  CHECK_FALSE(controls.cursor_hidden(10 * kS + kHideAfterUs, false));
}

TEST_CASE("Un mouvement pendant l'affichage prolonge la barre sans refaire le fondu", "[app][controls]") {
  Controls controls;
  controls.activity(0);
  controls.activity(kS);
  CHECK(controls.opacity(kS, false) == 1.0F);
  CHECK(controls.opacity(kS + kHideAfterUs - 1, false) == 1.0F);
  CHECK(controls.opacity(kS + kHideAfterUs + kFadeUs, false) == 0.0F);
}

TEST_CASE("OLED : en pause, la barre s'efface après 20 s sans activité, sauf sur un menu",
          "[app][controls]") {
  Controls controls;
  controls.set_oled_care(true);
  controls.activity(0);
  CHECK(controls.opacity(kPausedHideUs - 1, true) == 1.0F);
  CHECK_THAT(controls.opacity(kPausedHideUs + kFadeUs / 2, true), WithinAbs(0.5, 1e-3));
  CHECK(controls.opacity(kPausedHideUs + kFadeUs, true) == 0.0F);
  CHECK(controls.cursor_hidden(kPausedHideUs + kFadeUs, true));
  controls.set_held(true);  // menu ouvert : la barre reste
  CHECK(controls.opacity(kPausedHideUs + kFadeUs, true) == 1.0F);
  controls.set_held(false);
  controls.activity(30 * kS);  // la souris bouge : elle revient
  CHECK(controls.opacity(30 * kS + kFadeUs, true) == 1.0F);
  controls.set_oled_care(false);  // hors OLED, la pause la garde
  CHECK(controls.opacity(30 * kS + kPausedHideUs + kFadeUs, true) == 1.0F);
}

TEST_CASE("La barre reste en pause, sur un menu ou pendant un glissement", "[app][controls]") {
  Controls controls;
  controls.activity(0);
  const std::int64_t later = kHideAfterUs + 10 * kS;
  CHECK(controls.opacity(later, false) == 0.0F);
  CHECK(controls.opacity(later, true) == 1.0F);  // pause
  controls.set_held(true);
  CHECK(controls.opacity(later, false) == 1.0F);
  controls.set_held(false);
  controls.press(0.3);
  CHECK(controls.opacity(later, false) == 1.0F);
  static_cast<void>(controls.release(0.3, 100 * kS));
  CHECK(controls.opacity(later, false) == 0.0F);
}

TEST_CASE("La souris qui quitte la fenêtre efface la barre sans attendre", "[app][controls]") {
  Controls controls;
  controls.activity(0);
  controls.pointer_left(kS);
  CHECK(controls.opacity(kS + kFadeUs, false) == 0.0F);
  CHECK_FALSE(controls.cursor_hidden(kS + kFadeUs, false));  // le curseur n'est plus à nous
  controls.activity(2 * kS);                                 // retour : nouveau fondu
  CHECK(controls.opacity(2 * kS, false) == 0.0F);
  CHECK(controls.opacity(2 * kS + kFadeUs, false) == 1.0F);
}

TEST_CASE("Glisser sur la barre fait des seeks rapides espacés, le lâcher un seek exact", "[app][controls]") {
  Controls controls;
  const std::int64_t duration = 100 * kS;
  controls.press(0.25);
  CHECK(controls.dragging());
  CHECK(controls.drag_fraction() == 0.25);

  auto first = controls.drag_to(0.3, duration, 0);
  REQUIRE(first);
  CHECK(first->target_us == 30 * kS);
  CHECK_FALSE(first->exact);
  CHECK_FALSE(controls.drag_to(0.35, duration, kDragSeekUs - 1));  // trop tôt
  CHECK(controls.drag_fraction() == 0.35);                         // la tête suit quand même
  CHECK_FALSE(controls.drag_to(0.3, duration, kDragSeekUs));       // même cible que le dernier
  auto second = controls.drag_to(0.4, duration, kDragSeekUs);
  REQUIRE(second);
  CHECK(second->target_us == 40 * kS);

  const cmd::Seek last = controls.release(0.42, duration);
  CHECK(last.target_us == 42 * kS);
  CHECK(last.exact);
  CHECK_FALSE(controls.dragging());
  CHECK_FALSE(controls.drag_fraction());
}

TEST_CASE("Sans durée connue, la barre ne seek pas en glissant", "[app][controls]") {
  Controls controls;
  CHECK_FALSE(controls.drag_to(0.5, 0, 0));
  CHECK(controls.release(0.5, 0).target_us == 0);
}

TEST_CASE("Volume : bornes, pas réguliers, muet", "[app][controls]") {
  Controls controls;
  CHECK(controls.volume() == 1.0F);
  CHECK(controls.set_volume(3.0F).gain == kMaxVolume);
  CHECK(controls.set_volume(-1.0F).gain == 0.0F);
  CHECK_THAT(controls.set_volume(0.83F).gain, WithinAbs(0.83, 1e-6));
  CHECK_THAT(controls.step_volume(kVolumeStep).gain, WithinAbs(0.9, 1e-5));  // retombe sur un pas
  CHECK_THAT(controls.step_volume(-kVolumeStep).gain, WithinAbs(0.85, 1e-5));

  CHECK(controls.toggle_mute().gain == 0.0F);
  CHECK(controls.muted());
  CHECK_THAT(controls.volume(), WithinAbs(0.85, 1e-5));  // gardé pendant le muet
  CHECK_THAT(controls.toggle_mute().gain, WithinAbs(0.85, 1e-5));
  controls.toggle_mute();
  CHECK_THAT(controls.step_volume(kVolumeStep).gain, WithinAbs(0.9, 1e-5));  // régler quitte le muet
  CHECK_FALSE(controls.muted());
}

TEST_CASE("Clic sur l'image : pause tout de suite, le double clic l'annule et passe en plein écran (P3.77)",
          "[app][controls]") {
  CHECK(Controls::click(1) == Controls::VideoClick::TogglePause);
  CHECK(Controls::click(2) == Controls::VideoClick::Fullscreen);
  CHECK_FALSE(Controls::click(3));
}

TEST_CASE("Message bref : visible puis effacé en fondu", "[app][controls]") {
  Controls controls;
  CHECK_FALSE(controls.toast(0));
  controls.notify(i18n::Translated::data("Volume 80 %"), kS);
  REQUIRE(controls.toast(kS));
  CHECK(*controls.toast(kS) == "Volume 80 %");
  CHECK(controls.toast_opacity(kS) == 1.0F);
  CHECK_THAT(controls.toast_opacity(kS + kToastUs - kFadeUs / 2), WithinAbs(0.5, 1e-3));
  CHECK_FALSE(controls.toast(kS + kToastUs));
}

TEST_CASE("Avis à lire : mis à la suite, jamais remplacés par le suivant (A24-01)", "[app][controls]") {
  Controls controls;
  controls.warn(i18n::Translated::data("DistilDRBA unavailable: using RIFE"), kS);
  controls.warn(i18n::Translated::data("Instant mode: too many frames lost, back to Stable"), kS + 100'000);
  // Le premier reste lisible bien plus qu'un message bref, le second vient quand il finit.
  REQUIRE(controls.toast(kS + kToastUs + 500'000));
  CHECK(*controls.toast(kS + kToastUs + 500'000) == "DistilDRBA unavailable: using RIFE");
  const std::int64_t first_ends = kS + kNoticeUs;
  REQUIRE(controls.toast(first_ends + 1));
  CHECK(*controls.toast(first_ends + 1) == "Instant mode: too many frames lost, back to Stable");
  CHECK_FALSE(controls.toast(kS + 2 * kNoticeMaxUs));
  // Le même avis redit coup sur coup ne s'empile pas.
  Controls again;
  again.warn(i18n::Translated::data("Same"), kS);
  again.warn(i18n::Translated::data("Same"), kS + 1);
  CHECK_FALSE(again.toast(kS + 2 * kNoticeUs + 1));
}

TEST_CASE("Un message bref passe devant un avis, qui reprend ensuite", "[app][controls]") {
  Controls controls;
  controls.warn(i18n::Translated::data("Quality lost"), kS);
  controls.notify(i18n::Translated::data("Volume 80 %"), kS + 1'000'000);
  CHECK(*controls.toast(kS + 1'500'000) == "Volume 80 %");
  const std::int64_t after = kS + 1'000'000 + kToastUs;
  REQUIRE(controls.toast(after + 1));
  CHECK(*controls.toast(after + 1) == "Quality lost");
}

TEST_CASE("L'interface se recompose seulement quand elle change", "[app][controls]") {
  Controls controls;
  ControlsView view{.position_us = 10 * kS, .duration_us = 100 * kS};
  CHECK_FALSE(controls.needs_frame(0, view, false));  // rien de visible, rien dessiné

  controls.activity(kS);
  CHECK(controls.needs_frame(kS, view, true));
  controls.framed(kS, view, true);
  CHECK_FALSE(controls.needs_frame(kS + kUiFrameUs - 1, view, true));  // au plus ~60 Hz
  CHECK(controls.needs_frame(kS + kUiFrameUs, view, false));           // fondu en cours

  const std::int64_t steady = kS + kFadeUs;
  controls.framed(steady, view, true);
  CHECK_FALSE(controls.needs_frame(steady + kUiFrameUs, view, false));  // rien n'a bougé
  view.position_us += kPositionStepUs;
  CHECK(controls.needs_frame(steady + kUiFrameUs, view, false));  // la position a avancé d'un pas
  controls.framed(steady + kUiFrameUs, view, true);
  view.paused = true;
  CHECK(controls.needs_frame(steady + 2 * kUiFrameUs, view, false));
  controls.framed(steady + 2 * kUiFrameUs, view, true);
  // En pause, l'icône posée, l'opening trouvé en fond paraît sur la barre sans attendre que la position
  // bouge.
  const std::int64_t still = steady + 2 * kUiFrameUs + kMorphUs;
  controls.framed(still, view, true);
  CHECK_FALSE(controls.needs_frame(still + kUiFrameUs, view, false));
  const std::array<ChapterMark, 2> found{{{.start_us = 0}, {.start_us = 5 * kS, .title = "Opening"}}};
  view.chapters = found;
  CHECK(controls.needs_frame(still + kUiFrameUs, view, false));
  controls.framed(still + kUiFrameUs, view, true);
  CHECK_FALSE(controls.needs_frame(still + 2 * kUiFrameUs, view, false));
  view.paused = false;
  controls.framed(still + 2 * kUiFrameUs, view, true);

  const std::int64_t gone = kS + kHideAfterUs + kFadeUs;
  CHECK(controls.needs_frame(gone, view, false));  // une dernière fois pour l'ôter de l'écran
  controls.framed(gone, view, false);
  CHECK_FALSE(controls.needs_frame(gone + kS, view, false));
}

TEST_CASE("Un menu ouvert au clavier, barre effacée, redessine l'interface", "[app][controls]") {
  Controls controls;
  const ControlsView view{.position_us = 10 * kS, .duration_us = 100 * kS};
  // Une touche seule ne fait pas paraître la barre : sans rien de visible, pas d'image.
  CHECK_FALSE(controls.needs_frame(kS, view, true));
  controls.set_held(true);  // PlayerUi::toggle_settings
  CHECK(controls.needs_frame(kS, view, true));
  controls.framed(kS, view, true);
  controls.set_held(false);  // menu refermé : une dernière image pour l'ôter
  CHECK(controls.needs_frame(kS + kUiFrameUs, view, false));
}

}  // namespace
TEST_CASE("C24-03 : un panneau séparé du dialogue ne monte pas avec lui", "[app][controls]") {
  constexpr float kHeight = 1000.0F;
  const std::vector<std::pair<float, float>> spans{
      {900.0F, 940.0F},  // dernière ligne du dialogue
      {855.0F, 895.0F},  // première ligne, collée à la précédente
      {600.0F, 700.0F},  // panneau typographié, bien plus haut
      {100.0F, 140.0F},  // moitié haute : jamais montée
  };
  const std::vector<bool> lifted = bottom_cluster(spans, kHeight);
  REQUIRE(lifted.size() == 4);
  CHECK(lifted[0]);
  CHECK(lifted[1]);
  CHECK_FALSE(lifted[2]);
  CHECK_FALSE(lifted[3]);
  CHECK(bottom_cluster({}, kHeight).empty());
}

}  // namespace kirari::app::play

TEST_CASE("flèche maintenue : seeks sur point clé, puis exact au relâchement (P3.43)", "[app][controls]") {
  using namespace kirari::app::play;
  const kirari::core::KeyMap keys = kirari::core::KeyMap::defaults();
  SDL_Event down{};
  down.type = SDL_EVENT_KEY_DOWN;
  down.key.key = SDLK_RIGHT;
  down.key.repeat = true;
  down.key.scancode = SDL_SCANCODE_RIGHT;
  const auto held = input_of(down, keys);
  REQUIRE(held);
  const auto* command = std::get_if<kirari::Command>(&*held);
  REQUIRE(command != nullptr);
  const auto* seek = std::get_if<kirari::cmd::SeekRelative>(command);
  REQUIRE(seek != nullptr);
  CHECK(seek->delta_us > 0);
  CHECK_FALSE(seek->exact);
  SDL_Event up{};
  up.type = SDL_EVENT_KEY_UP;
  up.key.key = SDLK_RIGHT;
  up.key.scancode = SDL_SCANCODE_RIGHT;
  const auto released = input_of(up, keys);
  REQUIRE(released);
  const auto* last = std::get_if<kirari::cmd::SeekRelative>(&std::get<kirari::Command>(*released));
  REQUIRE(last != nullptr);
  CHECK(last->delta_us == 0);
  CHECK(last->exact);
  CHECK_FALSE(input_of(up, keys));  // un relâchement sans répétition ne dit rien
}

TEST_CASE("Lecture ⇄ pause : l'icône part de l'ancienne forme, sans aller-retour", "[app][controls]") {
  using namespace kirari::app::play;
  set_reduced_motion(false);
  Controls controls;
  ControlsView view;
  view.paused = false;
  controls.framed(0, view, true);
  CHECK(controls.play_pause_shape(1'000'000, false) == 1.0F);  // en lecture : l'icône pause
  // L'image qui voit la pause montre encore l'icône d'avant ; la transformation part de là ensuite.
  CHECK(controls.play_pause_shape(1'000'000, true) == 1.0F);
  view.paused = true;
  controls.framed(1'000'000, view, true);
  float last = controls.play_pause_shape(1'000'000, true);
  CHECK(last == 1.0F);
  for (std::int64_t t = 1'016'000; t <= 1'000'000 + kMorphUs; t += 16'000) {
    const float now = controls.play_pause_shape(t, true);
    CHECK(now <= last);
    last = now;
  }
  CHECK(controls.play_pause_shape(2'000'000, true) == 0.0F);
}
