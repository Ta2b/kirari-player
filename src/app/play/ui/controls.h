// État de l'interface de lecture, séparé de son dessin (controls_draw.cpp) et testé seul :
// visibilité et fondu selon l'activité de la souris, glissement sur la barre de progression,
// volume et muet, messages brefs, et le choix de recomposer l'interface ou non.
//
// Comme dans mpv, VLC ou YouTube : la barre paraît au moindre mouvement de la souris, reste tant
// que la lecture est en pause, qu'un menu est ouvert ou que la souris est dessus, et s'efface
// après kHideAfterUs d'inactivité. Sur OLED (set_oled_care), une pause sans activité efface aussi
// la barre après kPausedHideUs : une image fixe et une barre immobile marqueraient la dalle.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/session/chapters.h"
#include "app/play/ui/button_motion.h"
#include "app/play/ui/motion.h"
#include "core/frame.h"
#include "core/messages.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::int64_t kHideAfterUs = 2'000'000;    // inactivité avant l'effacement
inline constexpr std::int64_t kPausedHideUs = 20'000'000;  // OLED : en pause, inactivité avant l'effacement
inline constexpr std::int64_t kFadeUs = 200'000;           // durée du fondu
inline constexpr std::int64_t kToastUs = 1'600'000;        // durée d'un message bref
inline constexpr std::int64_t kNoticeUs = 4'000'000;       // durée d'un avis à lire (qualité perdue, repli)
inline constexpr std::int64_t kNoticeCharUs = 70'000;      // un long avis dure davantage, 70 ms par caractère
inline constexpr std::int64_t kNoticeMaxUs = 8'000'000;
inline constexpr std::size_t kNoticesKept = 6;
inline constexpr std::int64_t kDragSeekUs = 120'000;  // seeks au plus à ce rythme pendant le glissement
inline constexpr std::int64_t kUiFrameUs = 16'000;    // interface recomposée au plus à ~60 Hz
inline constexpr std::int64_t kMorphUs = 160'000;     // lecture ⇄ pause : la transformation de l'icône
inline constexpr std::int64_t kPositionStepUs =
    1'000'000;                             // position affichée : par seconde, comme l'horloge
inline constexpr float kMaxVolume = 1.5F;  // 150 % ; cmd::SetVolume accepte jusqu'à 2
inline constexpr float kVolumeStep = 0.05F;

// Ce que la session montre, lu par le dessin à chaque image de l'interface.
// La place des messages brefs quand le menu est ouvert : son pied, à droite d'Annuler et Rétablir, en pixels
// de la fenêtre. Un message posé au-dessus de la barre tombait sur le bas du menu ; il se lit là où l'on
// regarde, et les erreurs du menu ne sont plus qu'à un endroit.
struct ToastSlot {
  float left = 0.0F;
  float top = 0.0F;
  float right = 0.0F;
  float bottom = 0.0F;
};

struct ControlsView {
  std::int64_t position_us = kNoPts;
  std::int64_t duration_us = 0;  // 0 : inconnue, la barre ne permet pas de seek
  bool paused = false;
  bool fullscreen = false;
  bool stats = false;                     // lignes de mesure (OSD, Tab) affichées
  std::span<const ChapterMark> chapters;  // dans l'ordre ; vide : boutons de chapitre absents
  bool on_source = false;                 // l'image montrée est une source, pas un instant interpolé
  std::optional<ToastSlot> toast_slot;    // le menu ouvert : les messages brefs vont dans son pied
  // Une étape de la chaîne ouverte sans elle (stage_panel_note) : un point ambre sur la roue, la raison en
  // bulle. Le message bref de l'ouverture passe ; ce témoin reste tant que la chaîne n'a pas changé.
  std::string_view chain_note;
};

// --pause-at : la lecture en cours montre-t-elle la première image source de pts at_us ou après ? Un instant
// interpolé ne compte pas : deux lectures s'arrêtent ainsi sur la même image.
inline bool pause_reached(const ControlsView& view, std::int64_t at_us) {
  return !view.paused && view.on_source && view.position_us != kNoPts && view.position_us >= at_us;
}

// Temps affiché : « 4:05 », « 12:34 », ou « 1:02:03 » quand la durée dépasse l'heure (même
// largeur pour la position et la durée). « --:-- » pour un temps inconnu.
std::string format_clock(std::int64_t us, std::int64_t duration_us);

// Décalage vers le haut des sous-titres du bas (bas du texte à text_bottom) pour qu'ils restent
// au-dessus d'une barre de hauteur reserved, sur une sortie de hauteur height ; 0 s'ils y sont déjà.
float subtitle_lift(float text_bottom, float height, float reserved);
// C24-03 : parmi des rectangles de sous-titres (haut, bas), ceux du paquet collé au bas de l'image : en
// partant du plus bas, on remonte tant que l'écart avec le rectangle suivant reste d'une ligne (5 % de la
// hauteur). Un panneau typographié de la moitié basse, séparé du dialogue, n'en fait pas partie et ne monte
// pas avec lui. Rend un drapeau par rectangle, dans l'ordre donné ; seuls ceux de la moitié basse comptent.
std::vector<bool> bottom_cluster(std::span<const std::pair<float, float>> spans, float height);
// La montée demandée à libass (subs::RenderTarget::line_lift) pour une barre de reserved pixels sur une
// sortie de height pixels : la part de la hauteur que la barre prend, au plus la moitié ; 0 sans barre.
float line_lift(int reserved, int height);

// Fraction de la barre ↔ temps, bornés à [0, 1] et [0, durée].
double fraction_of(std::int64_t position_us, std::int64_t duration_us);
std::int64_t time_at(double fraction, std::int64_t duration_us);
// Le temps qui reste, au moins 0 ; kNoPts (« --:-- ») tant que la position est inconnue : avant la première
// image, et au passage à l'épisode suivant pendant que la carte s'efface. durée − kNoPts débordait (vu sous
// UBSan, essai du 10 décembre 2026 : deux épisodes enchaînés).
std::int64_t remaining_us(std::int64_t position_us, std::int64_t duration_us);

class Controls {
 public:
  // Mouvement, clic ou molette : la barre paraît (fondu) et le délai d'effacement repart.
  void activity(std::int64_t now_us);
  // La souris a quitté la fenêtre : la barre s'efface sans attendre (sauf pause ou menu).
  void pointer_left(std::int64_t now_us);
  // Souris sur la barre, menu ouvert ou glissement : la barre reste.
  void set_held(bool held) { held_ = held; }
  // « Watch credits » : la carte de cet épisode suivant ne revient pas (une autre vidéo l'efface).
  void dismiss_next(std::string next) { dismissed_next_ = std::move(next); }
  bool next_dismissed(std::string_view next) const {
    return !dismissed_next_.empty() && dismissed_next_ == next;
  }
  // L'apparition des pièces posées au-dessus de la barre (motion.h) : la carte de l'épisode suivant et
  // « Skip opening ». Pendant leur course, l'interface se recompose (needs_frame).
  Appear& next_card_motion() { return next_card_; }
  Appear& skip_motion() { return skip_pill_; }
  // Écran OLED : la pause ne retient plus la barre au-delà de kPausedHideUs sans activité.
  void set_oled_care(bool on) { oled_care_ = on; }

  // Opacité de la barre : 1 visible, 0 effacée, entre les deux pendant un fondu.
  float opacity(std::int64_t now_us, bool paused) const;
  bool shown(std::int64_t now_us, bool paused) const { return opacity(now_us, paused) > 0.0F; }
  // Le curseur se cache avec la barre, sauf hors de la fenêtre.
  bool cursor_hidden(std::int64_t now_us, bool paused) const;

  // Volume (gain 0 à kMaxVolume) et muet ; chaque changement rend la commande pour audio.
  float volume() const { return volume_; }
  bool muted() const { return muted_; }
  cmd::SetVolume set_volume(float volume);  // borne, et quitte le muet
  cmd::SetVolume step_volume(float delta);
  cmd::SetVolume toggle_mute();
  cmd::SetVolume volume_command() const { return {.gain = muted_ ? 0.0F : volume_}; }

  // Clic sur l'image, hors de la barre (P3.77) : le simple clic met en pause (ou reprend) tout de suite ; le
  // second d'un double clic (au seuil du système, compté par SDL) bascule le plein écran et annule la pause
  // du premier. Au-delà, rien.
  enum class VideoClick : std::uint8_t { TogglePause, Fullscreen };
  static std::optional<VideoClick> click(int clicks);

  // Barre de progression. Clic : la tête suit la souris (press) ; glissement : seeks au point
  // clé, au plus toutes les kDragSeekUs et seulement si la cible a changé ; au lâcher, un seek
  // exact.
  void press(double fraction);
  std::optional<cmd::Seek> drag_to(double fraction, std::int64_t duration_us, std::int64_t now_us);
  cmd::Seek release(double fraction, std::int64_t duration_us);
  bool dragging() const { return dragging_; }
  // Fraction affichée pendant le glissement (la tête suit la souris, pas l'image).
  std::optional<double> drag_fraction() const {
    return dragging_ ? std::optional(drag_fraction_) : std::nullopt;
  }

  // Message bref (volume, piste, réglage), en haut de l'écran.
  void notify(const i18n::Translated& text, std::int64_t now_us);
  // Avis à lire (qualité perdue, repli d'un moteur, A24-01) : montré plus longtemps qu'un message bref, et à
  // la suite de ceux qui attendent au lieu de les remplacer. Un message bref passe devant le temps de
  // s'afficher, puis l'avis reprend.
  void warn(const i18n::Translated& text, std::int64_t now_us);
  // Message d'avant la lecture (installation, repli) : mis de côté, montré à la première image, comme des
  // avis.
  void defer(const i18n::Translated& text);
  void show_deferred(std::int64_t now_us);
  std::optional<std::string_view> toast(std::int64_t now_us) const;
  float toast_opacity(std::int64_t now_us) const;

  // Faut-il recomposer l'interface à ce tour ? Oui après une entrée (input_pending), pendant un
  // fondu ou un message, quand la position affichée change d'un pas, et une fois après que la
  // barre s'est effacée (pour l'ôter de l'écran). Jamais plus souvent que kUiFrameUs.
  bool needs_frame(std::int64_t now_us, const ControlsView& view, bool input_pending) const;
  // L'interface vient d'être recomposée avec view ; drawn : quelque chose était visible.
  void framed(std::int64_t now_us, const ControlsView& view, bool drawn);
  bool drawn() const { return drawn_; }
  // L'icône de lecture qui devient pause, et l'inverse, en kMorphUs après le changement : 0 lecture, 1 pause.
  float play_pause_shape(std::int64_t now_us, bool paused) const;

  // Un fondu, un message, une carte ou l'icône de lecture en route : la boucle ne dort pas plus d'une image
  // d'interface (kUiFrameUs), sinon l'animation suit le rythme de la vidéo, ou 30 Hz en pause.
  bool animating(std::int64_t now_us, bool paused) const;

  // Les ressorts des boutons de la barre, d'une image à l'autre (button_motion.h).
  ButtonMotions& buttons() { return buttons_; }

 private:
  bool fading_in(std::int64_t now_us) const;

  ButtonMotions buttons_;

  std::optional<std::int64_t> active_at_;  // dernière activité ; rien : jamais montrée
  std::int64_t shown_since_ = 0;           // début du fondu d'apparition
  bool left_ = false;                      // souris hors de la fenêtre
  std::int64_t left_at_ = 0;
  bool held_ = false;
  std::string dismissed_next_;
  Appear next_card_;
  Appear skip_pill_;
  bool oled_care_ = false;
  float volume_ = 1.0F;
  bool muted_ = false;
  bool dragging_ = false;
  double drag_fraction_ = 0.0;
  std::optional<std::int64_t> drag_seek_at_;
  std::int64_t drag_target_us_ = -1;
  struct Notice {
    std::string text;
    std::int64_t at_us = 0;
    std::int64_t duration_us = kNoticeUs;
  };
  bool brief_shown(std::int64_t now_us) const;
  const Notice* notice_at(std::int64_t now_us) const;

  std::string toast_;
  std::vector<std::string> deferred_;
  std::vector<Notice> notices_;  // dans l'ordre : chacun commence quand le précédent finit
  std::int64_t toast_at_us_ = 0;
  std::optional<std::int64_t> framed_at_;
  std::int64_t framed_position_step_ = -1;
  bool framed_paused_ = false;
  std::uint64_t framed_chapters_ = 0;  // empreinte des chapitres de la dernière image
  std::int64_t paused_changed_us_ =
      0;  // le dernier changement de pause vu par framed, pour la transformation
  bool drawn_ = false;
};

}  // namespace kirari::app::play
