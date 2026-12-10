// Piste de sous-titres libass : en-tête ASS d'un conteneur suivi de ses
// paquets, piste texte (SRT, UTF-8) d'un conteneur, ou fichier externe.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "core/types.h"
#include "subs/ass_library.h"
#include "subs/srt.h"
#include "subs/timebase.h"
#include "subs/vsfilter_color.h"

struct ass_track;

namespace kirari::subs {

// Taille maximale d'un script lu en entier (fichier externe, en-tête).
inline constexpr std::size_t kMaxScriptBytes = std::size_t{64} << 20;
// Taille maximale d'un paquet.
inline constexpr std::size_t kMaxPacketBytes = std::size_t{1} << 20;
// Plafonds cumulés d'une piste de conteneur (A17-14) : autant de texte qu'un script externe, et un
// million d'événements, bien au-delà d'un film à karaoké. Au-delà, les paquets sont écartés.
inline constexpr std::size_t kMaxTrackBytes = kMaxScriptBytes;
inline constexpr int kMaxTrackEvents = 1 << 20;

enum class TrackKind : std::uint8_t {
  Ass,   // paquets Matroska « ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text »
  Text,  // paquets de texte SRT en UTF-8, balises <i>, <font>…
};

struct SubtitlePacket {
  std::int64_t start_us = 0;
  std::int64_t duration_us = 0;
  std::string data;
};

class SubtitleTrack {
 public:
  // Piste ASS d'un conteneur, depuis son CodecPrivate. Refus si l'en-tête est
  // vide, trop gros ou sans section ASS reconnue.
  static std::expected<SubtitleTrack, Refusal> from_header(const AssLibrary& library,
                                                           std::string_view header);
  // Piste texte d'un conteneur, sur l'en-tête text_track_header(look).
  static std::expected<SubtitleTrack, Refusal> text(const AssLibrary& library,
                                                    TextLook look = TextLook::Outline);
  // Script ASS ou SSA complet, en mémoire.
  static std::expected<SubtitleTrack, Refusal> from_ass(const AssLibrary& library, std::string_view script);
  // Fichier SRT complet, en mémoire.
  static std::expected<SubtitleTrack, Refusal> from_srt(const AssLibrary& library, std::string_view file,
                                                        TextLook look = TextLook::Outline);
  // Fichier externe .ass, .ssa ou .srt, d'au plus kMaxScriptBytes.
  static std::expected<SubtitleTrack, Refusal> load(const AssLibrary& library,
                                                    const std::filesystem::path& path,
                                                    TextLook look = TextLook::Outline);

  // Ajoute un paquet ; un doublon, revu après un seek, est ignoré.
  // Refus : horodatage, durée ou taille hors de leurs bornes ; piste pleine (kMaxTrackBytes,
  // kMaxTrackEvents), dit une fois, les paquets suivants écartés sans un mot.
  std::expected<void, Refusal> add_packet(const SubtitlePacket& packet);

  TrackKind kind() const { return kind_; }
  // Le décalage, en µs, de now_us au début de la réplique movement crans plus loin (−1 : celle d'avant,
  // +1 : la suivante) ; rien s'il n'y en a pas (ass_step_sub).
  std::optional<std::int64_t> step_us(std::int64_t now_us, int movement) const;
  // Le décalage, en µs, de now_us au prochain début ou à la prochaine fin d'une réplique : l'instant où ce
  // que montre la piste change, au-delà des animations d'une réplique ; rien s'il n'y en a plus.
  std::optional<std::int64_t> change_us(std::int64_t now_us) const;
  // Les répliques de la piste, début et fin en µs, dans l'ordre du script (le calage sur l'audio).
  struct EventSpan {
    std::int64_t start_us = 0;
    std::int64_t end_us = 0;
  };
  std::vector<EventSpan> event_spans() const;
  int event_count() const;
  // En-tête « YCbCr Matrix » du script ; None pour une piste texte.
  ScriptMatrix script_matrix() const;
  // Le script porte une section [Fonts] : libass a joint ses polices à la
  // bibliothèque en le lisant, un moteur qui a déjà rendu doit les revoir.
  bool embeds_fonts() const { return embeds_fonts_; }
  // Les styles dont la police est family (sans égard à la casse) prennent replacement, élargie de scale_x ;
  // rend leur nombre. Les balises \fn des événements ne changent pas.
  int substitute_font(std::string_view family, std::string_view replacement, double scale_x);
  ass_track* get() const { return track_.get(); }

 private:
  struct Free {
    void operator()(ass_track* track) const;
  };
  SubtitleTrack(std::unique_ptr<ass_track, Free> track, TrackKind kind, bool embeds_fonts);
  static std::expected<SubtitleTrack, Refusal> create(const AssLibrary& library, TrackKind kind,
                                                      std::string_view header);

  std::unique_ptr<ass_track, Free> track_;
  TrackKind kind_;
  bool embeds_fonts_ = false;
  // Paquets texte déjà vus (début, durée, texte) : libass ne déduplique que par
  // ReadOrder, que le texte n'a pas.
  std::set<std::tuple<std::int64_t, std::int64_t, std::string>> seen_text_;
  std::size_t bytes_ = 0;  // texte des paquets retenus
  bool full_ = false;      // un plafond cumulé atteint, déjà dit
};

}  // namespace kirari::subs
