// Démultiplexage d'un fichier avec libavformat : pistes, chapitres, paquets, seek.
//
// Tous les horodatages sortent en microsecondes depuis le début du fichier
// (start_time du conteneur), y compris dans l'AVPacket partagé : un décodeur
// règle pkt_timebase à 1/1 000 000 et ses images sortent dans la même échelle.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

#include "core/types.h"
#include "media/mkv_chapters.h"
#include "media/packet.h"
#include "media/track.h"

namespace kirari::media {

enum class SeekTarget : std::uint8_t {
  // Point clé qui s'affiche à ou avant la cible, base du seek exact : toutes les
  // images de la cible jusqu'à la fin se décodent depuis lui, même si l'index du
  // conteneur est en dts (MP4 avec images B) ou le GOP ouvert.
  PreviousKeyframe,
  NearestKeyframe,  // point clé le plus proche, avant ou après : seek rapide
};

// Pour les tests : à partir du paquet `after_packets`, les `count` lectures suivantes du fichier
// échouent avec `error`, comme un disque ou un partage réseau qui hésite.
struct ReadFault {
  std::uint64_t after_packets = 0;
  int count = 0;
  int error = 0;
  // Vrai : l'erreur est posée dans l'AVIOContext et la lecture rend AVERROR_EOF, comme le fait
  // un démultiplexeur MP4 après une erreur d'E/S (A14-01).
  bool sticky_eof = false;
  // Attente cumulée au-delà de laquelle une erreur d'E/S met fin à la lecture ; 0 : la valeur du lecteur.
  int io_budget_ms = 0;
};

struct OpenOptions {
  // Faux : les pièces jointes (polices) ne sont pas décrites ni recopiées. Pour les lectures annexes
  // (sous-titres en avance, pré-analyse, images fixes) qui n'en ont que faire (B35-01).
  bool attachments = true;
};

class Demuxer {
 public:
  // stop : un arrêt demandé pendant l'ouverture (fermeture de la vidéo) l'interrompt comme interrupt() ;
  // l'ouverture d'un fichier sur un partage muet ne retient pas la fermeture (B30-01).
  static std::expected<Demuxer, Refusal> open(const std::filesystem::path& path, OpenOptions options = {},
                                              std::stop_token stop = {});

  Demuxer(Demuxer&&) noexcept;
  Demuxer& operator=(Demuxer&&) noexcept;
  ~Demuxer();

  // Pistes vidéo, audio, sous-titres et pièces jointes ; les flux de données sont omis.
  const std::vector<TrackInfo>& tracks() const;
  const std::vector<Chapter>& chapters() const;
  // Matroska : une édition ordonnée ou des chapitres liés, que chapters() aplatit (A14-03).
  ChapterLayout chapter_layout() const;
  const TrackInfo* track(int index) const;  // nullptr si absente
  std::int64_t duration_us() const;         // 0 si inconnue

  // B15-01 : la mesure du télécinéma (media/telecine.h) tranche ce que la cadence seule avait supposé. Faux :
  // la piste est du vrai 30i, désentrelacé sans jeter d'image et à sa cadence d'origine (29,97 i/s).
  void set_inverse_telecine(int index, bool telecine);
  // C15-01 : les champs de la piste sont du même instant (mesuré) : fieldmatch avant bwdif.
  void set_field_match(int index, bool match);

  // Ne lit plus que ces pistes ; le conteneur saute les autres.
  std::expected<void, Refusal> keep_only(std::span<const int> tracks);

  // Fait échouer, depuis n'importe quel thread, la lecture ou le seek en cours et toutes les
  // suivantes : la fermeture ne reste pas suspendue à un partage réseau qui ne répond plus. Sans
  // retour possible ; le Demuxer ne sert plus qu'à être détruit.
  void interrupt();

  // Paquet suivant dans l'ordre du fichier ; std::nullopt en fin de fichier. Une erreur de
  // lecture est retentée ; si elle dure, le refus est `recoverable` : la suite du fichier est
  // illisible, la lecture s'arrête là comme à la fin du fichier. Après interrupt(), le refus ne
  // l'est pas.
  std::expected<std::optional<Packet>, Refusal> read();

  // Pour les tests : fait échouer des lectures du fichier, voir ReadFault.
  void fail_reads(ReadFault fault);

  // Place la lecture sur un point clé de la piste `reference` proche de target_us.
  // Une cible négative ou au-delà de la durée connue est refusée. Les paquets lus
  // pour vérifier le point clé sont rendus ensuite par read(), dans l'ordre.
  std::expected<void, Refusal> seek(std::int64_t target_us, int reference, SeekTarget where);
  // Place le fichier avant target_us d'après l'index de la piste `reference`, sans lire de point clé :
  // pour une lecture qui ne garde que des pistes annexes (keep_only), comme la pré-lecture des
  // sous-titres (A17-05). La lecture reprend au plus tard à la cible ; une cible négative vaut 0.
  std::expected<void, Refusal> seek_file(std::int64_t target_us, int reference);
  // Repositionnements du fichier (av_seek_frame) depuis l'ouverture : chacun coûte des lectures,
  // des allers-retours sur un partage réseau.
  std::uint32_t file_seeks() const;
  // Octets lus du fichier depuis l'ouverture, pistes sautées comprises : ce que la lecture coûte au disque.
  std::int64_t bytes_read() const;

 private:
  struct State;
  explicit Demuxer(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

}  // namespace kirari::media
