// Les threads de la lecture d'un fichier : source (media), gpu (VideoStage), audio et subs,
// reliés entre eux et au thread main (MainInbox), puis arrêtés dans l'ordre inverse.
//
//   source ──images──▶ gpu ──RingFrame──▶ main ──SlotFree──▶ gpu
//      │──paquets audio──▶ audio (horloge maître, sauf quand l'écran mène)
//      └──paquets texte──▶ subs ──SubtitleFrame──▶ main
//
// Le thread gpu vient d'une fabrique : le vrai (Program, backend d'inférence) dans
// player.cpp, une doublure dans les tests.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "app/play/player/ahead_source.h"
#include "app/play/player/bridges.h"
#include "app/play/player/links.h"
#include "app/play/player/wiring.h"
#include "app/play/session/external_subtitles.h"
#include "app/play/session/session.h"
#include "app/play/session/tracks.h"
#include "audio/audio_thread.h"
#include "chain/run/ahead_feed.h"
#include "chain/run/video_stage.h"
#include "core/clock.h"
#include "core/thread.h"
#include "media/demuxer.h"
#include "media/hw_api.h"
#include "media/selection.h"
#include "media/source.h"
#include "media/track.h"
#include "subs/subs_messages.h"
#include "subs/subs_thread.h"

namespace kirari::app::play {

class SubtitleLead;

struct PipelineConfig {
  std::filesystem::path file;
  media::DecoderOptions decoder;
  media::LanguagePriorities languages{.audio = {"jpn", "ja"}, .subtitles = {"fre", "fr", "eng", "en"}};
  bool audio = true;         // false : piste audio ignorée, horloge hôte
  std::string audio_device;  // appareil de sortie choisi (audio/devices.h) ; vide : celui du système
  // Le délai mémorisé de la sortie du système, repris si l'appareil choisi disparaît (audio::PlayerConfig).
  std::optional<std::int64_t> audio_fallback_delay_us;
  // L'horloge audio publiée filtrée par une PLL (audio::PlayerConfig), l'état livré ; faux seulement pour
  // l'essai --no-audio-pll. Vrai par défaut, comme PlayOptions : un appelant direct joue le chemin livré
  // (B16-10).
  bool audio_pll = true;
  bool subtitles = true;  // false : aucune piste de sous-titres
  // Pistes choisies avant une réouverture de la chaîne : elles remplacent le choix par langue si
  // elles existent. subtitle_track : rien = choix par langue ; nullopt dedans = aucune.
  std::optional<int> audio_track;
  std::optional<std::optional<int>> subtitle_track;
  // Les choix à la main des vidéos d'avant (B29-11) : par langue, sous les pistes d'une réouverture.
  ManualTracks manual;
  // libass rend sur 4 threads : les sous-titres animés (karaoké) suivent ×4 sans retard.
  subs::RendererOptions subs{.render_threads = 4};
  // La réserve (chain/run/span_reserve.h, --reserve-frames) : un second décodage du fichier pour l'étage gpu.
  bool ahead = false;
};

// Ce que reçoit la fabrique du thread gpu.
struct VideoStageInit {
  const media::TrackInfo* track = nullptr;  // la piste vidéo choisie
  RingSink* ring = nullptr;                 // boîte de main
  std::function<void()> credit;             // rend une place au thread source
  ThreadReport report;                      // refus et arrêt du thread
  const MasterClock* clock = nullptr;       // horloge maître de la lecture ; vit plus longtemps que le thread
  AheadFeed* ahead = nullptr;               // le second décodage de la réserve ; nul : sans réserve
};
using VideoStageFactory = std::function<std::expected<std::unique_ptr<VideoStage>, Refusal>(VideoStageInit)>;

class Pipeline {
 public:
  // Ce qu'open lit du fichier avant d'ouvrir quoi que ce soit : le démuxeur (find_stream_info), le télécinéma
  // mesuré, les sous-titres du dossier et le choix des pistes. Autonome (config copiée) : il se fait hors du
  // thread de la fenêtre, borné, et un partage réseau muet ne la gèle pas (C08-07, C13-05).
  struct SourceRead {
    media::Demuxer demuxer;
    std::vector<ExternalSubtitle> externals;
    media::TrackChoice choice;
  };
  static std::expected<SourceRead, Refusal> read_source(const PipelineConfig& config);
  void open_ahead(const PipelineConfig& config);
  // Ouvre le fichier (ou prend read, déjà lu), choisit les pistes, ouvre le décodeur et lance les threads. Le
  // thread source part en dernier : tout ce qu'il nourrit existe déjà.
  static std::expected<std::unique_ptr<Pipeline>, Refusal> open(
      const PipelineConfig& config, const VideoStageFactory& make_video,
      std::optional<SourceRead> read = std::nullopt);

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  ~Pipeline();  // source d'abord, puis gpu, subs et audio

  MainInbox& inbox() { return inbox_; }
  Stages& stages() { return *stages_; }
  const MasterClock& clock() const { return *clock_; }
  // À chaque tour de main : un Credit pour source si subs a refusé un paquet.
  void pump();

  // Le thread gpu n'a plus d'image en cours (VideoStage::idle) : après StreamEnded, plus aucune
  // RingFrame n'arrivera que celles déjà dans la boîte.
  bool video_idle() const { return video_->idle(); }
  const media::TrackInfo& video_track() const { return video_track_; }
  // Matroska à chapitres liés à d'autres fichiers : ces parties ne sont pas jouées, à annoncer (A14-03).
  bool chapters_flattened() const { return chapters_flattened_; }
  // Ce que la session doit savoir du fichier : durée, taille, sous-titres.
  SessionConfig session_config() const;
  std::vector<std::string> describe() const;  // pistes choisies, pour l'OSD et le journal

  // Pistes qu'on peut choisir pendant la lecture.
  const TrackMenu& tracks() const { return menu_; }
  // Les pistes en cours (rien : aucune), avec leur langue : le choix à la main en retient la forme (B29-11).
  const std::optional<media::TrackInfo>& audio_playing() const { return audio_track_; }
  const std::optional<media::TrackInfo>& subtitles_playing() const { return subtitle_track_; }
  // Change la piste audio : ses paquets valent à partir de l'époque from_epoch, celle du seek que
  // seek() lance (à la position courante) ; audio ouvre ensuite son décodeur. Refus :
  // TrackUnavailable (piste inconnue, pas d'audio), PacketBacklog (boîte audio pleine).
  std::expected<void, Refusal> select_audio(int track, std::uint32_t from_epoch,
                                            const std::function<void()>& seek);
  // Change la piste de sous-titres (rien : aucune). La session relit ensuite la position courante
  // par un seek, pour que subs reçoive les paquets de la nouvelle piste. Refus : TrackUnavailable,
  // SubtitleBacklog.
  std::expected<void, Refusal> select_subtitles(std::optional<int> track);
  // Un fichier de sous-titres glissé sur la fenêtre (P3.85) : ajouté au menu comme piste externe ; rend son
  // index. Refus : TrackUnavailable (sous-titres coupés, trop de pistes externes).
  std::expected<int, Refusal> add_subtitle_file(const std::filesystem::path& file);

 private:
  Pipeline() = default;
  const audio::AudioCodecInfo* audio_codec(int track) const;
  const media::TrackInfo* track_info(int track) const;
  // Le SelectTrack d'une piste du menu : du conteneur, ou un fichier à côté de la vidéo.
  std::expected<subs::SelectTrack, Refusal> subtitle_select(int index) const;
  // Les polices jointes vers subs, et l'annonce de celles qu'écarte le plafond (A17-09).
  void send_fonts(AttachedFonts fonts);
  // Les étapes de open() : choix des pistes, audio, sous-titres.
  static media::TrackChoice choose(const PipelineConfig& config, const media::Demuxer& demuxer,
                                   const std::vector<ExternalSubtitle>& externals);
  void open_audio(const PipelineConfig& config, const media::Demuxer& demuxer, int audio_index,
                  std::vector<media::PacketRoute>& routes);
  std::expected<void, Refusal> open_subtitles(const PipelineConfig& config, const media::Demuxer& demuxer,
                                              std::optional<int> subtitle,
                                              std::vector<ExternalSubtitle> externals, AttachedFonts fonts,
                                              std::vector<media::PacketRoute>& routes);

  // Ordre de déclaration = ordre inverse de destruction : la source s'arrête la première,
  // la boîte de main disparaît la dernière.
  MainInbox inbox_{kMainInboxBounds};
  MainMail mail_{inbox_, nullptr};
  // Les horloges vivent plus longtemps que les threads qui les lisent.
  std::shared_ptr<HostClock> host_clock_ = std::make_shared<HostClock>();
  std::shared_ptr<LeadClock> lead_;  // avec audio : l'audio ou l'horloge hôte, selon l'écran
  // La boîte de la source est déclarée avant l'audio : le thread audio crédite cette boîte depuis
  // release_packet jusqu'à sa propre destruction, donc la boîte lui survit.
  media::SourceInbox source_inbox_{media::kSourceInboxBounds};
  std::unique_ptr<audio::AudioThread> audio_;
  std::unique_ptr<AudioBridge> audio_bridge_;
  std::shared_ptr<subs::SubsInbox> subs_inbox_;
  std::unique_ptr<subs::SubsThread> subs_thread_;
  std::unique_ptr<SubsBridge> subs_bridge_;
  std::unique_ptr<SubtitleLead> subs_lead_;  // avant stages_, qui le suit : détruit après lui
  std::unique_ptr<AheadSource> ahead_;       // lu par l'étage gpu : détruit après lui
  std::unique_ptr<VideoStage> video_;
  std::unique_ptr<ThreadStages> stages_;
  const MasterClock* clock_ = host_clock_.get();
  std::unique_ptr<media::SourceThread> source_;

  media::TrackInfo video_track_;
  std::optional<media::TrackInfo> audio_track_;
  std::optional<media::TrackInfo> subtitle_track_;
  std::int64_t duration_us_ = 0;
  std::vector<ChapterMark> chapters_;
  bool chapters_flattened_ = false;
  std::vector<PlayPart> parts_;  // édition ordonnée jouée dans son ordre (A14-03)
  std::string decoder_api_;
  TrackMenu menu_;
  std::vector<std::pair<int, audio::AudioCodecInfo>> audio_codecs_;  // pistes audio décodables
  std::vector<ExternalSubtitle> external_;  // à côté de la vidéo, au menu après les pistes du conteneur
  std::vector<media::TrackInfo> tracks_;    // audio et sous-titres
};

}  // namespace kirari::app::play
