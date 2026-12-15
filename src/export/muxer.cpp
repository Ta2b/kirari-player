// Mux d'un export (muxer.h) : la vidéo encodée, puis les pistes copiées de la source (audio, sous-titres,
// polices jointes), ses chapitres et ses métadonnées, dans un fichier partiel renommé à la fin.
#include "export/muxer.h"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

extern "C" {
#include <libavutil/common.h>
#include <libavutil/dict.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
}

#include "av/input_whitelist.h"
#include "av/read_retry.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "export/partial_file.h"

namespace kirari::exporter {
namespace {

// --- Temps, chemins et étiquettes ---

// Les paquets copiés passent jusqu'à 0,5 s devant la vidéo : le mux les entrelace sans attendre.
constexpr std::int64_t kCopyLeadUs = 500'000;

std::string file_url(const std::filesystem::path& path) {
  std::error_code error;
  const auto absolute = std::filesystem::absolute(path, error);
  return "file:" + core::to_utf8(error ? path : absolute);
}

std::int64_t to_us(std::int64_t ts, AVRational time_base) {
  return av_rescale_q(ts, time_base, kMicroseconds);
}

const char* tag(const AVDictionary* metadata, const char* key) {
  const AVDictionaryEntry* entry = av_dict_get(metadata, key, nullptr, 0);
  return entry != nullptr ? entry->value : nullptr;
}

// --- Ce que le conteneur porte ---

// Une pièce jointe que le MKV sait écrire : un nom, et un type MIME donné, déductible du codec ou
// de l'extension d'une police. Le type manquant est posé sur la sortie.
bool attachment_ready(const AVStream& in, AVDictionary** out_metadata) {
  const char* filename = tag(in.metadata, "filename");
  if (filename == nullptr) return false;
  if (tag(in.metadata, "mimetype") != nullptr) return true;
  const AVCodecDescriptor* descriptor = avcodec_descriptor_get(in.codecpar->codec_id);
  if (descriptor != nullptr && descriptor->mime_types != nullptr) return true;
  const std::string_view name(filename);
  const char* mime = nullptr;
  if (name.ends_with(".ttf") || name.ends_with(".TTF") || name.ends_with(".ttc") || name.ends_with(".TTC")) {
    mime = "application/x-truetype-font";
  } else if (name.ends_with(".otf") || name.ends_with(".OTF")) {
    mime = "application/vnd.ms-opentype";
  }
  if (mime == nullptr) return false;
  av_dict_set(out_metadata, "mimetype", mime, 0);
  return true;
}

// Une piste copiée que le conteneur porte sans refus à l'en-tête. avformat_query_codec accepte
// presque tout en MP4 et en MOV, mais movenc refuse FLAC et Opus hors MP4, TrueHD partout
// (« expérimental »), le MP3 sous 16 kHz en MP4 ; en sous-titres, il ne porte que mov_text.
bool carried(Container container, const AVCodecParameters& par, const AVOutputFormat& format) {
  if (avformat_query_codec(&format, par.codec_id, FF_COMPLIANCE_NORMAL) != 1) return false;
  if (container == Container::Matroska) return true;
  switch (par.codec_id) {
    case AV_CODEC_ID_AAC:
    case AV_CODEC_ID_AC3:
    case AV_CODEC_ID_EAC3:
    case AV_CODEC_ID_ALAC:
    case AV_CODEC_ID_MOV_TEXT:
      return true;
    case AV_CODEC_ID_MP3:
      return container == Container::Mov || par.sample_rate >= 16'000;
    case AV_CODEC_ID_FLAC:
    case AV_CODEC_ID_OPUS:
    case AV_CODEC_ID_DTS:
      return container == Container::Mp4;
    case AV_CODEC_ID_PCM_S16LE:
    case AV_CODEC_ID_PCM_S16BE:
    case AV_CODEC_ID_PCM_S24LE:
    case AV_CODEC_ID_PCM_S24BE:
      return container == Container::Mov;
    default:
      return false;
  }
}

// --- Chapitres ---

std::expected<void, Refusal> copy_chapters(const AVFormatContext& in, AVFormatContext& out) {
  if (in.nb_chapters == 0) return {};
  out.chapters = static_cast<AVChapter**>(av_calloc(in.nb_chapters, sizeof(AVChapter*)));
  if (out.chapters == nullptr) return refuse(RefusalCode::EncodeFailed, "mux : chapitres");
  for (unsigned i = 0; i < in.nb_chapters; ++i) {
    const AVChapter& from = *in.chapters[i];
    auto* to = static_cast<AVChapter*>(av_mallocz(sizeof(AVChapter)));
    if (to == nullptr) return refuse(RefusalCode::EncodeFailed, "mux : chapitre");
    to->id = from.id;
    to->time_base = from.time_base;
    to->start = from.start;
    to->end = from.end;
    av_dict_copy(&to->metadata, from.metadata, 0);
    out.chapters[out.nb_chapters++] = to;
  }
  return {};
}

}  // namespace

// --- Ouverture et fermeture ---

std::expected<Muxer, Refusal> Muxer::open(const std::filesystem::path& source,
                                          const std::filesystem::path& output, int video_stream,
                                          CopyChoice choice) {
  Muxer m;
  m.choice_ = choice;
  m.output_path_ = output;
  // Le fichier est écrit à côté, puis renommé : annuler ou échouer laisse intact un fichier qui
  // porterait déjà ce nom. Le format est donné par son nom, non par l'extension.
  m.partial_path_ = partial_path_for(output);
  const std::optional<Container> container = container_of(output);
  if (!container)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{} : ni .mkv, ni .mp4, ni .mov", core::to_utf8(output)));
  m.container_ = *container;
  AVFormatContext* input = nullptr;
  const std::string source_text = core::to_utf8(source);
  AVDictionary* input_options = nullptr;
  av_dict_set(&input_options, "protocol_whitelist", "file", 0);
  av_dict_set(&input_options, "format_whitelist", av::kAllowedDemuxers, 0);
  av_dict_set(&input_options, "codec_whitelist", av::kAllowedDecoders, 0);
  const int opened = avformat_open_input(&input, file_url(source).c_str(), nullptr, &input_options);
  av_dict_free(&input_options);
  if (opened < 0) return refuse_av(RefusalCode::MediaUnreadable, source_text, opened);
  m.input_.reset(input);
  if (const int err = avformat_find_stream_info(input, nullptr); err < 0)
    return refuse_av(RefusalCode::MediaUnreadable, std::format("{} : flux", source_text), err);
  const bool chosen = video_stream >= 0 && std::cmp_less(video_stream, input->nb_streams) &&
                      input->streams[video_stream]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO;
  m.source_video_ =
      chosen ? video_stream : av_find_best_stream(input, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (input->start_time != AV_NOPTS_VALUE)
    m.start_us_ = av_rescale_q(input->start_time, AV_TIME_BASE_Q, kMicroseconds);
  const std::string output_text = file_url(m.partial_path_);
  const std::string format(format_name(m.container_));
  if (const int err =
          avformat_alloc_output_context2(&m.output_, nullptr, format.c_str(), output_text.c_str());
      err < 0)
    return refuse_av(RefusalCode::FileUnwritable, output_text, err);
  m.pending_.reset(av_packet_alloc());
  if (!m.pending_) return refuse(RefusalCode::EncodeFailed, "mux : mémoire");
  return m;
}

Muxer::Muxer(Muxer&& other) noexcept
    : output_path_(std::move(other.output_path_)),
      partial_path_(std::move(other.partial_path_)),
      copy_error_(std::move(other.copy_error_)),
      container_(other.container_),
      input_(std::move(other.input_)),
      output_(std::exchange(other.output_, nullptr)),
      map_(std::move(other.map_)),
      source_video_(other.source_video_),
      choice_(other.choice_),
      encoder_time_base_(other.encoder_time_base_),
      start_us_(other.start_us_),
      pending_(std::move(other.pending_)),
      pending_us_(other.pending_us_),
      written_(other.written_),
      last_dts_(other.last_dts_),
      copies_done_(other.copies_done_),
      opened_(std::exchange(other.opened_, false)),
      finished_(other.finished_),
      fault_(other.fault_),
      copies_read_(other.copies_read_) {}

Muxer::~Muxer() {
  if (opened_ && !finished_) {
    abandon();
    return;
  }
  close_output();
}

int Muxer::close_output() {
  if (output_ == nullptr) return 0;
  int err = 0;
  if (output_->pb != nullptr && (output_->oformat->flags & AVFMT_NOFILE) == 0)
    err = avio_closep(&output_->pb);
  avformat_free_context(output_);
  output_ = nullptr;
  return err;
}

void Muxer::abandon() {
  close_output();
  if (opened_) {
    std::error_code ignored;
    std::filesystem::remove(partial_path_, ignored);
    opened_ = false;
  }
}

AVRational Muxer::source_aspect() const {
  if (source_video_ < 0) return {0, 1};
  const AVStream& video = *input_->streams[source_video_];
  return video.sample_aspect_ratio.num > 0 ? video.sample_aspect_ratio : video.codecpar->sample_aspect_ratio;
}

ColorInfo Muxer::source_color() const {
  return source_video_ < 0 ? ColorInfo{} : color_of(*input_->streams[source_video_]->codecpar);
}

std::int64_t Muxer::bytes() const {
  return output_ != nullptr && output_->pb != nullptr ? avio_tell(output_->pb) : written_;
}

// --- En-tête et pistes ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<void, Refusal> Muxer::begin(const AVCodecContext& encoder) {
  const auto log = log_channel("export");
  encoder_time_base_ = encoder.time_base;
  const AVFormatContext& in = *input_;
  AVFormatContext& out = *output_;
  const std::string_view container = label(container_);
  if (avformat_query_codec(out.oformat, encoder.codec_id, FF_COMPLIANCE_NORMAL) != 1) {
    return refuse(RefusalCode::EncodeFailed, std::format("le {} ne porte pas {} : choisissez .mkv", container,
                                                         avcodec_get_name(encoder.codec_id)));
  }
  av_dict_copy(&out.metadata, in.metadata, 0);

  // La vidéo encodée d'abord : les lecteurs prennent la première piste vidéo.
  AVStream* video = avformat_new_stream(&out, nullptr);
  if (video == nullptr) return refuse(RefusalCode::EncodeFailed, "mux : piste vidéo");
  if (const int err = avcodec_parameters_from_context(video->codecpar, &encoder); err < 0)
    return refuse_av(RefusalCode::EncodeFailed, "mux : paramètres vidéo", err);
  video->time_base = encoder.time_base;
  video->avg_frame_rate = encoder.framerate;
  video->sample_aspect_ratio = encoder.sample_aspect_ratio;
  video->disposition = AV_DISPOSITION_DEFAULT;
  // hvc1 : les paramètres de flux dans l'en-tête (AV_CODEC_FLAG_GLOBAL_HEADER), ce qu'Apple lit.
  if (container_ != Container::Matroska && encoder.codec_id == AV_CODEC_ID_HEVC)
    video->codecpar->codec_tag = MKTAG('h', 'v', 'c', '1');
  if (source_video_ >= 0) {
    for (const char* key : {"language", "title"}) {
      if (const char* value = tag(in.streams[source_video_]->metadata, key))
        av_dict_set(&video->metadata, key, value, 0);
    }
  }

  // Les autres pistes de la source, copiées, si le conteneur sait les porter.
  map_.assign(in.nb_streams, -1);
  for (unsigned i = 0; i < in.nb_streams; ++i) {
    AVStream& st = *in.streams[i];
    const AVMediaType type = st.codecpar->codec_type;
    const bool media = type == AVMEDIA_TYPE_AUDIO || type == AVMEDIA_TYPE_SUBTITLE;
    AVDictionary* extra = nullptr;
    bool keep = false;
    if (media) {
      keep = carried(container_, *st.codecpar, *out.oformat);
      if (!keep)
        log->warn("piste {} ({}) non copiée : le {} ne la porte pas", i,
                  avcodec_get_name(st.codecpar->codec_id), container);
    } else if (type == AVMEDIA_TYPE_ATTACHMENT) {
      keep = carries_attachments(container_) && attachment_ready(st, &extra);
      if (!keep && carries_attachments(container_))
        log->warn("pièce jointe {} non copiée : ni nom ni type", i);
      if (!keep && !carries_attachments(container_))
        log->warn("pièce jointe {} non copiée : le {} n'en porte pas", i, container);
    }
    if (!keep) {
      av_dict_free(&extra);
      st.discard = AVDISCARD_ALL;
      continue;
    }
    AVStream* copy = avformat_new_stream(&out, nullptr);
    if (copy == nullptr) {
      av_dict_free(&extra);
      return refuse(RefusalCode::EncodeFailed, "mux : piste copiée");
    }
    if (const int err = avcodec_parameters_copy(copy->codecpar, st.codecpar); err < 0) {
      av_dict_free(&extra);
      return refuse_av(RefusalCode::EncodeFailed, "mux : paramètres copiés", err);
    }
    copy->codecpar->codec_tag = 0;
    copy->time_base = st.time_base;
    copy->disposition = st.disposition;
    const int chosen = type == AVMEDIA_TYPE_AUDIO      ? choice_.audio
                       : type == AVMEDIA_TYPE_SUBTITLE ? choice_.subtitle
                                                       : -1;
    const bool decided = chosen >= 0 || (type == AVMEDIA_TYPE_SUBTITLE && choice_.subtitles_off);
    if (decided) {
      copy->disposition &= ~AV_DISPOSITION_DEFAULT;
      if (std::cmp_equal(chosen, i)) copy->disposition |= AV_DISPOSITION_DEFAULT;
    }
    av_dict_copy(&copy->metadata, st.metadata, 0);
    av_dict_copy(&copy->metadata, extra, 0);
    av_dict_free(&extra);
    map_[i] = copy->index;
  }

  // Les chapitres, comme ffmpeg -map_chapters les copie.
  if (auto ok = copy_chapters(in, out); !ok) return ok;

  if ((out.oformat->flags & AVFMT_NOFILE) == 0) {
    purge_stale_partials(output_path_.parent_path());
    // Réservation exclusive : si deux exports touchent la même destination, aucun n'ouvre le
    // temporaire de l'autre. Le mux MP4 doit pouvoir rouvrir le sien pour déplacer l'index.
    std::ofstream claim(partial_path_, std::ios::binary | std::ios::out | std::ios::noreplace);
    if (!claim) return refuse(RefusalCode::FileUnwritable, core::to_utf8(partial_path_));
    opened_ = true;
    claim.close();
    if (!claim) return refuse(RefusalCode::FileUnwritable, core::to_utf8(partial_path_));
    if (const int err = avio_open(&out.pb, out.url, AVIO_FLAG_WRITE); err < 0)
      return refuse_av(RefusalCode::FileUnwritable, core::to_utf8(partial_path_), err);
  }
  AVDictionary* options = nullptr;
  if (const int timescale = video_timescale(encoder.framerate.num, encoder.framerate.den);
      container_ != Container::Matroska && timescale > 0) {
    av_dict_set_int(&options, "video_track_timescale", timescale, 0);
  }
  // P3.93 : l'index (moov) en tête du MP4 et du MOV, pour une lecture en flux dès le début.
  if (container_ != Container::Matroska) av_dict_set(&options, "movflags", "+faststart", 0);
  const int header = avformat_write_header(&out, &options);
  av_dict_free(&options);
  if (header < 0) return refuse_av(RefusalCode::EncodeFailed, "mux : en-tête", header);
  // Aucune piste à copier : read_copy lirait tout le fichier source pour rien.
  if (std::ranges::all_of(map_, [](int index) { return index < 0; })) {
    copies_done_ = true;
    return {};
  }
  return read_copy({});
}

// --- Paquets ---

int Muxer::read_source() {
  if (fault_.count > 0 && copies_read_ >= fault_.after_packets) {
    --fault_.count;
    if (!fault_.sticky_eof || input_->pb == nullptr) return fault_.error;
    input_->pb->error = fault_.error;
    input_->pb->eof_reached = 1;
    return AVERROR_EOF;
  }
  const int err = av_read_frame(input_.get(), pending_.get());
  if (err >= 0) ++copies_read_;
  return err;
}

// Vrai : la lecture se retente, comme celle de la vidéo (av/read_retry.h). Une panne passagère (partage
// réseau, disque USB qui se réveille) n'arrête plus l'audio et les sous-titres pour le reste de l'export.
// Faux : les copies s'arrêtent là, dites par copy_error() sauf sur un arrêt demandé ; la vidéo encodée reste.
bool Muxer::retry_copy(int err, av::ReadRetry& retry, const std::stop_token& stop) {
  if (av::ReadRetry::heals(err) && retry.may_retry(err)) {
    if (retry.attempts(err) == 0)
      log_channel("export")->warn("lecture des pistes copiées : {}, nouvel essai", av_error_text(err));
    if (!retry.wait(err, [&stop] { return stop.stop_requested(); })) return false;
    // Une erreur de l'AVIOContext reste collée : sans l'effacer, chaque essai la rendrait.
    if (err != AVERROR_INVALIDDATA && input_->pb != nullptr) {
      input_->pb->error = 0;
      input_->pb->eof_reached = 0;
    }
    return true;
  }
  copy_error_ = av_error_text(err);
  log_channel("export")->warn("lecture des pistes copiées arrêtée : {}", copy_error_);
  return false;
}

std::expected<void, Refusal> Muxer::read_copy(const std::stop_token& stop) {
  av::ReadRetry retry(fault_.io_budget_ms > 0 ? fault_.io_budget_ms : av::kIoRetryBudgetMs);
  while (true) {
    int err = read_source();
    // Une erreur d'E/S pose aussi eof_reached : MP4, AVI ou MPEG-TS rendent alors AVERROR_EOF. L'erreur
    // collée à l'AVIOContext dit la vraie cause (A14-01, comme le démultiplexeur de la lecture).
    if (err == AVERROR_EOF && input_->pb != nullptr && input_->pb->error < 0 &&
        input_->pb->error != AVERROR_EOF)
      err = input_->pb->error;
    if (err == AVERROR_EOF) {
      copies_done_ = true;
      return {};
    }
    if (err < 0) {
      if (retry_copy(err, retry, stop)) continue;
      copies_done_ = true;
      return {};
    }
    const int index = pending_->stream_index;
    if (index < 0 || static_cast<std::size_t>(index) >= map_.size() ||
        map_[static_cast<std::size_t>(index)] < 0) {
      av_packet_unref(pending_.get());
      continue;
    }
    const AVRational time_base = input_->streams[index]->time_base;
    const std::int64_t ts = pending_->dts != AV_NOPTS_VALUE ? pending_->dts : pending_->pts;
    if (ts != AV_NOPTS_VALUE) pending_us_ = to_us(ts, time_base);  // sinon : avec le précédent
    return {};
  }
}

std::expected<void, Refusal> Muxer::write_copies(std::int64_t until_us, const std::stop_token& stop) {
  while (!copies_done_ && pending_us_ <= until_us) {
    const auto index = static_cast<std::size_t>(pending_->stream_index);
    AVStream* to = output_->streams[map_[index]];
    av_packet_rescale_ts(pending_.get(), input_->streams[index]->time_base, to->time_base);
    if (choice_.audio_delay_us != 0 && to->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
      const std::int64_t shift = av_rescale_q(choice_.audio_delay_us, kMicroseconds, to->time_base);
      if (pending_->pts != AV_NOPTS_VALUE)
        pending_->pts = std::max<std::int64_t>(AV_NOPTS_VALUE + 1, av_sat_add64(pending_->pts, shift));
      if (pending_->dts != AV_NOPTS_VALUE)
        pending_->dts = std::max<std::int64_t>(AV_NOPTS_VALUE + 1, av_sat_add64(pending_->dts, shift));
    }
    pending_->stream_index = to->index;
    pending_->pos = -1;
    if (const int err = av_interleaved_write_frame(output_, pending_.get()); err < 0)
      return refuse_av(RefusalCode::EncodeFailed, "mux : paquet copié", err);
    if (auto next = read_copy(stop); !next) return next;
  }
  return {};
}

std::expected<void, Refusal> Muxer::write_video(AVPacket& packet, const std::stop_token& stop) {
  const std::int64_t ts = packet.dts != AV_NOPTS_VALUE ? packet.dts : packet.pts;
  if (ts != AV_NOPTS_VALUE) {
    if (auto copied = write_copies(av_sat_add64(to_us(ts, encoder_time_base_), kCopyLeadUs), stop); !copied)
      return copied;
  }
  AVStream* video = output_->streams[0];
  av_packet_rescale_ts(&packet, encoder_time_base_, video->time_base);
  packet.stream_index = video->index;
  // Deux instants dans le même pas de la piste : le second passe au pas suivant (MKV tolère
  // l'égalité, MP4 et MOV la refusent).
  if (packet.dts != AV_NOPTS_VALUE) {
    if (packet.dts <= last_dts_) {
      if (container_ != Container::Matroska) {
        if (last_dts_ == std::numeric_limits<std::int64_t>::max())
          return refuse(RefusalCode::EncodeFailed, "mux : plus de pas après le dernier DTS");
        log_channel("export")->debug("dts vidéo {} après {} : décalé d'un pas", packet.dts, last_dts_);
        packet.dts = last_dts_ + 1;
        if (packet.pts != AV_NOPTS_VALUE && packet.pts < packet.dts) packet.pts = packet.dts;
      }
    }
    last_dts_ = std::max(last_dts_, packet.dts);
  }
  if (const int err = av_interleaved_write_frame(output_, &packet); err < 0)
    return refuse_av(RefusalCode::EncodeFailed, "mux : paquet vidéo", err);
  return {};
}

// --- Fin du fichier ---

std::expected<void, Refusal> Muxer::finish(const std::stop_token& stop) {
  if (auto copied = write_copies(std::numeric_limits<std::int64_t>::max(), stop); !copied) return copied;
  if (const int err = av_write_trailer(output_); err < 0)
    return refuse_av(RefusalCode::EncodeFailed, "mux : fin du fichier", err);
  written_ = bytes();
  if (const int err = close_output(); err < 0) {  // le dernier vidage du tampon a échoué : fichier tronqué
    abandon();
    return refuse_av(RefusalCode::FileUnwritable, core::to_utf8(output_path_), err);
  }
  // Le fichier est complet : il prend la place de l'ancien, d'un seul geste.
  std::error_code moved;
  std::filesystem::rename(partial_path_, output_path_, moved);
  if (moved) {
    abandon();
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{} : {}", core::to_utf8(output_path_), moved.message()));
  }
  finished_ = true;
  opened_ = false;
  return {};
}

}  // namespace kirari::exporter
