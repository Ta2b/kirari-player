// The threads that play a file: the contract and the diagram are in pipeline.h; here, reading the file,
// choosing the tracks, opening audio and subtitles, and their changes during playback.
#include "app/play/player/pipeline.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <optional>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>

extern "C" {
#include <libavcodec/codec_par.h>
#include <libavutil/pixdesc.h>
}

#include "app/play/i18n/i18n.h"
#include "app/play/session/subtitle_fonts.h"
#include "app/play/session/subtitle_lead.h"
#include "app/play/ui/visible_error.h"
#include "audio/output.h"
#include "core/log.h"
#include "core/pacing.h"
#include "core/text.h"
#include "core/utf8_path.h"
#include "media/demuxer.h"
#include "media/selection.h"
#include "media/telecine.h"
#include "media/video_decoder.h"

namespace kirari::app::play {

// --- Tracks, subtitles and audio output ---

namespace {

// Audio packets in flight for a TrueHD, MLP or DTS file: about 2 s of TrueHD, 15 s of DTS.
constexpr std::size_t kHighRatePackets = 1536;

// kind: already translated, so that the i18n test sees each literal.
// "flac · jpn · "Stereo"": the codec, then what the container says of the track.
std::string track_text(const media::TrackInfo& track) {
  std::string text = track.codec;
  if (!track.language.empty()) text += std::format(" · {}", track.language);
  if (!track.title.empty()) text += std::format(" · \"{}\"", track.title);
  return text;
}

// A subtitle choice kept from another opening (reopening, previous episode, file dropped from elsewhere):
// only taken if it exists here. An external index may no longer designate any file found next to the video:
// it is forgotten, never dereferenced. nullopt (none) always exists.
bool subtitle_exists(std::optional<int> wanted, const media::Demuxer& demuxer, std::size_t externals) {
  if (!wanted) return true;
  if (*wanted >= kExternalSubtitleBase) {
    if (static_cast<std::size_t>(*wanted - kExternalSubtitleBase) < externals) return true;
    const auto log = log_channel("subs");
    log->info("external subtitles {} missing from this opening: forgotten", *wanted);
    return false;
  }
  const media::TrackInfo* track = demuxer.track(*wanted);
  return track != nullptr && track->kind == media::TrackKind::Subtitle;
}

// The reason a chosen track does not read, for the OSD; an external index has no track.
// An external file that carries its own look, by its extension like external_subtitles.cpp.
bool styled_file(const std::filesystem::path& file) {
  const std::string extension = core::ascii_lower(core::to_utf8(file.extension()));
  return extension == ".ass" || extension == ".ssa";
}

void report_unreadable(const media::Demuxer& demuxer, int index, MainMail& mail) {
  const media::TrackInfo* track = demuxer.track(index);
  if (track == nullptr) return;
  if (auto refused = subtitle_track(*track, 0); !refused) mail.report("subs", refused.error(), false);
}

// An image subtitle track (PGS, VobSub) wanted and nothing in its place: said on screen, instead of playing
// without subtitles and without a word.
void note_image_subtitles(const media::Demuxer& demuxer, MainMail& mail) {
  std::string codecs;
  for (const media::TrackInfo& track : demuxer.tracks()) {
    if (track.kind != media::TrackKind::Subtitle || !media::subtitle_image(track.codec)) continue;
    if (codecs.find(track.codec) == std::string::npos) codecs += (codecs.empty() ? "" : ", ") + track.codec;
  }
  mail.report("subs",
              Refusal{.code = RefusalCode::TrackUnavailable,
                      .detail = std::format("image subtitles ({}) not supported", codecs),
                      .recoverable = true,
                      .key = std::string(kImageSubtitlesKey)},
              false);
}

// The audio track the languages wanted has no decoder and another one plays: said, or the wrong language
// would pass for a fault of the settings.
void note_replaced_audio(const media::TrackInfo& wanted, MainMail& mail) {
  mail.report(
      "audio",
      Refusal{.code = RefusalCode::AudioCodecUnavailable,
              .detail = std::format("track {} ({}) left out of the choice", wanted.index, wanted.codec),
              .recoverable = true,
              .key = std::string(kAudioReplacedKey)},
      false);
}

// A subtitle track the player can read. An image track (PGS) that nothing reads does not prevent the file
// next to it.
bool readable_subtitles(const media::Demuxer& demuxer) {
  return std::ranges::any_of(demuxer.tracks(), [](const media::TrackInfo& t) {
    return t.kind == media::TrackKind::Subtitle && media::subtitle_readable(t.codec);
  });
}

// A mov_text (MP4) track arrives with its length at the head, which the bridge removes.
void mark_mov_text(const media::Demuxer& demuxer, int index, SubsBridge& bridge, std::vector<int>& mov_text) {
  if (const media::TrackInfo* track = demuxer.track(index); track && track->codec == "mov_text") {
    bridge.mov_text(index);
    mov_text.push_back(index);
  }
}

// The track SubtitleLead reads again: a container track, not an external file.
std::optional<int> container_track(std::optional<int> track) {
  if (track && *track >= kExternalSubtitleBase) return std::nullopt;
  return track;
}

// The audio drift correction covers any speed adjustment, with margin.
static_assert(audio::limits::kMaxSpeedChangeCovered == core::pacing::kMaxSpeedChange);

// The wanted subtitle languages, presets first: the order of the external files.
std::vector<std::string> wanted_subtitles(const media::LanguagePriorities& languages) {
  std::vector<std::string> wanted;
  for (const media::LanguagePreset& preset : languages.presets)
    if (!preset.subtitles.empty()) wanted.push_back(preset.subtitles);
  wanted.insert(wanted.end(), languages.subtitles.begin(), languages.subtitles.end());
  return wanted;
}

}  // namespace

// The output takes the device's format when it is known, and libswresample does the only conversion of each
// track to it: a 5.1 track chosen after a 2.0 one keeps its channels on a 5.1 amplifier, a 44.1 kHz track is
// not resampled twice. The queue reads the channels itself (audio::queue_channels), at each opening: never
// the track's, which would hold for all those chosen afterwards. Without a known rate, the track's.
audio::OutputRequest output_request(const media::TrackInfo& track, const std::string& name,
                                    const std::optional<audio::AudioDevice>& device) {
  const auto in_limits = [](int rate) {
    return rate >= audio::limits::kMinSampleRate && rate <= audio::limits::kMaxSampleRate;
  };
  const int rate = device && in_limits(device->sample_rate) ? device->sample_rate
                   : in_limits(track.sample_rate)           ? track.sample_rate
                                                            : 0;
  return {.sample_rate = rate, .device = name};
}

// --- Opening ---

std::expected<Pipeline::SourceRead, Refusal> Pipeline::read_source(const PipelineConfig& config) {
  auto demuxer = media::Demuxer::open(config.file);
  if (!demuxer) return std::unexpected(std::move(demuxer.error()));
  // Subtitles next to the video compete with the container's, at their language read from the name ("Episode
  // 01.fr.ass").
  std::vector<ExternalSubtitle> externals =
      config.subtitles ? find_external_subtitles(config.file, wanted_subtitles(config.languages))
                       : std::vector<ExternalSubtitle>{};
  media::TrackChoice choice = choose(config, *demuxer, externals);
  if (!choice.video) {
    return std::unexpected(Refusal{RefusalCode::TrackUnavailable,
                                   std::format("{}: no video track", core::to_utf8(config.file))});
  }
  if (config.resized) demuxer->set_resized(*choice.video, *config.resized);
  if (config.probed && config.probed->index == *choice.video && !config.resized)
    media::settle_fields_as(*demuxer, *config.probed);
  else
    media::settle_fields(*demuxer, *choice.video);
  return SourceRead{.demuxer = std::move(*demuxer), .externals = std::move(externals), .choice = choice};
}

std::expected<std::unique_ptr<Pipeline>, Refusal> Pipeline::open(const PipelineConfig& config,
                                                                 const VideoStageFactory& make_video,
                                                                 std::optional<SourceRead> read) {
  if (!read) {
    auto fresh = read_source(config);
    if (!fresh) return std::unexpected(std::move(fresh.error()));
    read.emplace(std::move(*fresh));
  }
  std::unique_ptr<Pipeline> p(new Pipeline());
  media::Demuxer* demuxer = &read->demuxer;
  std::vector<ExternalSubtitle>& externals = read->externals;
  const media::TrackChoice& choice = read->choice;
  // read_source refuses a file without video; a read coming from elsewhere is checked here too.
  if (!choice.video) {
    return std::unexpected(Refusal{RefusalCode::TrackUnavailable,
                                   std::format("{}: no video track", core::to_utf8(config.file))});
  }
  p->file_ = config.file;
  p->video_track_ = *demuxer->track(*choice.video);
  p->duration_us_ = demuxer->duration_us();
  p->played_duration_us_ = demuxer->played_duration_us();
  for (const media::Chapter& chapter : demuxer->chapters())
    p->chapters_.push_back({.start_us = chapter.start_us, .title = chapter.title});
  std::ranges::sort(p->chapters_, {}, &ChapterMark::start_us);
  read_chapter_kinds(p->chapters_);
  // An ordered edition is played in its order; only the chapters linked to other files are missing.
  const media::ChapterLayout layout = demuxer->chapter_layout();
  p->chapters_flattened_ = layout.linked;
  for (const media::ChapterPart& part : layout.parts)
    p->parts_.push_back({.start_us = part.start_us, .end_us = part.end_us});
  AttachedFonts fonts = attached_fonts(demuxer->tracks());
  std::vector<media::PacketRoute> routes;

  // All readable audio and subtitle tracks are routed: the playback bar switches between them during playback
  // (the bridges only keep the chosen track).
  if (config.audio && choice.audio) {
    p->open_audio(config, *demuxer, *choice.audio, routes);
    const std::optional<int> wanted = choose(config, *demuxer, externals, true).audio;
    if (p->audio_ && wanted && wanted != choice.audio && !media::audio_readable(*demuxer->track(*wanted)))
      note_replaced_audio(*demuxer->track(*wanted), p->mail_);
  }

  p->file_tracks_.assign(demuxer->tracks().begin(), demuxer->tracks().end());
  for (const media::TrackInfo& track : p->file_tracks_) {
    if (track.kind == media::TrackKind::Audio || track.kind == media::TrackKind::Subtitle)
      p->tracks_.push_back(track);
  }

  if (config.subtitles) {
    if (auto opened = p->open_subtitles(config, *demuxer, choice.subtitle, std::move(externals),
                                        std::move(fonts), routes);
        !opened)
      return std::unexpected(std::move(opened.error()));
  }

  if (config.start_byte) {
    if (auto placed = demuxer->seek_byte(*config.start_byte); !placed)
      return std::unexpected(std::move(placed.error()));
  }
  auto media = media::open_source(std::move(*demuxer), *choice.video, config.decoder);
  if (!media) return std::unexpected(std::move(media.error()));
  p->decoder_api_ = media->decoder.api();

  auto video = make_video(
      VideoStageInit{.track = &p->video_track_,
                     .ring = &p->mail_,
                     .credit = [inbox = &p->source_inbox_] { std::ignore = inbox->try_push(Credit{}); },
                     .report = p->mail_.reporter("gpu"),
                     .clock = p->clock_});
  if (!video) return std::unexpected(std::move(video.error()));
  p->video_ = std::move(*video);
  p->mail_.attach_video(p->video_.get());
  p->stages_ = std::make_unique<ThreadStages>(StageLinks{.source = &p->source_inbox_,
                                                         .mail = &p->mail_,
                                                         .video = p->video_.get(),
                                                         .audio = p->audio_.get(),
                                                         .audio_bridge = p->audio_bridge_.get(),
                                                         .subs = p->subs_inbox_,
                                                         .host_clock = p->host_clock_,
                                                         .lead = p->lead_.get(),
                                                         .subs_lead = p->subs_lead_.get()});

  // Before the source runs: the first block pushed places the clock, and a delay that comes after it would
  // make the picture jump.
  if (config.audio_delay_us != 0)
    p->stages_->audio(cmd::SetAudioDelay{.delay_us = config.audio_delay_us, .opening = true});

  auto source = media::SourceThread::start(std::move(*media),
                                           media::SourceLinks{.frames = &p->video_->frames(),
                                                              .listener = &p->mail_,
                                                              .packets = std::move(routes),
                                                              .measure_all = config.measure_all,
                                                              .from_seek = config.from_seek,
                                                              .mid_file = config.start_byte.has_value()},
                                           p->source_inbox_);
  if (!source) return std::unexpected(std::move(source.error()));
  p->source_ = std::move(*source);
  return p;
}

// The chosen tracks: by language, among the container's and the external files, or those from before a
// reopening if they still exist.
media::TrackChoice Pipeline::choose(const PipelineConfig& config, const media::Demuxer& demuxer,
                                    const std::vector<ExternalSubtitle>& externals, bool every_codec) {
  std::vector<media::TrackInfo> candidates(demuxer.tracks().begin(), demuxer.tracks().end());
  if (every_codec) {
    for (media::TrackInfo& track : candidates) {  // what is unknown counts as readable
      if (media::subtitle_image(track.codec)) track.codec.clear();
      if (track.kind == media::TrackKind::Audio) track.parameters.reset();
    }
  }
  const std::size_t inside = candidates.size();
  for (std::size_t k = 0; k < externals.size(); ++k) {
    const std::string extension = core::ascii_lower(core::to_utf8(externals[k].path.extension()));
    candidates.push_back({.index = kExternalSubtitleBase + static_cast<int>(k),
                          .kind = media::TrackKind::Subtitle,
                          .codec = extension == ".srt"   ? "subrip"
                                   : extension == ".vtt" ? "webvtt"
                                                         : "ass",
                          .language = externals[k].language,
                          .title = choice_title(externals[k]),
                          .forced = externals[k].forced});
  }
  media::TrackChoice choice = media::choose_tracks(candidates, config.languages);
  // A choice made by hand kept the whole name (track_like).
  for (std::size_t k = 0; k < externals.size(); ++k)
    candidates[inside + k].title = core::to_utf8(externals[k].path.filename());
  // Several broadcast programs: the choice made by hand finds its match in the picture's first.
  candidates = media::tracks_to_choose(candidates);
  // The choice made by hand on an earlier video goes before the presets, if it has its match here.
  if (config.manual.audio) {
    if (auto alike = matching_track(candidates, media::TrackKind::Audio, *config.manual.audio, choice.audio))
      choice.audio = alike;
  }
  if (config.manual.subtitles) {
    if (!*config.manual.subtitles) {
      choice.subtitle.reset();
    } else if (auto alike = matching_track(candidates, media::TrackKind::Subtitle, **config.manual.subtitles,
                                           choice.subtitle)) {
      choice.subtitle = alike;
    }
  }
  const auto kind_of = [&](int index) {
    const media::TrackInfo* track = demuxer.track(index);
    return track != nullptr ? std::optional(track->kind) : std::nullopt;
  };
  if (config.audio_track && kind_of(*config.audio_track) == media::TrackKind::Audio)
    choice.audio = config.audio_track;
  if (config.subtitle_track && subtitle_exists(*config.subtitle_track, demuxer, externals.size()))
    choice.subtitle = *config.subtitle_track;
  return choice;
}

// Neither with subtitles turned off by hand or left out by a language preset, nor at a reopening of the
// chain, which keeps the choice of the first opening: it was told there.
bool Pipeline::wants_image_subtitles(const PipelineConfig& config, const media::Demuxer& demuxer) const {
  const std::optional<int> wanted = choose(config, demuxer, external_, true).subtitle;
  const media::TrackInfo* track = wanted ? demuxer.track(*wanted) : nullptr;
  return track != nullptr && media::subtitle_image(track->codec);
}

// Audio: decoders of the readable tracks, output, thread and clock. A failure does not close playback: the
// video plays without sound, on the host clock, and says so.
void Pipeline::open_audio(const PipelineConfig& config, const media::Demuxer& demuxer, int audio_index,
                          std::vector<media::PacketRoute>& routes) {
  std::optional<Refusal> audio_failure;
  for (const media::TrackInfo& track : demuxer.tracks()) {
    if (track.kind != media::TrackKind::Audio) continue;
    auto info = audio_codec_info(track);
    if (!info) {
      if (track.index == audio_index) audio_failure = std::move(info.error());
      continue;
    }
    audio_codecs_.emplace_back(track.index, std::move(*info));
    menu_.audio.push_back({.index = track.index, .label = track_label(track)});
  }
  const media::TrackInfo& track = *demuxer.track(audio_index);
  if (!audio_failure && audio_codec(track.index) == nullptr) {
    audio_failure =
        Refusal{RefusalCode::TrackUnavailable, std::format("audio track {} unreadable", track.index)};
  }
  if (!audio_failure) {
    std::optional<audio::AudioDevice> device =
        audio::resolve_device(audio::playback_devices(), config.audio_device);
    // The list does not name the system default: the format SDL gives it rather than the track's.
    if (!device) device = audio::system_default_device();
    audio::OutputRequest request = output_request(track, config.audio_device, device);
    request.night = config.audio_night;
    auto output = audio::AudioOutput::open_sdl(request);
    if (!output) {
      audio_failure = std::move(output.error());
    } else {
      // The bound counts packets. TrueHD/MLP (about 1.3 ms per packet) and DTS (about 10 ms) line up many
      // more per second than AAC or FLAC: 256 packets only cover 0.3 to 2.7 s there, and the source would
      // stay stuck on the file's interleaving. The bound rises if the file carries one.
      const auto high_rate = [](const media::TrackInfo& t) {
        return t.kind == media::TrackKind::Audio &&
               (t.codec == "truehd" || t.codec == "mlp" || t.codec == "dts");
      };
      audio::AudioThreadOptions options{
          .max_packets =
              std::ranges::any_of(demuxer.tracks(), high_rate) ? kHighRatePackets : std::size_t{256},
          .player = {.fallback_delay_us = config.audio_fallback_delay_us},
          .credit = [inbox = &source_inbox_](Credit credit) { std::ignore = inbox->try_push(credit); },
          .refused = [mail = &mail_](const Refusal& refusal) { mail->report("audio", refusal, false); },
          .resumed = [clock = host_clock_] { clock->release(host_now_us()); }};
      auto thread = audio::AudioThread::start(std::move(*output), std::move(options));
      if (!thread) {
        audio_failure = std::move(thread.error());
      } else {
        audio_ = std::move(*thread);
      }
    }
  }
  if (audio_failure) {
    audio_codecs_.clear();
    menu_.audio.clear();
    audio_failure->recoverable = true;
    mail_.report("audio", *audio_failure, false);
  } else {
    audio_->post(audio::AudioTrack{.codec = *audio_codec(track.index)});
    audio_bridge_ = std::make_unique<AudioBridge>(*audio_, track.index);
    lead_ = std::make_shared<LeadClock>(audio_->clock(), host_clock_);
    clock_ = lead_.get();
    mail_.attach_audio(audio_.get());
    for (const auto& [index, codec] : audio_codecs_)
      routes.push_back({.track = index, .sink = audio_bridge_.get()});
    audio_track_ = track;
    menu_.audio_selected = track.index;
  }
}

// Subtitles: menu, external files, subs thread (started even without a track: a file dropped during playback
// is added there), fonts and chosen track.
std::expected<void, Refusal> Pipeline::open_subtitles(
    const PipelineConfig& config, const media::Demuxer& demuxer, std::optional<int> subtitle,
    std::vector<ExternalSubtitle> externals, AttachedFonts fonts, std::vector<media::PacketRoute>& routes) {
  for (const media::TrackInfo& track : demuxer.tracks()) {
    if (track.kind != media::TrackKind::Subtitle || !subtitle_track(track, subs_track_id(track.index)))
      continue;
    menu_.subtitles.push_back({.index = track.index,
                               .label = track_label(track),
                               .styled = track.codec == "ass" || track.codec == "ssa"});
  }
  // The files next to the video: after the container's tracks, chosen automatically only when the container
  // has none and no choice has been made.
  external_ = std::move(externals);
  for (std::size_t k = 0; k < external_.size(); ++k) {
    const int index = kExternalSubtitleBase + static_cast<int>(k);
    menu_.subtitles.push_back(
        {.index = index, .label = external_[k].label, .styled = styled_file(external_[k].path)});
    tracks_.push_back({.index = index,
                       .kind = media::TrackKind::Subtitle,
                       .codec = "external",
                       .language = external_[k].language,
                       .title = core::to_utf8(external_[k].path.filename()),
                       .forced = external_[k].forced});
  }
  const bool cut_by_hand = config.manual.subtitles && !*config.manual.subtitles;
  if (!subtitle && !config.subtitle_track && !cut_by_hand && !external_.empty() &&
      !readable_subtitles(demuxer))
    subtitle = kExternalSubtitleBase;
  if (subtitle && !std::ranges::contains(menu_.subtitles, *subtitle, &TrackEntry::index)) {
    report_unreadable(demuxer, *subtitle, mail_);
    subtitle.reset();
  }
  if (!subtitle && wants_image_subtitles(config, demuxer)) note_image_subtitles(demuxer, mail_);

  // The subtitle thread runs even without a track: a file dropped during playback is added there.
  subs_inbox_ = std::make_shared<subs::SubsInbox>(subs::kSubsInboxBounds);
  auto thread = subs::SubsThread::start(with_subtitle_fonts(config.subs), mail_, subs_inbox_);
  if (!thread) {
    // A missing stage lets the video go on. Without a subtitle thread, playback goes without them, with a
    // notice; the menu offers none, and a dropped file is refused (subs_inbox_ null).
    mail_.report("subs",
                 Refusal{.code = thread.error().code,
                         .detail = std::move(thread.error().detail),
                         .recoverable = true,
                         .key = std::string(kSubtitlesLostKey)},
                 false);
    subs_inbox_.reset();
    menu_.subtitles.clear();
    show_subtitles(std::nullopt);
    return {};
  }
  subs_thread_ = std::move(*thread);
  send_fonts(std::move(fonts));
  std::optional<int> chosen;
  if (subtitle && std::ranges::contains(menu_.subtitles, *subtitle, &TrackEntry::index)) {
    chosen = subtitle;
    if (auto select = subtitle_select(*chosen)) {
      if (!subs_inbox_->try_push(std::move(*select)))  // a lost choice is said
        log_channel("app")->warn("subtitles: track {} choice lost, inbox full", *chosen);
      subtitle_track_ = *track_info(*chosen);
    } else {
      chosen.reset();
    }
  }
  show_subtitles(chosen);
  subs_bridge_ = std::make_unique<SubsBridge>(subs_inbox_, chosen);
  std::vector<int> mov_text;
  bool contained = false;
  for (const TrackEntry& entry : menu_.subtitles) {
    if (entry.index >= kExternalSubtitleBase) continue;
    routes.push_back({.track = entry.index, .sink = subs_bridge_.get()});
    mark_mov_text(demuxer, entry.index, *subs_bridge_, mov_text);
    contained = true;
  }
  // The chosen container track, read again ahead at the seek and for a negative delay.
  if (contained) {
    subs_lead_ = std::make_unique<SubtitleLead>(SubtitleLeadConfig{.file = config.file,
                                                                   .reference = video_track_.index,
                                                                   .mov_text = std::move(mov_text),
                                                                   .inbox = subs_inbox_});
    subs_lead_->select(container_track(chosen));
  }
  return {};
}

Pipeline::~Pipeline() = default;

void Pipeline::send_fonts(AttachedFonts fonts) {
  if (fonts.dropped > 0) {
    mail_.report("subs",
                 {RefusalCode::FieldOutOfRange, std::format("{} fonts dropped: attachments over {} MiB",
                                                            fonts.dropped, kMaxAttachedFontBytes >> 20)},
                 false);
  }
  for (subs::AttachFont& font : fonts.fonts) {
    // The mailbox holds 64 fonts at once: beyond that, the subs thread is given time to take some (a second
    // at most) before one is set aside. try_push only takes the font if it succeeds: it is not copied again
    // at each attempt.
    const std::string name = font.name;
    bool pushed = subs_inbox_->try_push(std::move(font));
    for (int wait = 0; !pushed && wait < 1000; ++wait) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      pushed = subs_inbox_->try_push(std::move(font));  // NOLINT(bugprone-use-after-move) : given back intact
    }
    if (!pushed)
      mail_.report("subs", {RefusalCode::SubtitleBacklog, std::format("font {} dropped", name)}, false);
  }
}

// --- Tracks during playback ---

const audio::AudioCodecInfo* Pipeline::audio_codec(int track) const {
  const auto found = std::ranges::find(audio_codecs_, track, &std::pair<int, audio::AudioCodecInfo>::first);
  return found != audio_codecs_.end() ? &found->second : nullptr;
}

const media::TrackInfo* Pipeline::track_info(int track) const {
  const auto found = std::ranges::find(tracks_, track, &media::TrackInfo::index);
  return found != tracks_.end() ? &*found : nullptr;
}

std::expected<void, Refusal> Pipeline::select_audio(int track, std::uint32_t from_epoch,
                                                    const std::function<void()>& seek) {
  const audio::AudioCodecInfo* codec = audio_codec(track);
  if (codec == nullptr || !audio_bridge_)
    return std::unexpected(
        Refusal{RefusalCode::TrackUnavailable, std::format("audio track {} missing", track)});
  // Order: the packets of epoch from_epoch are from the new track. AudioTrack goes before the seek, which
  // posts the Flush: the audio thread already knows, when the epoch's packets arrive, that they belong to it,
  // and the old decoder only reads its own.
  audio_bridge_->select(track, from_epoch);
  if (!audio_->post(audio::AudioTrack{.codec = *codec, .from_epoch = from_epoch})) {
    // The decoder will not change: the bridge keeps the previous track, like the menu, and nothing is read
    // again.
    audio_bridge_->undo_select();
    return std::unexpected(Refusal{RefusalCode::PacketBacklog, "audio track: audio mailbox full"});
  }
  seek();
  menu_.audio_selected = track;
  if (const media::TrackInfo* info = track_info(track)) audio_track_ = *info;
  return {};
}

std::expected<subs::SelectTrack, Refusal> Pipeline::subtitle_select(int index) const {
  const media::TrackInfo* info = track_info(index);
  if (info == nullptr)
    return std::unexpected(
        Refusal{RefusalCode::TrackUnavailable, std::format("subtitle track {} missing", index)});
  if (index >= kExternalSubtitleBase) {
    const auto k = static_cast<std::size_t>(index - kExternalSubtitleBase);
    if (k >= external_.size())
      return std::unexpected(Refusal{RefusalCode::TrackUnavailable, "external subtitles missing"});
    return subs::SelectTrack{
        .id = subs_track_id(index),
        .source = subs::ExternalFile{.path = external_[k].path, .tags = external_[k].tags}};
  }
  return subtitle_track(*info, subs_track_id(index));
}

std::expected<void, Refusal> Pipeline::select_subtitles(std::optional<int> track) {
  if (!subs_bridge_)
    return std::unexpected(Refusal{RefusalCode::TrackUnavailable, "no readable subtitle track"});
  if (!track) {
    subs_bridge_->select(std::nullopt);
    if (subs_lead_) subs_lead_->select(std::nullopt);
    show_subtitles(std::nullopt);
    subtitle_track_.reset();
    return {};
  }
  const media::TrackInfo* info = track_info(*track);
  if (info == nullptr || !std::ranges::contains(menu_.subtitles, *track, &TrackEntry::index))
    return std::unexpected(
        Refusal{RefusalCode::TrackUnavailable, std::format("subtitle track {} missing", *track)});
  auto select = subtitle_select(*track);
  if (!select) return std::unexpected(std::move(select.error()));
  if (!subs_inbox_->try_push(std::move(*select)))
    return std::unexpected(Refusal{RefusalCode::SubtitleBacklog, "subtitle track: mailbox full"});
  subs_bridge_->select(track);
  if (subs_lead_) subs_lead_->select(container_track(track));
  show_subtitles(track);
  subtitle_track_ = *info;
  return {};
}

void Pipeline::show_subtitles(std::optional<int> index) {
  menu_.subtitle_selected = index;
  menu_.subtitle_file.clear();
  if (!index || *index < kExternalSubtitleBase) return;
  const auto k = static_cast<std::size_t>(*index - kExternalSubtitleBase);
  if (k < external_.size()) menu_.subtitle_file = external_[k].path;
}

namespace {

// One spelling per file, without asking the disk: the video's neighbours are named from its folder, as it was
// given, and a dialog answers a full path.
std::filesystem::path spelled(const std::filesystem::path& file) {
  std::error_code error;
  const std::filesystem::path full = std::filesystem::absolute(file, error);
  return (error ? file : full).lexically_normal();
}

}  // namespace

std::expected<int, Refusal> Pipeline::add_subtitle_file(const std::filesystem::path& file) {
  if (!subs_inbox_)
    return std::unexpected(Refusal{RefusalCode::TrackUnavailable, "no subtitles for this playback"});
  if (const auto known = std::ranges::find(external_, spelled(file),
                                           [](const ExternalSubtitle& one) { return spelled(one.path); });
      known != external_.end())
    return kExternalSubtitleBase + static_cast<int>(known - external_.begin());
  if (external_.size() >= kMaxExternalSubtitles)
    return std::unexpected(Refusal{RefusalCode::TrackUnavailable, "too many external subtitles"});
  const int index = kExternalSubtitleBase + static_cast<int>(external_.size());
  external_.push_back({.path = file,
                       .label = i18n::tr_format("External · {}", core::to_utf8(file.filename())),
                       .tags = tags_after_video(file, file_)});
  menu_.subtitles.push_back({.index = index, .label = external_.back().label, .styled = styled_file(file)});
  tracks_.push_back({.index = index,
                     .kind = media::TrackKind::Subtitle,
                     .codec = "external",
                     .title = core::to_utf8(file.filename())});
  return index;
}

// --- Main's round and description ---

void Pipeline::pump() {
  if (subs_bridge_ && subs_bridge_->take_refused())
    std::ignore = source_inbox_.try_push(Credit{});  // credits bounded by the ring: never too many
}

SessionConfig Pipeline::session_config() const {
  // The video's matrix for VSFilter colours: the one its images are read with, announced or guessed. The
  // range comes from the stream too: in full range, VSFilter does not convert.
  const ColorMatrix matrix =
      video_track_.color_matrix.value_or(media::track_color(video_track_).value_or(ColorInfo{}).matrix);
  const auto shape = [](const auto& ratio) {
    return ratio.num > 0 && ratio.den > 0 ? static_cast<double>(ratio.num) / ratio.den : 0.0;
  };
  return SessionConfig{
      .duration_us = duration_us_,
      .played_duration_us = played_duration_us_,
      .chapters = chapters_,
      .parts = parts_,
      .subtitles = subtitle_track_.has_value(),
      .video_width = video_track_.width,
      .video_height = video_track_.height,
      .video_sar = shape(video_track_.sample_aspect),
      .stream_sar = video_track_.parameters ? shape(video_track_.parameters->av().sample_aspect_ratio) : 0.0,
      .video_matrix =
          subs::VideoMatrix{.matrix = matrix,
                            .range = video_track_.full_range ? ColorRange::Full : ColorRange::Limited},
  };
}

std::vector<OsdLine> Pipeline::describe() const {
  // The names of the hardware decoders are the same in every language.
  const std::string_view decoder =
      decoder_api_ == media::HwApi::Software ? i18n::tr("software") : media::name(decoder_api_);
  std::vector<OsdLine> lines;
  lines.push_back({.fields = {{i18n::tr("Video"), track_text(video_track_)},
                              {i18n::tr("Decoder"), std::string(decoder)}}});
  std::string size = std::format("{}x{}", video_track_.width, video_track_.height);
  if (video_track_.decoded_crop())
    size +=
        i18n::tr_format("; decoder crop {}x{}", video_track_.decoded_width(), video_track_.decoded_height());
  OsdLine picture{.fields = {{i18n::tr("Resolution"), std::move(size)}}, .detail = true};
  if (const auto rate = video_track_.frame_rate; rate.num > 0 && rate.den > 0)
    picture.fields.push_back(
        {i18n::tr("Frame rate"), i18n::tr_format("{:.3f} fps", static_cast<double>(rate.num) / rate.den)});
  if (const char* format =
          video_track_.parameters
              ? av_get_pix_fmt_name(static_cast<AVPixelFormat>(video_track_.parameters->av().format))
              : nullptr)
    picture.fields.push_back({i18n::tr("Format"), format});
  lines.push_back(std::move(picture));
  OsdLine audio{.fields = {{i18n::tr("Audio"),
                            audio_track_ ? track_text(*audio_track_) : i18n::tr("none, host clock")}}};
  if (audio_track_ && audio_track_->channels > 0)
    audio.fields.push_back({i18n::tr("Channels"), std::to_string(audio_track_->channels)});
  if (audio_track_ && audio_track_->sample_rate > 0)
    audio.fields.push_back({i18n::tr("Sample rate"), std::format("{} Hz", audio_track_->sample_rate)});
  lines.push_back(std::move(audio));
  lines.push_back({.fields = {{i18n::tr("Subtitles"),
                               subtitle_track_ ? track_text(*subtitle_track_) : i18n::tr("none")}}});
  return lines;
}

}  // namespace kirari::app::play
