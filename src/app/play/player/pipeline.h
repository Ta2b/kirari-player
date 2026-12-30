// The threads that play a file: source (media), gpu (VideoStage), audio and subs, linked to each other and to
// the main thread (MainInbox), then stopped in reverse order.
//
//   source ──frames──▶ gpu ──RingFrame──▶ main ──SlotFree──▶ gpu
//      │──audio packets──▶ audio (master clock, except when the screen leads)
//      └──text packets──▶ subs ──SubtitleFrame──▶ main
//
// The gpu thread comes from a factory: the real one (Program, inference backend) in player.cpp, a double in
// the tests.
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

#include "app/play/player/bridges.h"
#include "app/play/player/links.h"
#include "app/play/player/wiring.h"
#include "app/play/session/external_subtitles.h"
#include "app/play/session/session.h"
#include "app/play/session/tracks.h"
#include "audio/audio_thread.h"
#include "audio/devices.h"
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
  bool audio = true;                // false: audio track ignored, host clock
  std::string audio_device;         // chosen output device (audio/devices.h); empty: the system's
  bool audio_night = false;         // night mode (audio/shaper.h)
  std::int64_t audio_delay_us = 0;  // from the first packet; a positive one is a silence before the sound
  // The remembered delay of the system output, taken back if the chosen device disappears
  // (audio::PlayerConfig).
  std::optional<std::int64_t> audio_fallback_delay_us;
  bool subtitles = true;     // false: no subtitle track
  bool measure_all = false;  // the tracks left out count in the extent read (media::SourceLinks)
  bool from_seek = false;    // the session starts with a seek (media::SourceLinks::from_seek)
  std::optional<std::int64_t> start_byte;  // where reading starts, without a seek (media::Demuxer::seek_byte)
  // Tracks chosen before a reopening of the chain: they replace the choice by language if they exist.
  // subtitle_track: nothing = choice by language; nullopt inside = none.
  std::optional<int> audio_track;
  std::optional<std::optional<int>> subtitle_track;
  // The source changed size on the way (VideoStage::resized of an earlier opening): the video track takes
  // this frame's, the container only knows the first one.
  std::optional<DecodedFrame> resized;
  // The video track as the probe measured it (media::settle_fields), up to four seconds decoded: not measured
  // again at each reopening of the chain. Without it, or once the source has changed size, it is.
  std::optional<media::TrackInfo> probed;
  // The choices made by hand on earlier videos: by language, under the tracks of a reopening.
  ManualTracks manual;
  // libass renders on 4 threads: animated subtitles (karaoke) keep up at ×4 without delay.
  subs::RendererOptions subs{.render_threads = 4};
};

// The output asked of SDL to play track on the output device name (empty: the system's), device being the one
// found.
audio::OutputRequest output_request(const media::TrackInfo& track, const std::string& name,
                                    const std::optional<audio::AudioDevice>& device);

class Pipeline {
 public:
  // What open reads from the file before opening anything: the demuxer (find_stream_info), the measured
  // telecine, the subtitles in the folder and the choice of tracks. Self-contained (config copied): it runs
  // off the window's thread, bounded, and a silent network share does not freeze it.
  struct SourceRead {
    media::Demuxer demuxer;
    std::vector<ExternalSubtitle> externals;
    media::TrackChoice choice;
  };
  static std::expected<SourceRead, Refusal> read_source(const PipelineConfig& config);
  // Opens the file (or takes read, already read), chooses the tracks, opens the decoder and starts the
  // threads. The source thread starts last: everything it feeds already exists.
  static std::expected<std::unique_ptr<Pipeline>, Refusal> open(
      const PipelineConfig& config, const VideoStageFactory& make_video,
      std::optional<SourceRead> read = std::nullopt);

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  ~Pipeline();  // source first, then gpu, subs and audio

  MainInbox& inbox() { return inbox_; }
  Stages& stages() { return *stages_; }
  const MasterClock& clock() const { return *clock_; }
  // On each round of main: a Credit for source if subs refused a packet.
  void pump();

  // The gpu thread no longer has a frame in progress (VideoStage::idle): after StreamEnded, no more RingFrame
  // will arrive except those already in the mailbox.
  bool video_idle() const { return video_->idle(); }
  // For how long the source has been waiting for the disk or the network share (MainMail::file_wait_us).
  std::int64_t file_wait_us(std::int64_t host_us) const { return mail_.file_wait_us(host_us); }
  // The frame whose size the gpu thread refused (VideoStage::resized).
  const std::optional<DecodedFrame>& resized() const { return video_->resized(); }
  // Matroska with chapters linked to other files: these parts are not played, to announce.
  bool chapters_flattened() const { return chapters_flattened_; }
  // What the session must know about the file: duration, size, subtitles.
  SessionConfig session_config() const;
  std::vector<std::string> describe() const;  // chosen tracks, for the OSD and the log

  // Tracks that can be chosen during playback.
  const TrackMenu& tracks() const { return menu_; }
  // Every track of the file, those that cannot be chosen included.
  const std::vector<media::TrackInfo>& file_tracks() const { return file_tracks_; }
  // The current tracks (nothing: none), with their language: the choice made by hand keeps its shape.
  const std::optional<media::TrackInfo>& audio_playing() const { return audio_track_; }
  const std::optional<media::TrackInfo>& subtitles_playing() const { return subtitle_track_; }
  // Changes the audio track: its packets hold from epoch from_epoch, that of the seek seek() starts (at the
  // current position); audio then opens its decoder. Refusals: TrackUnavailable (unknown track, no audio),
  // PacketBacklog (audio mailbox full).
  std::expected<void, Refusal> select_audio(int track, std::uint32_t from_epoch,
                                            const std::function<void()>& seek);
  // Changes the subtitle track (nothing: none). The session then reads the current position again through a
  // seek, so that subs receives the new track's packets. Refusals: TrackUnavailable, SubtitleBacklog.
  std::expected<void, Refusal> select_subtitles(std::optional<int> track);
  // A subtitle file dropped on the window or added from the menu: an external track more in the menu, or the
  // one this file already has; returns its index.
  // Refusals: TrackUnavailable (subtitles turned off, too many external tracks).
  std::expected<int, Refusal> add_subtitle_file(const std::filesystem::path& file);

 private:
  Pipeline() = default;
  const audio::AudioCodecInfo* audio_codec(int track) const;
  const media::TrackInfo* track_info(int track) const;
  // The SelectTrack of a menu track: from the container, or a file next to the video.
  std::expected<subs::SelectTrack, Refusal> subtitle_select(int index) const;
  // The track chosen in the menu, and its file when it is external (aligning to the audio reads it).
  void show_subtitles(std::optional<int> index);
  // The attached fonts to subs, and the announcement of those the ceiling sets aside.
  void send_fonts(AttachedFonts fonts);
  // The steps of open(): choosing tracks, audio, subtitles. every_codec: as if the image subtitles (PGS,
  // VobSub) and the audio tracks without a decoder could be read.
  static media::TrackChoice choose(const PipelineConfig& config, const media::Demuxer& demuxer,
                                   const std::vector<ExternalSubtitle>& externals, bool every_codec = false);
  // The choice would have taken an image subtitle track.
  bool wants_image_subtitles(const PipelineConfig& config, const media::Demuxer& demuxer) const;
  void open_audio(const PipelineConfig& config, const media::Demuxer& demuxer, int audio_index,
                  std::vector<media::PacketRoute>& routes);
  std::expected<void, Refusal> open_subtitles(const PipelineConfig& config, const media::Demuxer& demuxer,
                                              std::optional<int> subtitle,
                                              std::vector<ExternalSubtitle> externals, AttachedFonts fonts,
                                              std::vector<media::PacketRoute>& routes);

  // Declaration order = reverse destruction order: the source stops first, main's mailbox disappears last.
  MainInbox inbox_{kMainInboxBounds};
  MainMail mail_{inbox_, nullptr};
  // The clocks live longer than the threads that read them.
  std::shared_ptr<HostClock> host_clock_ = std::make_shared<HostClock>();
  std::shared_ptr<LeadClock> lead_;  // with audio: audio or the host clock, depending on the screen
  // The source's mailbox is declared before audio: the audio thread credits this mailbox from release_packet
  // until its own destruction, so the mailbox outlives it.
  media::SourceInbox source_inbox_{media::kSourceInboxBounds};
  std::unique_ptr<audio::AudioThread> audio_;
  std::unique_ptr<AudioBridge> audio_bridge_;
  std::shared_ptr<subs::SubsInbox> subs_inbox_;
  std::unique_ptr<subs::SubsThread> subs_thread_;
  std::unique_ptr<SubsBridge> subs_bridge_;
  std::unique_ptr<SubtitleLead> subs_lead_;  // before stages_, which follows it: destroyed after it
  std::unique_ptr<VideoStage> video_;
  std::unique_ptr<ThreadStages> stages_;
  const MasterClock* clock_ = host_clock_.get();
  std::unique_ptr<media::SourceThread> source_;

  std::filesystem::path file_;  // PipelineConfig::file
  media::TrackInfo video_track_;
  std::optional<media::TrackInfo> audio_track_;
  std::optional<media::TrackInfo> subtitle_track_;
  std::int64_t duration_us_ = 0;
  std::int64_t played_duration_us_ = 0;
  std::vector<ChapterMark> chapters_;
  bool chapters_flattened_ = false;
  std::vector<PlayPart> parts_;  // ordered edition played in its order
  media::HwApi decoder_api_ = media::HwApi::Software;
  TrackMenu menu_;
  std::vector<std::pair<int, audio::AudioCodecInfo>> audio_codecs_;  // decodable audio tracks
  std::vector<ExternalSubtitle> external_;  // next to the video, in the menu after the container's tracks
  std::vector<media::TrackInfo> tracks_;    // audio and subtitles
  std::vector<media::TrackInfo> file_tracks_;
};

}  // namespace kirari::app::play
