#include "media/demuxer.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

extern "C" {
#include <libavcodec/codec_par.h>
#include <libavcodec/defs.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
}

#include "clips.h"
#include "media/selection.h"

using namespace kirari::media;
using kirari::DecodedFrame;
using kirari::RefusalCode;

namespace {

Demuxer open_clip(const test::ClipSpec& spec) {
  auto demuxer = Demuxer::open(test::require_clip(spec));
  INFO((demuxer ? std::string() : demuxer.error().detail));
  REQUIRE(demuxer.has_value());
  return std::move(*demuxer);
}

std::string_view as_text(std::span<const std::byte> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

// The next keyframe of the video track, where decoding starts after a seek.
Packet next_key(Demuxer& demuxer) {
  while (true) {
    auto packet = demuxer.read();
    REQUIRE(packet.has_value());
    REQUIRE(packet->has_value());
    if ((*packet)->track == 0 && (*packet)->keyframe) return std::move(**packet);
  }
}

std::vector<Packet> read_all(Demuxer& demuxer) {
  std::vector<Packet> packets;
  while (true) {
    auto packet = demuxer.read();
    REQUIRE(packet.has_value());
    if (!*packet) return packets;
    packets.push_back(std::move(**packet));
  }
}

}  // namespace

TEST_CASE("Demuxer: tracks with language, title, codec and flags", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::full_clip());
  const auto& tracks = demuxer.tracks();
  REQUIRE(tracks.size() == 6);

  const TrackInfo& video = tracks[0];
  CHECK(video.kind == TrackKind::Video);
  CHECK(video.codec == "ffv1");
  CHECK(video.width == 64);
  CHECK(video.height == 48);
  CHECK(video.frame_rate == Rational{25, 1});

  CHECK(tracks[1].kind == TrackKind::Audio);
  CHECK(tracks[1].codec == "pcm_s16le");
  CHECK(tracks[1].language == "jpn");
  CHECK(tracks[1].title == "Japonais");
  CHECK_FALSE(tracks[1].is_default);
  CHECK(tracks[1].sample_rate == 48000);
  CHECK(tracks[1].channels == 2);
  CHECK(tracks[2].language == "eng");
  CHECK(tracks[2].is_default);

  CHECK(tracks[3].kind == TrackKind::Subtitle);
  CHECK(tracks[3].codec == "ass");
  CHECK(tracks[3].title == "Full");
  CHECK(tracks[3].is_default);
  CHECK_FALSE(tracks[3].forced);
  CHECK(as_text(tracks[3].parameters->extradata()).starts_with("[Script Info]"));
  CHECK(tracks[4].forced);

  const TrackInfo& font = tracks[5];
  CHECK(font.kind == TrackKind::Attachment);
  CHECK(font.codec == "ttf");
  CHECK(font.filename == "Police.ttf");
  CHECK(font.mime_type == "application/x-truetype-font");
  CHECK(is_font(font));
  CHECK(as_text(font.parameters->extradata()) == test::kFontBytes);
  CHECK_FALSE(is_font(tracks[3]));
}

TEST_CASE("Demuxer: chapters and duration in microseconds", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::full_clip());
  const auto& chapters = demuxer.chapters();
  REQUIRE(chapters.size() == 3);
  CHECK(chapters[0].start_us == 0);
  CHECK(chapters[0].end_us == 400'000);
  CHECK(chapters[1].title == "Part A");
  CHECK(chapters[2].start_us == 800'000);
  CHECK(chapters[2].end_us == 1'200'000);
  CHECK(demuxer.duration_us() == 1'200'000);
  CHECK(demuxer.track(0) != nullptr);
  CHECK(demuxer.track(42) == nullptr);
}

TEST_CASE("Demuxer: the picture and the sound last what their tracks say, not the subtitles",
          "[media][demuxer]") {
  test::ClipSpec spec{.name = "open-line.mkv",
                      .frames = 50,
                      .audio = {{.language = "jpn", .is_default = true}},
                      .subtitles = {{.language = "fre",
                                     .events = {{.start_ms = 1000, .duration_ms = 299'000, .text = "ad"}}}}};
  const Demuxer matroska = open_clip(spec);
  CHECK(matroska.duration_us() == 300'000'000);
  CHECK(matroska.played_duration_us() == 2'000'000);
  // A container without these lengths says nothing.
  const Demuxer mp4 =
      open_clip({.name = "no-lengths.mp4", .container = "mp4", .codec = test::VideoCodec::Mpeg4});
  CHECK(mp4.played_duration_us() == 0);
}

TEST_CASE("Demuxer: repeated chapters discarded, at most a thousand kept (A35-02)", "[media][demuxer]") {
  test::ClipSpec spec{.name = "many-chapters.mkv", .frames = 5};
  for (int i = 0; i < 1500; ++i) spec.chapters.push_back({.start_ms = i, .end_ms = i + 1, .title = "c"});
  spec.chapters.push_back({.start_ms = 3, .end_ms = 4, .title = "c"});  // a duplicate
  Demuxer demuxer = open_clip(spec);
  CHECK(demuxer.chapters().size() == 1000);
}

TEST_CASE("Demuxer: a video size outside any source is refused at open (A35-06)", "[media][demuxer]") {
  const auto opened =
      Demuxer::open(test::require_clip({.name = "too-wide.mkv", .width = 8320, .height = 16, .frames = 1}));
  REQUIRE_FALSE(opened);
  CHECK(opened.error().code == RefusalCode::FormatUnsupported);
}

TEST_CASE("Demuxer: packets timestamped in microseconds, track by track", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::full_clip());
  const std::vector<Packet> packets = read_all(demuxer);

  std::map<int, std::vector<const Packet*>> by_track;
  for (const Packet& p : packets) by_track[p.track].push_back(&p);
  REQUIRE(by_track[0].size() == 30);
  for (std::size_t n = 0; n < 30; ++n) {
    CHECK(by_track[0][n]->pts_us == static_cast<std::int64_t>(n) * test::kFrameUs);
    CHECK(by_track[0][n]->keyframe == (n % 10 == 0));  // one keyframe every 10 images
    CHECK_FALSE(by_track[0][n]->data().empty());
  }
  REQUIRE(by_track[1].size() == 60);  // 1.2 s of 20 ms packets
  CHECK(by_track[1][3]->pts_us == 60'000);
  CHECK(by_track[1][3]->duration_us == 20'000);
  CHECK(by_track[1][3]->data().size() == 3840);

  REQUIRE(by_track[3].size() == 2);
  CHECK(by_track[3][0]->pts_us == 100'000);
  CHECK(by_track[3][0]->duration_us == 500'000);
  CHECK(as_text(by_track[3][1]->data()).ends_with("Goodbye"));
  CHECK(by_track[4].size() == 1);
  CHECK(by_track.count(5) == 0);  // an attachment has no packet
}

TEST_CASE("Demuxer: keep_only skips unread tracks", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::full_clip());
  const std::vector<int> wanted{0, 3};
  REQUIRE(demuxer.keep_only(wanted));
  const std::vector<Packet> packets = read_all(demuxer);
  CHECK(std::ranges::all_of(packets, [](const Packet& p) { return p.track == 0 || p.track == 3; }));
  CHECK(std::ranges::count(packets, 3, &Packet::track) == 2);

  const std::vector<int> missing{9};
  auto refused = demuxer.keep_only(missing);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::TrackUnavailable);
}

TEST_CASE("Demuxer: choice of the file's tracks by languages", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::full_clip());
  const TrackChoice ja = choose_tracks(demuxer.tracks(), {.audio = {"ja"}, .subtitles = {"fr"}});
  CHECK(ja.video == 0);
  CHECK(ja.audio == 1);
  CHECK(ja.subtitle == 3);  // complete before signs
  const TrackChoice en = choose_tracks(demuxer.tracks(), {.audio = {"de"}, .subtitles = {"de"}});
  CHECK(en.audio == 2);     // default
  CHECK(en.subtitle == 3);  // default
}

TEST_CASE("Demuxer: a transport stream says which programs its tracks belong to", "[media][demuxer]") {
  // The side picture and its sound, the main one and its own, and a sound that both programs carry.
  auto broadcast = open_clip(test::ClipSpec{.name = "two-programs.ts",
                                            .container = "mpegts",
                                            .codec = test::VideoCodec::Mpeg2,
                                            .extra_videos = {{320, 180}},
                                            .extra_videos_first = true,
                                            .audio = {{.language = "jpn", .encoder = "aac"},
                                                      {.language = "jpn", .encoder = "aac"},
                                                      {.language = "eng", .encoder = "aac"}},
                                            .programs = {{0, 2, 4}, {1, 3, 4}}});
  const TrackChoice choice = choose_tracks(broadcast.tracks(), {});
  REQUIRE(choice.video);
  REQUIRE(choice.audio);
  CHECK(broadcast.track(*choice.video)->programs == std::vector<int>{2});
  CHECK(std::ranges::contains(broadcast.track(*choice.audio)->programs, 2));
  std::vector<std::vector<int>> sounds;
  for (const TrackInfo& track : broadcast.tracks())
    if (track.kind == TrackKind::Audio) sounds.push_back(track.programs);
  std::ranges::sort(sounds);
  CHECK(sounds == std::vector<std::vector<int>>{{1}, {1, 2}, {2}});

  auto episode = open_clip(test::full_clip());
  for (const TrackInfo& track : episode.tracks()) CHECK(track.programs.empty());
}

TEST_CASE("Demuxer: a seek outside the file is refused", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::full_clip());
  auto before = demuxer.seek(-1, 0, SeekTarget::PreviousKeyframe);
  REQUIRE_FALSE(before);
  CHECK(before.error().code == RefusalCode::SeekFailed);
  auto after = demuxer.seek(5'000'000, 0, SeekTarget::PreviousKeyframe);
  REQUIRE_FALSE(after);
  CHECK(after.error().code == RefusalCode::SeekFailed);
  auto wrong_track = demuxer.seek(0, 9, SeekTarget::PreviousKeyframe);
  REQUIRE_FALSE(wrong_track);
  CHECK(wrong_track.error().code == RefusalCode::TrackUnavailable);
}

TEST_CASE("Demuxer: seek to the previous or nearest keyframe", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::seek_clip());  // keyframes at images 0, 10, 20
  auto first_video_pts = [&] {
    while (true) {
      auto packet = demuxer.read();
      REQUIRE(packet.has_value());
      REQUIRE(packet->has_value());
      if ((*packet)->track == 0) return (*packet)->pts_us;
    }
  };
  REQUIRE(demuxer.seek(17 * test::kFrameUs, 0, SeekTarget::PreviousKeyframe));
  CHECK(first_video_pts() == 10 * test::kFrameUs);
  // The MKV's index (Cues, loaded by the first seek) gives the keyframe before: the file is only repositioned
  // once when the one after wins, twice otherwise.
  std::uint32_t seeks = demuxer.file_seeks();
  REQUIRE(demuxer.seek(18 * test::kFrameUs, 0, SeekTarget::NearestKeyframe));
  CHECK(first_video_pts() == 20 * test::kFrameUs);
  CHECK(demuxer.file_seeks() - seeks == 1);
  seeks = demuxer.file_seeks();
  REQUIRE(demuxer.seek(12 * test::kFrameUs, 0, SeekTarget::NearestKeyframe));
  CHECK(first_video_pts() == 10 * test::kFrameUs);
  CHECK(demuxer.file_seeks() - seeks == 2);
  // At equal distance, the keyframe before, as without an index.
  REQUIRE(demuxer.seek(15 * test::kFrameUs, 0, SeekTarget::NearestKeyframe));
  CHECK(first_video_pts() == 10 * test::kFrameUs);
}

TEST_CASE("Demuxer: the exact seek steps back under a keyframe displayed after the target (MP4, B frames)",
          "[media][demuxer]") {
  // Index in dts: target 10 (pts 417 ms) falls after the dts of keyframe 12 (375 ms) but before its pts (500
  // ms); B-frames 10 and 11 depend on image 9. The seek must start again from keyframe 0.
  Demuxer demuxer = open_clip(test::bframes_clip());
  const std::int64_t target = av_rescale(10 * 1001, 1'000'000, 24000);
  REQUIRE(demuxer.seek(target, 0, SeekTarget::PreviousKeyframe));
  auto first = demuxer.read();
  REQUIRE(first.has_value());
  REQUIRE(first->has_value());
  CHECK((*first)->keyframe);
  CHECK((*first)->pts_us == 0);

  // The packets read to check the keyframe all come back, in file order.
  std::vector<std::int64_t> after_seek{(*first)->dts_us};
  for (const Packet& p : read_all(demuxer)) after_seek.push_back(p.dts_us);
  Demuxer fresh = open_clip(test::bframes_clip());
  std::vector<std::int64_t> whole;
  for (const Packet& p : read_all(fresh)) whole.push_back(p.dts_us);
  CHECK(after_seek == whole);

  // The fast seek, for its part, keeps the closest keyframe.
  REQUIRE(demuxer.seek(target, 0, SeekTarget::NearestKeyframe));
  auto nearest = demuxer.read();
  REQUIRE(nearest.has_value());
  REQUIRE(nearest->has_value());
  CHECK((*nearest)->pts_us == av_rescale(12 * 1001, 1'000'000, 24000));
}

TEST_CASE("Demuxer: the exact seek on MPEG-TS starts from the keyframe before the target (F27-01)",
          "[media][demuxer]") {
  // MPEG-TS has no keyframe index: av_seek_frame lands by dts just before the target, the keyframe read after
  // it is the next GOP's, and stepping back to just before it lands on it again. GOP of 5 s.
  test::ClipSpec spec = test::seek_clip();
  spec.name = "long_gop.ts";
  spec.container = "mpegts";
  spec.frames = 375;
  spec.gop = 125;
  spec.audio.clear();
  spec.subtitles.clear();
  Demuxer demuxer = open_clip(spec);
  for (const int n : {175, 300, 130, 260, 30}) {
    const std::int64_t target = n * test::kFrameUs;
    INFO("target " << target << " µs");
    REQUIRE(demuxer.seek(target, 0, SeekTarget::PreviousKeyframe));
    std::optional<Packet> key;
    while (!key) {
      auto packet = demuxer.read();
      REQUIRE(packet.has_value());
      REQUIRE(packet->has_value());
      if ((*packet)->track == 0 && (*packet)->keyframe) key = std::move(**packet);
    }
    CHECK(key->pts_us == (n / 125) * 125 * test::kFrameUs);
  }
}

// The dts of the first keyframe precedes the first image: an aim at 0 lands after it, on the next GOP.
TEST_CASE("Demuxer: the first GOP of a stream with B-frames and no index is reached", "[media][demuxer]") {
  test::ClipSpec spec{.name = "first_gop.ts",
                      .container = "mpegts",
                      .codec = test::VideoCodec::Mpeg4,
                      .frames = 90,
                      .gop = 30,
                      .b_frames = 2};
  SECTION("MPEG-TS") {}
  SECTION("M2TS") {
    spec.name = "first_gop.m2ts";
    spec.m2ts = true;
  }
  SECTION("VOB") {
    spec.name = "first_gop.vob";
    spec.container = "vob";
    spec.codec = test::VideoCodec::Mpeg2;
  }
  Demuxer demuxer = open_clip(spec);
  std::vector<std::int64_t> keys;
  for (const Packet& packet : read_all(demuxer))
    if (packet.keyframe) keys.push_back(packet.pts_us);
  REQUIRE(keys.size() >= 3);
  REQUIRE(keys.front() == 0);
  for (const int n : {80, 12, 0, 1, 45, 25}) {
    const std::int64_t target = n * test::kFrameUs;
    INFO(spec.name << ", target " << target << " µs");
    REQUIRE(demuxer.seek(target, 0, SeekTarget::PreviousKeyframe));
    CHECK(next_key(demuxer).pts_us == *std::prev(std::ranges::upper_bound(keys, target)));
  }
  REQUIRE(demuxer.seek_file(0, 0));
  CHECK(next_key(demuxer).pts_us == 0);
}

TEST_CASE("Demuxer: back to the start of an AVI, which refuses an aim before its first keyframe",
          "[media][demuxer]") {
  Demuxer demuxer =
      open_clip({.name = "start.avi", .container = "avi", .codec = test::VideoCodec::Mpeg4, .b_frames = 2});
  read_all(demuxer);
  REQUIRE(demuxer.seek_file(0, 0));
  CHECK(next_key(demuxer).dts_us == 0);
}

TEST_CASE("Demuxer: the exact seek without an index passes a dense audio track", "[media][demuxer]") {
  // 1200 packets of TrueHD for the 25 images of a second, which is also the GOP, as on a Blu-ray.
  Demuxer demuxer = open_clip({.name = "truehd.m2ts",
                               .container = "mpegts",
                               .m2ts = true,
                               .codec = test::VideoCodec::Mpeg4,
                               .frames = 1500,
                               .gop = 25,
                               .audio = {{.encoder = "truehd"}}});
  REQUIRE(std::ranges::contains(demuxer.tracks(), "truehd", &TrackInfo::codec));
  constexpr std::int64_t kGopUs = 25 * test::kFrameUs;
  for (int n = 7; n < 1500; n += 61) {
    const std::int64_t target = n * test::kFrameUs;
    INFO("target " << target << " µs");
    REQUIRE(demuxer.seek(target, 0, SeekTarget::PreviousKeyframe));
    CHECK(next_key(demuxer).pts_us == target / kGopUs * kGopUs);
  }
}

TEST_CASE("Demuxer: the steps back of a seek without an index do not read the same images again",
          "[media][demuxer]") {
  // Four GOPs of 10 s, the target 6 s into the second: its keyframe is found on the fifth landing. Reading on
  // to the third GOP from each of them would cost more than two GOPs.
  const test::ClipSpec spec{.name = "steps_back.ts",
                            .container = "mpegts",
                            .codec = test::VideoCodec::Mpeg2,
                            .width = 320,
                            .height = 180,
                            .frames = 1000,
                            .gop = 250};
  Demuxer demuxer = open_clip(spec);
  const auto whole = static_cast<std::int64_t>(std::filesystem::file_size(test::require_clip(spec)));
  const std::int64_t before = demuxer.bytes_read();
  REQUIRE(demuxer.seek(400 * test::kFrameUs, 0, SeekTarget::PreviousKeyframe));
  CHECK(next_key(demuxer).pts_us == 250 * test::kFrameUs);
  CHECK(demuxer.bytes_read() - before < whole / 2);
}

TEST_CASE("Demuxer: before the first video frame, the seek renders the first keyframe", "[media][demuxer]") {
  // Audio starts at 0, video at image 5: the first keyframe is displayed after the target, and stepping back
  // further finds nothing earlier.
  test::ClipSpec spec = test::late_video_clip();
  spec.container = GENERATE(as<std::string>{}, "matroska", "mp4");
  spec.name = spec.container == "mp4" ? "late_video.mp4" : "late_video.mkv";
  Demuxer demuxer = open_clip(spec);
  for (const SeekTarget where : {SeekTarget::PreviousKeyframe, SeekTarget::NearestKeyframe}) {
    for (const std::int64_t target : {std::int64_t{0}, 2 * test::kFrameUs}) {
      INFO(spec.container << ", target " << target << " µs");
      REQUIRE(demuxer.seek(target, 0, where));
      std::optional<Packet> video;
      while (!video) {
        auto packet = demuxer.read();
        REQUIRE(packet.has_value());
        REQUIRE(packet->has_value());
        if ((*packet)->track == 0) video = std::move(**packet);
      }
      CHECK(video->keyframe);
      CHECK(video->pts_us == 5 * test::kFrameUs);
    }
  }
}

TEST_CASE("Demuxer: the sound before the first video frame is read", "[media][demuxer]") {
  const std::string container = GENERATE(as<std::string>{}, "matroska", "mp4");
  CAPTURE(container);
  Demuxer demuxer = open_clip({.name = "sound-first." + container,
                               .container = container,
                               .codec = test::VideoCodec::Mpeg4,
                               .frames = 50,
                               .video_delay = 50,
                               .audio = {{.language = "jpn"}}});
  const auto first_sound = [&] {
    while (true) {
      auto packet = demuxer.read();
      REQUIRE(packet.has_value());
      REQUIRE(packet->has_value());
      if ((*packet)->track == 1) return (*packet)->pts_us;
    }
  };
  CHECK(first_sound() < 50'000);
  // The measurements made before playback go back to the start of the file.
  REQUIRE(demuxer.seek_file(0, 0).has_value());
  CHECK(first_sound() < 50'000);
  // And so does a seek to an instant without an image.
  REQUIRE(demuxer.seek(0, 0, SeekTarget::PreviousKeyframe).has_value());
  CHECK(first_sound() < 50'000);
}

TEST_CASE("Demuxer: a seek to the start of each container gives its first image and its first sound",
          "[media][demuxer]") {
  struct Container {
    const char* name;
    const char* muxer;
    test::VideoCodec codec;
    const char* sound;
    bool m2ts = false;
  };
  const Container container =
      GENERATE(Container{"start.mkv", "matroska", test::VideoCodec::Mpeg4, "mp2"},
               Container{"start.mp4", "mp4", test::VideoCodec::Mpeg4, "mp2"},
               Container{"start.ts", "mpegts", test::VideoCodec::Mpeg4, "mp2"},
               Container{"start.m2ts", "mpegts", test::VideoCodec::Mpeg2, "truehd", true},
               Container{"start.vob", "vob", test::VideoCodec::Mpeg2, "mp2"},
               Container{"start.flv", "flv", test::VideoCodec::Flv1, "aac"});
  // The image is shown at 1 s and, with B-frames, decoded from 0.92 s: at 0.98 s the sound begins before it
  // and is written after it.
  const std::int64_t sound_ms = GENERATE(0, 980, 1000, 1500);
  CAPTURE(container.name, sound_ms);
  Demuxer demuxer = open_clip({.name = std::to_string(sound_ms) + container.name,
                               .container = container.muxer,
                               .m2ts = container.m2ts,
                               .codec = container.codec,
                               .frames = 50,
                               .gop = 12,
                               .b_frames = container.codec == test::VideoCodec::Flv1 ? 0 : 2,
                               .video_delay = 25,
                               .audio_start_ms = sound_ms,
                               .audio = {{.encoder = container.sound}}});
  // A program stream numbers its tracks as it meets them.
  const int video = demuxer.tracks()[0].kind == TrackKind::Video ? 0 : 1;
  struct Start {
    std::int64_t image_us = kirari::kNoPts;
    std::int64_t sound_us = kirari::kNoPts;
  };
  // The first keyframe and the first sound from where the file is.
  const auto start = [&] {
    Start found;
    while (found.image_us == kirari::kNoPts || found.sound_us == kirari::kNoPts) {
      auto packet = demuxer.read();
      REQUIRE(packet.has_value());
      REQUIRE(packet->has_value());
      const Packet& read = **packet;
      if (read.track != video && found.sound_us == kirari::kNoPts) found.sound_us = read.pts_us;
      if (read.track == video && read.keyframe && found.image_us == kirari::kNoPts)
        found.image_us = read.pts_us;
    }
    return found;
  };
  const Start opened = start();
  read_all(demuxer);
  REQUIRE(demuxer.seek_file(0, video));
  const Start file = start();
  CHECK(file.image_us == opened.image_us);
  CHECK(file.sound_us == opened.sound_us);
  for (const SeekTarget where : {SeekTarget::PreviousKeyframe, SeekTarget::NearestKeyframe}) {
    REQUIRE(demuxer.seek(0, video, where));
    const Start sought = start();
    CHECK(sought.image_us == opened.image_us);
    CHECK(sought.sound_us == opened.sound_us);
    // Later in the first group of images, its keyframe.
    REQUIRE(demuxer.seek(opened.image_us + 5 * test::kFrameUs, video, where));
    CHECK(start().image_us == opened.image_us);
  }
}

TEST_CASE("Demuxer: a non-ASCII path opens (UTF-8)", "[media][demuxer]") {
  test::ClipSpec spec = test::bframes_clip();
  spec.name = "アニメ 第1話.mp4";
  Demuxer demuxer = open_clip(spec);
  CHECK(demuxer.tracks().size() == 1);
}

TEST_CASE("is_font: font MIME type, or extension, with name and data", "[media][demuxer]") {
  AVCodecParameters* raw = avcodec_parameters_alloc();
  REQUIRE(raw != nullptr);
  raw->extradata = static_cast<std::uint8_t*>(av_mallocz(4 + AV_INPUT_BUFFER_PADDING_SIZE));
  raw->extradata_size = 4;
  auto with_data = CodecParameters::copy_of(*raw);
  avcodec_parameters_free(&raw);
  REQUIRE(with_data.has_value());
  const auto font = [&](std::string filename, std::string mime) {
    return is_font(TrackInfo{.kind = TrackKind::Attachment,
                             .filename = std::move(filename),
                             .mime_type = std::move(mime),
                             .parameters = *with_data});
  };
  CHECK(font("a.bin", "application/x-font"));  // mpv's list, even "probably wrong"
  CHECK(font("a.bin", "font/collection"));
  CHECK(font("Police.OTC", "application/octet-stream"));  // badly tagged MKV
  CHECK_FALSE(font("notes.txt", "text/plain"));
  CHECK_FALSE(font("", "font/ttf"));  // libass requires a name
  CHECK_FALSE(
      is_font(TrackInfo{.kind = TrackKind::Attachment, .filename = "a.ttf", .mime_type = "font/ttf"}));
  CHECK_FALSE(is_font(TrackInfo{.kind = TrackKind::Subtitle, .filename = "a.ttf", .parameters = *with_data}));
}

TEST_CASE("Demuxer: a missing or unreadable file is refused", "[media][demuxer]") {
  auto missing = Demuxer::open("/nonexistent/clip.mkv");
  REQUIRE_FALSE(missing);
  CHECK(missing.error().code == RefusalCode::MediaUnreadable);
  CHECK(missing.error().detail.find("clip.mkv") != std::string::npos);
  // The refusal reads in French: "introuvable", not only FFmpeg's text.
  CHECK(missing.error().detail.find("not found") != std::string::npos);
}

TEST_CASE("Demuxer: an interlaced track at 29.97 comes out at 23.976 through IVTC (A15-02)",
          "[media][demuxer]") {
  struct Case {
    const char* name;
    AVRational rate;
    AVFieldOrder order;
    bool telecine;
  };
  const Case c = GENERATE(Case{"tff_2997.mkv", {30000, 1001}, AV_FIELD_TT, true},
                          Case{"progressive_2997.mkv", {30000, 1001}, AV_FIELD_PROGRESSIVE, false},
                          Case{"tff_25.mkv", {25, 1}, AV_FIELD_TT, false});
  CAPTURE(c.name);
  test::ClipSpec spec = test::seek_clip();
  spec.name = c.name;
  spec.subtitles.clear();
  spec.frame_rate = c.rate;
  spec.field_order = c.order;
  Demuxer demuxer = open_clip(spec);
  const TrackInfo* video = demuxer.track(0);
  REQUIRE(video != nullptr);
  CHECK(video->inverse_telecine == c.telecine);
  if (c.telecine) {
    CHECK(video->frame_rate == Rational{24000, 1001});
  } else {
    CHECK(std::int64_t{video->frame_rate.num} * c.rate.den ==
          std::int64_t{video->frame_rate.den} * c.rate.num);
  }
}

// The duration of an image in an MKV remuxed from a list of timestamps, in whole milliseconds, or left out.
TEST_CASE("Demuxer: an image duration rounded to the millisecond keeps the rate of the stream (P27-01)",
          "[media][demuxer]") {
  const auto rewritten = [](test::ClipSpec spec, std::string_view name, const std::string& element) {
    spec.codec = test::VideoCodec::Mpeg2;
    spec.subtitles.clear();
    const std::filesystem::path clip = test::require_clip(spec);
    std::ifstream in(clip, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::size_t at = bytes.find("\x23\xE3\x83\x84");  // DefaultDuration, an integer of 4 bytes
    REQUIRE(at != std::string::npos);
    bytes.replace(at, element.size(), element);
    const std::filesystem::path patched = clip.parent_path() / name;
    std::ofstream(patched, std::ios::binary | std::ios::trunc)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return patched;
  };
  test::ClipSpec film = test::seek_clip();
  film.name = "mpeg2-film.mkv";
  film.frame_rate = {24000, 1001};
  // 42,000,000 ns in place of 41,708,333.
  auto rounded =
      Demuxer::open(rewritten(film, "duration-42ms.mkv", std::string("\x23\xE3\x83\x84\x02\x80\xDE\x80", 8)));
  REQUIRE(rounded.has_value());
  CHECK(rounded->track(0)->frame_rate == Rational{24000, 1001});

  test::ClipSpec dvd = test::seek_clip();
  dvd.name = "mpeg2-dvd.mkv";
  dvd.frame_rate = {30000, 1001};
  dvd.field_order = AV_FIELD_TT;
  // A Void of the same size: FFmpeg then estimates the rate from instants in milliseconds.
  auto unsaid = Demuxer::open(rewritten(dvd, "duration-unsaid.mkv", std::string("\xEC\x86\0\0\0\0\0\0", 8)));
  REQUIRE(unsaid.has_value());
  CHECK(unsaid->track(0)->inverse_telecine);
  CHECK(unsaid->track(0)->frame_rate == Rational{24000, 1001});
}

// The stream changed size: the container still announces the first one, and guesses a colour from it.
TEST_CASE("Demuxer: set_resized gives the track the size, shape and colour of a decoded frame",
          "[media][demuxer]") {
  auto demuxer = Demuxer::open(test::require_clip(test::ClipSpec{.name = "demuxer-resized.ts",
                                                                 .container = "mpegts",
                                                                 .codec = test::VideoCodec::Mpeg4,
                                                                 .width = 64,
                                                                 .height = 48,
                                                                 .frames = 48,
                                                                 .sample_aspect = {4, 3}}));
  REQUIRE(demuxer.has_value());
  REQUIRE(demuxer->track(0) != nullptr);
  REQUIRE(demuxer->track(0)->sample_aspect == Rational{4, 3});
  const Rational rate = demuxer->track(0)->frame_rate;
  const kirari::ColorInfo hd{.matrix = kirari::ColorMatrix::Bt2020Ncl,
                             .range = kirari::ColorRange::Full,
                             .transfer = kirari::Transfer::Pq,
                             .primaries = kirari::Primaries::Bt2020};
  demuxer->set_resized(0, DecodedFrame{.width = 128, .height = 72, .color = hd, .sar_num = 8, .sar_den = 9});
  const TrackInfo& track = *demuxer->track(0);
  CHECK(track.width == 128);
  CHECK(track.height == 72);
  CHECK(track.sample_aspect == Rational{8, 9});
  CHECK(track.frame_rate == rate);
  CHECK(track.color_matrix == kirari::ColorMatrix::Bt2020Ncl);
  CHECK(track.full_range);
  const auto color = track_color(track);
  REQUIRE(color.has_value());
  CHECK(color->transfer == kirari::Transfer::Pq);
  // The stream gave the 4:3 and no longer gives any shape: square pixels again.
  demuxer->set_resized(0, DecodedFrame{.width = 128, .height = 72, .color = hd});
  CHECK(demuxer->track(0)->sample_aspect.num == 0);
}

#ifndef _WIN32
namespace {

struct ChangeDirectory {
  std::filesystem::path before = std::filesystem::current_path();
  explicit ChangeDirectory(const std::filesystem::path& dir) { std::filesystem::current_path(dir); }
  ~ChangeDirectory() { std::filesystem::current_path(before); }
};

}  // namespace

// FFmpeg reads "Re:" as a protocol; the path is absolute and prefixed with "file:".
TEST_CASE("Demuxer: a relative path containing \":\" opens", "[media][demuxer]") {
  const std::filesystem::path clip = test::require_clip(test::seek_clip());
  const std::filesystem::path dir = clip.parent_path() / "colon";
  std::filesystem::create_directories(dir);
  std::filesystem::copy_file(clip, dir / "Re:Zero - 01.mkv",
                             std::filesystem::copy_options::overwrite_existing);
  const ChangeDirectory here(dir);
  auto demuxer = Demuxer::open("Re:Zero - 01.mkv");
  INFO((demuxer ? std::string() : demuxer.error().detail));
  REQUIRE(demuxer.has_value());
  CHECK_FALSE(demuxer->tracks().empty());
  auto url = Demuxer::open("http://example.invalid/x.mkv");  // not a URL: a file name not found
  CHECK_FALSE(url);
}
#endif

// An excerpt cut without moving its timestamps: FFmpeg writes the length from 0, the player counts from the
// first timestamp.
TEST_CASE("Demuxer: the duration of an MKV whose timestamps start late", "[media][demuxer]") {
  const Demuxer demuxer = open_clip({.name = "late-timestamps.mkv",
                                     .codec = test::VideoCodec::Mpeg4,
                                     .frames = 100,
                                     .video_delay = 375,
                                     .audio_start_ms = 15'000,
                                     .audio = {{.language = "jpn"}}});
  CHECK(demuxer.duration_us() == 4'000'000);
  CHECK(demuxer.played_duration_us() == 4'000'000);
}

// A side video track outside the bounds is set aside, the file stays readable.
TEST_CASE("Demuxer: an additional video track outside the bounds is discarded, not the file",
          "[media][demuxer]") {
  test::ClipSpec spec{.name = "side-video.mkv", .frames = 5};
  spec.extra_videos.emplace_back(16384, 64);
  Demuxer demuxer = open_clip(spec);
  int videos = 0;
  for (const TrackInfo& track : demuxer.tracks()) videos += track.kind == TrackKind::Video ? 1 : 0;
  CHECK(videos == 1);
  CHECK(demuxer.track(0) != nullptr);
  CHECK(demuxer.track(1) == nullptr);
}

// Titles cut at 256 bytes of whole UTF-8, control characters replaced.
TEST_CASE("Demuxer: track titles are bounded and cleaned", "[media][demuxer]") {
  std::string long_title;
  for (int i = 0; i < 400; ++i) long_title += "é";  // 800 bytes
  test::ClipSpec spec{.name = "hostile-titles.mkv", .frames = 5};
  spec.audio.push_back({.language = "jpn", .title = long_title});
  spec.audio.push_back({.language = "eng", .title = "Line 1\nLine 2\t##x"});
  Demuxer demuxer = open_clip(spec);
  std::vector<std::string> titles;
  for (const TrackInfo& track : demuxer.tracks())
    if (track.kind == TrackKind::Audio) titles.push_back(track.title);
  REQUIRE(titles.size() == 2);
  CHECK(titles[0].size() <= 256);
  CHECK(titles[0].size() % 2 == 0);  // not in the middle of an "é" (2 bytes)
  CHECK(titles[1] == "Line 1 Line 2 ##x");
}

// Only fonts are copied; side reads describe none.
TEST_CASE("Demuxer: attachments that are not fonts are not copied", "[media][demuxer]") {
  test::ClipSpec spec{.name = "attachments.mkv", .frames = 5};
  spec.attachments.push_back({.filename = "Police.ttf", .mime_type = "font/ttf", .data = test::kFontBytes});
  spec.attachments.push_back(
      {.filename = "notes.txt", .mime_type = "text/plain", .data = std::string(4096, 'x')});
  const auto path = test::require_clip(spec);
  auto full = Demuxer::open(path);
  REQUIRE(full.has_value());
  int fonts = 0;
  int others = 0;
  for (const TrackInfo& track : full->tracks()) {
    if (track.kind != TrackKind::Attachment) continue;
    if (is_font(track)) {
      ++fonts;
    } else {
      ++others;
      CHECK(track.parameters == nullptr);
    }
  }
  CHECK(fonts == 1);
  CHECK(others == 1);
  auto bare = Demuxer::open(path, {.attachments = false});
  REQUIRE(bare.has_value());
  for (const TrackInfo& track : bare->tracks()) CHECK(track.kind != TrackKind::Attachment);
}

// An MKV whose header announces less than the content (Duration rewritten to 300 ms out of 1.2 s).
TEST_CASE("Demuxer: a seek beyond the announced duration, but within the file, succeeds",
          "[media][demuxer]") {
  const std::filesystem::path clip = test::require_clip(test::seek_clip());
  std::ifstream in(clip, std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::string marker("\x44\x89\x88", 3);  // Duration, an 8-byte double
  const std::size_t at = bytes.find(marker);
  REQUIRE(at != std::string::npos);
  const double short_duration = 300.0;  // in ms: the default Matroska timescale
  std::uint64_t bits = 0;
  std::memcpy(&bits, &short_duration, sizeof bits);
  for (int i = 0; i < 8; ++i)
    bytes[at + 3 + static_cast<std::size_t>(i)] = static_cast<char>(bits >> (56 - 8 * i));
  const std::filesystem::path patched = clip.parent_path() / "short-duration.mkv";
  std::ofstream(patched, std::ios::binary | std::ios::trunc)
      .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  Demuxer demuxer = [&] {
    auto opened = Demuxer::open(patched);
    REQUIRE(opened.has_value());
    return std::move(*opened);
  }();
  REQUIRE(demuxer.duration_us() == 300'000);
  CHECK(demuxer.seek(800'000, 0, SeekTarget::PreviousKeyframe).has_value());
  const auto beyond = demuxer.seek(60'000'000, 0, SeekTarget::PreviousKeyframe);  // beyond the whole file
  REQUIRE_FALSE(beyond);
  CHECK(beyond.error().code == RefusalCode::SeekFailed);
}

// An I/O failure of a few seconds no longer ends the video (5 retries, 1.5 s, before).
TEST_CASE("Demuxer: six I/O errors in a row are still retried", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::seek_clip());
  demuxer.fail_reads({.after_packets = 3, .count = 6, .error = AVERROR(EIO)});
  std::size_t packets = 0;
  while (true) {
    auto packet = demuxer.read();
    REQUIRE(packet.has_value());
    if (!*packet) break;
    ++packets;
  }
  CHECK(packets > 6);
}

// The failure happens under the demuxer, in the middle of a block: matroska alone would drop everything up to
// the next cluster, or hold the file finished, and mov would lose the sample it was reading.
TEST_CASE("Demuxer: an I/O failure under the demuxer loses no packet", "[media][demuxer]") {
  test::ClipSpec spec = test::seek_clip();
  spec.name = "io-failure.mkv";
  spec.frames = 250;
  SECTION("Matroska") {}
  SECTION("MP4") {
    spec.name = "io-failure.mp4";
    spec.container = "mp4";
    spec.audio.clear();
    spec.subtitles.clear();
    spec.frames = 2500;
  }
  using Entry = std::pair<int, std::int64_t>;
  const auto entries = [](Demuxer demuxer) {
    std::vector<Entry> read;
    for (const Packet& packet : read_all(demuxer)) read.emplace_back(packet.track, packet.pts_us);
    return read;
  };
  const std::vector<Entry> whole = entries(open_clip(spec));
  REQUIRE(whole.size() >= 500);
  for (const int failing_reads : {1, 4}) {
    INFO(failing_reads << " failing reads");
    Demuxer hesitant = open_clip(spec);
    hesitant.fail_reads({.after_packets = 100, .count = failing_reads, .error = AVERROR(EIO)});
    const std::vector<Entry> read = entries(std::move(hesitant));
    CHECK(read.size() == whole.size());
    CHECK((read == whole));
  }
}

// A network share that dropped its connection, a disk plugged back in: the file answers, its handle never.
TEST_CASE("Demuxer: a file whose handle died is opened again", "[media][demuxer]") {
  test::ClipSpec spec = test::seek_clip();
  spec.name = "dead-handle.mkv";
  spec.frames = 250;
  SECTION("Matroska") {}
  SECTION("MP4") {
    spec.name = "dead-handle.mp4";
    spec.container = "mp4";
    spec.audio.clear();
    spec.subtitles.clear();
    spec.frames = 2500;
  }
  const auto entries = [](Demuxer demuxer) {
    std::vector<std::pair<int, std::int64_t>> read;
    for (const Packet& packet : read_all(demuxer)) read.emplace_back(packet.track, packet.pts_us);
    return read;
  };
  const auto whole = entries(open_clip(spec));
  REQUIRE(whole.size() >= 500);
  Demuxer cut = open_clip(spec);
  cut.fail_reads(
      {.after_packets = 100, .count = 1, .error = AVERROR(EIO), .io_budget_ms = 1000, .handle = true});
  const auto read = entries(std::move(cut));
  CHECK(read.size() == whole.size());
  CHECK((read == whole));
}

TEST_CASE("Demuxer: another file at the same place is not read on", "[media][demuxer]") {
  test::ClipSpec spec = test::seek_clip();
  spec.name = "dead-handle-replaced.ts";
  spec.container = "mpegts";
  spec.subtitles.clear();
  spec.frames = 250;
  const std::filesystem::path clip = test::require_clip(spec);
  Demuxer demuxer = open_clip(spec);
  REQUIRE(demuxer.seek(5'000'000, 0, SeekTarget::PreviousKeyframe).has_value());
  const std::size_t half = read_all(demuxer).size();
  REQUIRE(demuxer.seek(0, 0, SeekTarget::PreviousKeyframe).has_value());
  const auto written = std::filesystem::last_write_time(clip);
  std::filesystem::last_write_time(clip, written + std::chrono::hours(1));
  demuxer.fail_reads(
      {.after_packets = 0, .count = 1, .error = AVERROR(EIO), .io_budget_ms = 200, .handle = true});
  auto packet = demuxer.read();
  while (packet.has_value() && packet->has_value()) packet = demuxer.read();
  REQUIRE_FALSE(packet.has_value());
  CHECK(packet.error().code == RefusalCode::IoFailed);
  // The one that was read is back: a seek finds it.
  std::filesystem::last_write_time(clip, written);
  REQUIRE(demuxer.seek(5'000'000, 0, SeekTarget::PreviousKeyframe).has_value());
  CHECK(read_all(demuxer).size() == half);
}

TEST_CASE("Demuxer: an I/O failure that exceeds the budget ends playback", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::seek_clip());
  demuxer.fail_reads({.after_packets = 3, .count = 1000, .error = AVERROR(EIO), .io_budget_ms = 100});
  while (true) {
    auto packet = demuxer.read();
    if (!packet) {
      CHECK(packet.error().code == RefusalCode::IoFailed);
      CHECK(packet.error().recoverable);
      break;
    }
    REQUIRE(packet->has_value());
  }
}

// Demuxers read on after an error: the lost file must not pass for an end at the next read.
TEST_CASE("Demuxer: a lost file stays refused until a seek tries it again", "[media][demuxer]") {
  Demuxer demuxer = open_clip(test::seek_clip());
  const std::size_t whole = read_all(demuxer).size();
  REQUIRE(demuxer.seek(0, 0, SeekTarget::PreviousKeyframe).has_value());
  // Three failures use up a budget of 100 ms: the file answers again afterwards.
  demuxer.fail_reads({.after_packets = 0, .count = 3, .error = AVERROR(EIO), .io_budget_ms = 100});
  auto packet = demuxer.read();
  while (packet.has_value() && packet->has_value()) packet = demuxer.read();
  for (int read = 0; read < 2; ++read) {
    REQUIRE_FALSE(packet.has_value());
    CHECK(packet.error().code == RefusalCode::IoFailed);
    packet = demuxer.read();
  }
  REQUIRE(demuxer.seek(0, 0, SeekTarget::PreviousKeyframe).has_value());
  CHECK(read_all(demuxer).size() == whole);
}

// Constant luminance is not a linear matrix; it is not read as NCL.
TEST_CASE("Demuxer: constant-luminance BT.2020 is not read as NCL", "[media][demuxer]") {
  test::ClipSpec spec{.name = "bt2020-cl.mkv", .frames = 5};
  spec.color.matrix = AVCOL_SPC_BT2020_CL;
  Demuxer constant_luminance = open_clip(spec);
  CHECK_FALSE(constant_luminance.tracks()[0].color_matrix.has_value());
  spec.name = "bt2020-ncl.mkv";
  spec.color.matrix = AVCOL_SPC_BT2020_NCL;
  Demuxer non_constant = open_clip(spec);
  REQUIRE(non_constant.tracks()[0].color_matrix.has_value());
  CHECK(*non_constant.tracks()[0].color_matrix == kirari::ColorMatrix::Bt2020Ncl);
}

// A .mkv file that is an ffconcat list is not an accepted video container (it would open other files of the
// folder); a real Matroska in the same folder still opens.
TEST_CASE("Demuxer: only the expected video containers open (ffconcat refused)", "[media][demuxer]") {
  const std::filesystem::path clip = test::require_clip(test::seek_clip());
  const std::filesystem::path dir = clip.parent_path() / "concat";
  std::filesystem::create_directories(dir);
  std::filesystem::copy_file(clip, dir / "seg.mkv", std::filesystem::copy_options::overwrite_existing);
  std::ofstream(dir / "Episode 01.mkv", std::ios::binary) << "ffconcat version 1.0\nfile seg.mkv\n";
  CHECK_FALSE(Demuxer::open(dir / "Episode 01.mkv").has_value());
  CHECK(Demuxer::open(dir / "seg.mkv").has_value());
}
