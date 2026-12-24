// Pins the rules taken from compare_track and select_default_track (the-database-mpv
// player/loadfile.c:561-733).
#include "media/selection.h"

#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
}

#include "clip_writer.h"
#include "media/demuxer.h"

using kirari::media::choose_tracks;
using kirari::media::LanguagePriorities;
using kirari::media::TrackInfo;
using kirari::media::TrackKind;

namespace {

TrackInfo track(int index, TrackKind kind, const char* language, bool is_default = false,
                bool forced = false) {
  return TrackInfo{
      .index = index, .kind = kind, .language = language, .is_default = is_default, .forced = forced};
}

}  // namespace

TEST_CASE("selection: the default video, never a cover", "[media][selection]") {
  TrackInfo cover = track(0, TrackKind::Video, "", true);
  cover.attached_picture = true;
  const std::vector<TrackInfo> tracks{cover, track(1, TrackKind::Video, ""),
                                      track(2, TrackKind::Video, "", true)};
  CHECK(choose_tracks(tracks, {}).video == 2);

  const std::vector<TrackInfo> no_default{cover, track(3, TrackKind::Video, ""),
                                          track(4, TrackKind::Video, "")};
  CHECK(choose_tracks(no_default, {}).video == 3);

  // A broadcast's mobile picture written before the main one; the default flag still goes first.
  std::vector<TrackInfo> broadcast{track(0, TrackKind::Video, ""), track(1, TrackKind::Video, "")};
  broadcast[0].width = 320;
  broadcast[0].height = 180;
  broadcast[1].width = 1440;
  broadcast[1].height = 1080;
  CHECK(choose_tracks(broadcast, {}).video == 1);
  broadcast[0].is_default = true;
  CHECK(choose_tracks(broadcast, {}).video == 0);
}

TEST_CASE("selection: the sound and the subtitles come from the program of the picture",
          "[media][selection]") {
  const auto in = [](TrackInfo info, std::vector<int> programs) {
    info.programs = std::move(programs);
    return info;
  };
  const auto picture = [&](int index, int width, int height, std::vector<int> programs) {
    TrackInfo info = in(track(index, TrackKind::Video, ""), std::move(programs));
    info.width = width;
    info.height = height;
    return info;
  };
  const auto sound = [&](int index, const char* language, std::vector<int> programs) {
    return in(track(index, TrackKind::Audio, language), std::move(programs));
  };
  const auto text = [&](int index, const char* language, std::vector<int> programs) {
    return in(track(index, TrackKind::Subtitle, language), std::move(programs));
  };
  const auto coded = [&](TrackInfo info, AVCodecID codec) {
    AVCodecParameters* raw = avcodec_parameters_alloc();
    raw->codec_type = AVMEDIA_TYPE_AUDIO;
    raw->codec_id = codec;
    auto copy = kirari::media::CodecParameters::copy_of(*raw);
    avcodec_parameters_free(&raw);
    REQUIRE(copy);
    info.parameters = *copy;
    return info;
  };

  // The mobile picture first, then the main one.
  std::vector<TrackInfo> broadcast{picture(0, 320, 180, {1}),   sound(1, "jpn", {1}), text(2, "fre", {1}),
                                   picture(3, 1440, 1080, {2}), sound(4, "", {2}),    sound(5, "eng", {2}),
                                   text(6, "eng", {2})};
  const LanguagePriorities japanese{.audio = {"jpn"}, .subtitles = {"fre", "eng"}};
  const LanguagePriorities preset{.presets = {{.audio = "jpn", .subtitles = "fre"}}};
  const auto chosen = [](const std::vector<TrackInfo>& tracks, const LanguagePriorities& wanted) {
    const auto choice = choose_tracks(tracks, wanted);
    return std::vector<int>{choice.video.value_or(-1), choice.audio.value_or(-1),
                            choice.subtitle.value_or(-1)};
  };
  CHECK(chosen(broadcast, {}) == std::vector<int>{3, 4, -1});
  CHECK(chosen(broadcast, japanese) == std::vector<int>{3, 4, 6});  // before the language
  CHECK(chosen(broadcast, preset) == std::vector<int>{3, 4, -1});
  CHECK(chosen(broadcast, LanguagePriorities{.audio = {"eng"}}) == std::vector<int>{3, 5, -1});

  // The larger picture in the first program, then in the middle one of three.
  broadcast[0].width = 1920;
  broadcast[0].height = 1080;
  CHECK(chosen(broadcast, japanese) == std::vector<int>{0, 1, 2});
  const std::vector<TrackInfo> three{picture(0, 720, 576, {1}),   sound(1, "", {1}),
                                     picture(2, 1280, 720, {2}),  sound(3, "", {2}),
                                     picture(4, 1024, 576, {40}), sound(5, "", {40})};
  CHECK(chosen(three, {}) == std::vector<int>{2, 3, -1});

  // A sound that two programs share, and one that no program names, are the picture's too.
  const std::vector<TrackInfo> shared{picture(0, 720, 576, {1}), sound(1, "", {1, 2}),
                                      picture(2, 1280, 720, {2}), sound(3, "eng", {2})};
  CHECK(chosen(shared, {}) == std::vector<int>{2, 1, -1});
  const std::vector<TrackInfo> unnamed{picture(0, 720, 576, {1}), sound(1, "", {1}),
                                       picture(2, 1280, 720, {2}), sound(3, "", {})};
  CHECK(chosen(unnamed, {}) == std::vector<int>{2, 3, -1});

  // Nothing of the picture's program is left to hear: the other sound rather than silence.
  const std::vector<TrackInfo> silent{picture(0, 720, 576, {1}), sound(1, "", {1}),
                                      picture(2, 1280, 720, {2})};
  CHECK(chosen(silent, {}) == std::vector<int>{2, 1, -1});
  const std::vector<TrackInfo> unread{picture(0, 720, 576, {1}), coded(sound(1, "", {1}), AV_CODEC_ID_MP2),
                                      picture(2, 1280, 720, {2}), coded(sound(3, "", {2}), AV_CODEC_ID_COOK)};
  CHECK(chosen(unread, {}) == std::vector<int>{2, 1, -1});

  // One program, or a picture no program names: as in a file without programs.
  const std::vector<TrackInfo> single{picture(0, 1280, 720, {1}), sound(1, "", {1}), sound(2, "jpn", {})};
  CHECK(chosen(single, japanese) == std::vector<int>{0, 2, -1});
  const std::vector<TrackInfo> outside{picture(0, 1280, 720, {}), sound(1, "", {1}), sound(2, "jpn", {2})};
  CHECK(chosen(outside, japanese) == std::vector<int>{0, 2, -1});
}

TEST_CASE("selection: audio follows the language before the default flag", "[media][selection]") {
  const std::vector<TrackInfo> tracks{track(1, TrackKind::Audio, "eng", true),
                                      track(2, TrackKind::Audio, "jpn"), track(3, TrackKind::Audio, "fre")};
  CHECK(choose_tracks(tracks, LanguagePriorities{.audio = {"ja", "en"}}).audio == 2);
  CHECK(choose_tracks(tracks, LanguagePriorities{.audio = {"fr"}}).audio == 3);
  CHECK(choose_tracks(tracks, LanguagePriorities{.audio = {"de"}}).audio == 1);  // default
  const std::vector<TrackInfo> plain{track(5, TrackKind::Audio, ""), track(6, TrackKind::Audio, "")};
  CHECK(choose_tracks(plain, {}).audio == 5);  // file order
}

TEST_CASE("selection: an audio track no decoder reads leaves its place to the next one",
          "[media][selection]") {
  const auto coded = [](int index, const char* language, AVCodecID codec, bool is_default = false) {
    TrackInfo info = track(index, TrackKind::Audio, language, is_default);
    AVCodecParameters* raw = avcodec_parameters_alloc();
    REQUIRE(raw != nullptr);
    raw->codec_type = AVMEDIA_TYPE_AUDIO;
    raw->codec_id = codec;
    auto copy = kirari::media::CodecParameters::copy_of(*raw);
    avcodec_parameters_free(&raw);
    REQUIRE(copy);
    info.parameters = *copy;
    return info;
  };
  const TrackInfo unread = coded(1, "jpn", AV_CODEC_ID_COOK, true);
  const std::vector<TrackInfo> tracks{unread, coded(2, "eng", AV_CODEC_ID_AAC),
                                      track(3, TrackKind::Subtitle, "eng")};
  CHECK(choose_tracks(tracks, LanguagePriorities{.audio = {"jpn"}}).audio == 2);
  CHECK(choose_tracks(tracks, {}).audio == 2);  // the default flag does not make it playable
  CHECK(choose_tracks(tracks, LanguagePriorities{.presets = {{.audio = "", .subtitles = "eng"}}}).audio == 2);
  // Another track of the wanted language comes first.
  std::vector<TrackInfo> twice = tracks;
  twice.push_back(coded(4, "jpn", AV_CODEC_ID_FLAC));
  CHECK(choose_tracks(twice, LanguagePriorities{.audio = {"jpn", "eng"}}).audio == 4);
  // Nothing else to hear: the track is named, its opening tells what is missing.
  CHECK(choose_tracks(std::vector<TrackInfo>{unread}, {}).audio == 1);
}

TEST_CASE("selection: full subtitles before forced signs", "[media][selection]") {
  const std::vector<TrackInfo> tracks{
      track(1, TrackKind::Audio, "jpn"), track(2, TrackKind::Subtitle, "fre", false, true),
      track(3, TrackKind::Subtitle, "fre"), track(4, TrackKind::Subtitle, "eng", true)};
  const LanguagePriorities fr{.audio = {"jpn"}, .subtitles = {"fr", "en"}};
  CHECK(choose_tracks(tracks, fr).subtitle == 3);
  const LanguagePriorities en{.audio = {"jpn"}, .subtitles = {"en"}};
  CHECK(choose_tracks(tracks, en).subtitle == 4);
}

TEST_CASE("selection: without a wanted language, signs in the audio's language, then default",
          "[media][selection]") {
  const std::vector<TrackInfo> tracks{track(1, TrackKind::Audio, "eng"),
                                      track(2, TrackKind::Subtitle, "eng", false, true),
                                      track(3, TrackKind::Subtitle, "ger", true)};
  const LanguagePriorities wants_fr{.subtitles = {"fr"}};
  CHECK(choose_tracks(tracks, wants_fr).subtitle == 2);

  const std::vector<TrackInfo> no_forced{track(1, TrackKind::Audio, "eng"),
                                         track(3, TrackKind::Subtitle, "ger", true)};
  CHECK(choose_tracks(no_forced, wants_fr).subtitle == 3);

  const std::vector<TrackInfo> nothing{track(1, TrackKind::Audio, "eng"),
                                       track(3, TrackKind::Subtitle, "ger")};
  CHECK_FALSE(choose_tracks(nothing, wants_fr).subtitle.has_value());
  CHECK_FALSE(choose_tracks(nothing, wants_fr).video.has_value());
}

TEST_CASE("selection: the dialogue track before Signs & Songs, commentary and SDH", "[media][selection]") {
  TrackInfo signs = track(2, TrackKind::Subtitle, "eng", true);
  signs.title = "Signs & Songs";
  TrackInfo commentary = track(3, TrackKind::Subtitle, "eng");
  commentary.title = "Director's Commentary";
  TrackInfo sdh = track(4, TrackKind::Subtitle, "eng");
  sdh.title = "English [SDH]";
  TrackInfo full = track(5, TrackKind::Subtitle, "eng");
  full.title = "Full Subtitles";
  const LanguagePriorities en{.audio = {"jpn"}, .subtitles = {"en"}};

  const std::vector<TrackInfo> tracks{track(1, TrackKind::Audio, "jpn"), signs, commentary, sdh, full};
  CHECK(choose_tracks(tracks, en).subtitle == 5);

  // For lack of anything better, a special track is better than nothing.
  const std::vector<TrackInfo> only_signs{track(1, TrackKind::Audio, "jpn"), signs, commentary};
  CHECK(choose_tracks(only_signs, en).subtitle == 2);
}

TEST_CASE("selection: \"Full Subtitles (Dialogue + Signs)\" is complete, not a signs track",
          "[media][selection]") {
  TrackInfo signs = track(2, TrackKind::Subtitle, "eng");
  signs.title = "Signs & Songs";
  TrackInfo full = track(3, TrackKind::Subtitle, "eng");
  full.title = "Full Subtitles (Dialogue + Signs)";
  const LanguagePriorities en{.audio = {"jpn"}, .subtitles = {"en"}};
  // Signs first in the file: the complete track still wins.
  CHECK(choose_tracks(std::vector<TrackInfo>{track(1, TrackKind::Audio, "jpn"), signs, full}, en).subtitle ==
        3);
}

TEST_CASE("selection: image subtitles are never chosen", "[media][selection]") {
  TrackInfo pgs = track(2, TrackKind::Subtitle, "eng", true);
  pgs.codec = "hdmv_pgs_subtitle";
  TrackInfo ass = track(3, TrackKind::Subtitle, "eng");
  ass.codec = "ass";
  const LanguagePriorities en{.audio = {"jpn"}, .subtitles = {"en"}};
  CHECK(choose_tracks(std::vector<TrackInfo>{track(1, TrackKind::Audio, "jpn"), pgs, ass}, en).subtitle == 3);
  CHECK_FALSE(
      choose_tracks(std::vector<TrackInfo>{track(1, TrackKind::Audio, "jpn"), pgs}, en).subtitle.has_value());
}

TEST_CASE("selection: two audio + subtitle preferences, the first whole one wins",
          "[media][selection][presets]") {
  using kirari::media::LanguagePreset;
  const LanguagePriorities jp_fr_then_fr{
      .presets = {LanguagePreset{"jpn", "fre"}, LanguagePreset{"fre", ""}}};
  const std::vector<TrackInfo> both{track(1, TrackKind::Audio, "fre"), track(2, TrackKind::Audio, "jpn"),
                                    track(3, TrackKind::Subtitle, "fre"),
                                    track(4, TrackKind::Subtitle, "eng")};
  const auto first = choose_tracks(both, jp_fr_then_fr);
  CHECK(first.audio == 2);
  CHECK(first.subtitle == 3);

  // Without French subtitles: preference 1 is not whole, 2 takes French audio, without subtitles.
  const std::vector<TrackInfo> no_subs{track(1, TrackKind::Audio, "fre"), track(2, TrackKind::Audio, "jpn"),
                                       track(4, TrackKind::Subtitle, "eng", true)};
  const auto second = choose_tracks(no_subs, jp_fr_then_fr);
  CHECK(second.audio == 1);
  CHECK_FALSE(second.subtitle.has_value());

  // Without Japanese audio: likewise.
  const std::vector<TrackInfo> no_jp{track(1, TrackKind::Audio, "fre"), track(3, TrackKind::Subtitle, "fre")};
  const auto no_japanese = choose_tracks(no_jp, jp_fr_then_fr);
  CHECK(no_japanese.audio == 1);
  CHECK_FALSE(no_japanese.subtitle.has_value());

  // No whole preference: we fall back on the best language of each list.
  const std::vector<TrackInfo> neither{track(1, TrackKind::Audio, "eng", true),
                                       track(2, TrackKind::Audio, "ger")};
  CHECK(choose_tracks(neither, jp_fr_then_fr).audio == 1);
}

// mov_text and WebVTT are read as text; image subtitles are not read, and are recognized to be reported.
TEST_CASE("selection: mov_text and WebVTT readable, PGS and VobSub image", "[media][selection]") {
  using kirari::media::subtitle_image;
  using kirari::media::subtitle_readable;
  CHECK(subtitle_readable("mov_text"));
  CHECK(subtitle_readable("webvtt"));
  CHECK_FALSE(subtitle_readable("hdmv_pgs_subtitle"));
  CHECK(subtitle_image("hdmv_pgs_subtitle"));
  CHECK(subtitle_image("dvd_subtitle"));
  CHECK_FALSE(subtitle_image("ass"));
}

TEST_CASE("selection: S&S and Forced titles are not the dialogue track (F27-03)", "[media][selection]") {
  const LanguagePriorities en{.audio = {"jpn"}, .subtitles = {"en"}};
  for (const char* title : {"S&S", "English S & S", "English (Forced)", "Forcés", "[forcé]"}) {
    INFO(title);
    // The partial track first and marked default, without the forced flag; the dialogue track after it.
    TrackInfo partial = track(2, TrackKind::Subtitle, "eng", true);
    partial.title = title;
    TrackInfo dialogue = track(3, TrackKind::Subtitle, "eng");
    dialogue.title = "Dialogue";
    CHECK(choose_tracks(std::vector<TrackInfo>{track(1, TrackKind::Audio, "jpn"), partial, dialogue}, en)
              .subtitle == 3);
  }
  // Words that only contain the sequence stay a whole title.
  TrackInfo inside = track(2, TrackKind::Subtitle, "eng", true);
  inside.title = "Kiss&Sing Fansub";
  CHECK(kirari::media::is_full_dialogue(inside));
}

TEST_CASE("selection: lyrics, karaoke and commentaries by their French and plural titles",
          "[media][selection]") {
  const LanguagePriorities fr{.audio = {"jpn"}, .subtitles = {"fr"}};
  for (const char* title :
       {"Lyric", "Lyrics", "Paroles", "Karaoké", "Karaokés", "Commentaires", "Commentaries"}) {
    INFO(title);
    TrackInfo partial = track(2, TrackKind::Subtitle, "fre", true);
    partial.title = title;
    TrackInfo dialogue = track(3, TrackKind::Subtitle, "fre");
    dialogue.title = "Complets";
    CHECK_FALSE(kirari::media::is_full_dialogue(partial));
    CHECK(choose_tracks(std::vector<TrackInfo>{track(1, TrackKind::Audio, "jpn"), partial, dialogue}, fr)
              .subtitle == 3);
  }
}

TEST_CASE("selection: the container's commentary and hearing impaired flags, without a title",
          "[media][selection]") {
  using kirari::media::test::ClipSpec;
  using kirari::media::test::SubtitleSpec;
  const LanguagePriorities fr{.audio = {"jpn"}, .subtitles = {"fr"}};
  const auto chosen = [&](const char* name, std::vector<SubtitleSpec> subtitles) {
    auto clip = kirari::media::test::write_clip(
        ClipSpec{.name = name, .audio = {{.language = "jpn"}}, .subtitles = std::move(subtitles)});
    REQUIRE(clip);
    auto demuxer = kirari::media::Demuxer::open(*clip);
    REQUIRE(demuxer);
    return choose_tracks(demuxer->tracks(), fr).subtitle;  // 0: video, 1: audio
  };
  const SubtitleSpec plain{.language = "fre"};
  const SubtitleSpec commentary{.language = "fre", .is_default = true, .commentary = true};
  const SubtitleSpec impaired{.language = "fre", .is_default = true, .hearing_impaired = true};
  const SubtitleSpec signs{.language = "fre", .title = "Panneaux", .is_default = true};
  CHECK(chosen("flag-commentary.mkv", {commentary, plain}) == 3);
  CHECK(chosen("flag-impaired.mkv", {impaired, plain}) == 3);
  // For the hard of hearing, the dialogue is still whole: before signs alone, forced lines or a commentary.
  CHECK(chosen("flag-impaired-signs.mkv", {signs, impaired}) == 3);
  CHECK(chosen("flag-impaired-forced.mkv", {{.language = "fre", .forced = true}, impaired}) == 3);
  CHECK(chosen("flag-impaired-commentary.mkv", {commentary, impaired}) == 3);
}
