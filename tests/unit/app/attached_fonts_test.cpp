// Les polices jointes d'un fichier, sous un plafond total (A17-09).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/mem.h>
}

#include "app/play/player/bridges.h"
#include "media/track.h"

using kirari::app::play::attached_fonts;
using kirari::media::CodecParameters;
using kirari::media::TrackInfo;
using kirari::media::TrackKind;

namespace {

// Une police jointe de size octets (son extradata).
std::shared_ptr<const CodecParameters> font_of(int size) {
  AVCodecParameters* raw = avcodec_parameters_alloc();
  REQUIRE(raw != nullptr);
  raw->extradata =
      static_cast<std::uint8_t*>(av_mallocz(static_cast<std::size_t>(size) + AV_INPUT_BUFFER_PADDING_SIZE));
  raw->extradata_size = size;
  auto data = CodecParameters::copy_of(*raw);
  avcodec_parameters_free(&raw);
  REQUIRE(data.has_value());
  return *data;
}

TrackInfo font_track(const char* name, int size) {
  return TrackInfo{
      .kind = TrackKind::Attachment, .filename = name, .mime_type = "font/ttf", .parameters = font_of(size)};
}

}  // namespace

TEST_CASE("Polices jointes : dans l'ordre du fichier jusqu'au plafond total (A17-09)", "[subtitles]") {
  const std::shared_ptr<const CodecParameters> data = font_of(4);
  std::vector<TrackInfo> tracks;
  for (const char* name : {"a.ttf", "b.ttf", "c.ttf"}) {
    tracks.push_back(TrackInfo{
        .kind = TrackKind::Attachment, .filename = name, .mime_type = "font/ttf", .parameters = data});
  }
  tracks.push_back(TrackInfo{.kind = TrackKind::Subtitle, .filename = "d.ttf", .parameters = data});

  const auto all = attached_fonts(tracks);
  CHECK(all.fonts.size() == 3);
  CHECK(all.dropped == 0);

  const auto capped = attached_fonts(tracks, 10);  // deux polices de 4 octets tiennent, pas trois
  REQUIRE(capped.fonts.size() == 2);
  CHECK(capped.fonts[0].name == "a.ttf");
  CHECK(capped.fonts[1].name == "b.ttf");
  CHECK(capped.dropped == 1);
}

// C1-14 : une police trop grosse pour la place restante est sautée, la suivante plus petite passe encore.
TEST_CASE("Polices jointes : une police trop grosse n'écarte pas les suivantes", "[subtitles]") {
  const std::vector<TrackInfo> tracks{font_track("a.ttf", 4), font_track("grosse.ttf", 8),
                                      font_track("petite.ttf", 2)};
  const auto capped = attached_fonts(tracks, 10);
  REQUIRE(capped.fonts.size() == 2);
  CHECK(capped.fonts[0].name == "a.ttf");
  CHECK(capped.fonts[1].name == "petite.ttf");
  CHECK(capped.fonts[1].data.size() == 2);
  CHECK(capped.dropped == 1);
}
