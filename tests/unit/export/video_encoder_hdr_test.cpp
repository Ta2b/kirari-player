// An export's HDR10 metadata goes into the video stream, not only into the container: a raw-stream remux or a
// TV that only reads the AV1 OBUs keeps the mastering luminance and MaxCLL. SVT-AV1, a software encoder, runs
// without a GPU.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <span>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "export/video_encoder.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
}

namespace {

using kirari::exporter::Codec;
using kirari::exporter::EncoderSetup;
using kirari::exporter::VideoEncoder;

// leb128 from the AV1 specification (§ 4.10.5).
std::uint64_t leb128(std::span<const std::uint8_t> bytes, std::size_t& at) {
  std::uint64_t value = 0;
  for (int i = 0; i < 8 && at < bytes.size(); ++i) {
    const std::uint8_t byte = bytes[at++];
    value |= std::uint64_t{byte & 0x7FU} << (7 * i);
    if ((byte & 0x80U) == 0) break;
  }
  return value;
}

// Counts the metadata OBUs (type 5) of a packet by metadata_type: 1 HDR_CLL, 2 HDR_MDCV.
void count_metadata(std::span<const std::uint8_t> bytes, int& cll, int& mdcv) {
  std::size_t at = 0;
  while (at < bytes.size()) {
    const std::uint8_t header = bytes[at++];
    const int type = (header >> 3) & 0xF;
    if ((header & 0x04U) != 0) ++at;    // extension
    if ((header & 0x02U) == 0) return;  // without size: last OBU
    const std::uint64_t size = leb128(bytes, at);
    if (type == 5) {
      std::size_t inner = at;
      const std::uint64_t metadata = leb128(bytes, inner);
      cll += metadata == 1 ? 1 : 0;
      mdcv += metadata == 2 ? 1 : 0;
    }
    at += static_cast<std::size_t>(size);
  }
}

}  // namespace

TEST_CASE("AV1 HDR10 export: the MDCV and the CLL enter the stream", "[export][hdr]") {
  EncoderSetup setup{.width = 64, .height = 64, .fps_num = 24, .fps_den = 1, .codec = Codec::Av1};
  setup.color.transfer = kirari::Transfer::Pq;
  setup.color.primaries = kirari::Primaries::Bt2020;
  setup.color.matrix = kirari::ColorMatrix::Bt2020Ncl;
  setup.color.hdr = kirari::HdrMetadata{.primaries_xy = {0.708F, 0.292F, 0.170F, 0.797F, 0.131F, 0.046F},
                                        .white_xy = {0.3127F, 0.3290F},
                                        .max_luminance = 1000.0F,
                                        .min_luminance = 0.0001F,
                                        .max_cll = 800.0F,
                                        .max_fall = 200.0F};
  auto encoder = VideoEncoder::open(setup);
  if (!encoder || encoder->label().find("SVT") == std::string::npos) SKIP("SVT-AV1 missing from this FFmpeg");

  const AVCodecContext& c = encoder->context();
  int cll = 0;
  int mdcv = 0;
  const auto sink = [&](AVPacket& packet) -> std::expected<void, kirari::Refusal> {
    count_metadata(std::span<const std::uint8_t>(packet.data, static_cast<std::size_t>(packet.size)), cll,
                   mdcv);
    return {};
  };
  for (int i = 0; i < 4; ++i) {
    AVFrame* frame = av_frame_alloc();
    REQUIRE(frame != nullptr);
    frame->format = c.pix_fmt;
    frame->width = c.width;
    frame->height = c.height;
    REQUIRE(av_frame_get_buffer(frame, 0) == 0);
    // A plain image: only the stream counts, not its content (P010 or yuv420p10, chroma at half height).
    for (int plane = 0; plane < AV_NUM_DATA_POINTERS && frame->data[plane] != nullptr; ++plane) {
      const int rows = plane == 0 ? c.height : c.height / 2;
      std::memset(frame->data[plane], 0,
                  static_cast<std::size_t>(frame->linesize[plane]) * static_cast<std::size_t>(rows));
    }
    frame->pts = i;
    REQUIRE(encoder->encode(frame, sink));
    av_frame_free(&frame);
  }
  REQUIRE(encoder->encode(nullptr, sink));
  CHECK(mdcv >= 1);
  CHECK(cll >= 1);
}
