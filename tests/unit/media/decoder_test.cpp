#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "media/video_decoder.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/packet.h>
#include <libavutil/cpu.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/mathematics.h>
}

#include "clips.h"
#include "encoded_clips.h"
#include "media/av_util.h"
#include "media/demuxer.h"
#include "media/picture_crop.h"
#include "media/signalled_color.h"

using namespace kirari::media;
using kirari::ChromaSiting;
using kirari::ColorMatrix;
using kirari::ColorRange;
using kirari::DecodedFrame;
using kirari::FrameMemory;
using kirari::PixelFormat;
using kirari::Primaries;
using kirari::RefusalCode;
using kirari::Transfer;

namespace {

DecoderOptions software() {
  return DecoderOptions{.attempts = {HwApi::Software}};
}

// Decodes track 0 until the end of stream.
std::vector<DecodedFrame> drain(Demuxer& demuxer, VideoDecoder& decoder) {
  std::vector<DecodedFrame> frames;
  while (!decoder.drained()) {
    auto frame = decoder.receive();
    REQUIRE(frame.has_value());
    if (*frame) {
      frames.push_back(std::move(**frame));
      continue;
    }
    if (decoder.drained()) break;
    auto packet = demuxer.read();
    REQUIRE(packet.has_value());
    if (!*packet) {
      REQUIRE(decoder.send_end());
    } else if ((*packet)->track == 0) {
      REQUIRE(decoder.send(**packet));
    }
  }
  return frames;
}

// Decodes the clip's whole track 0.
std::vector<DecodedFrame> decode_all(Demuxer& demuxer, const DecoderOptions& options = software()) {
  auto decoder = VideoDecoder::open(demuxer.tracks()[0], options);
  INFO((decoder ? std::string() : decoder.error().detail));
  REQUIRE(decoder.has_value());
  return drain(demuxer, *decoder);
}

std::vector<DecodedFrame> decode_all(const test::ClipSpec& spec, const DecoderOptions& options = software()) {
  auto demuxer = Demuxer::open(test::require_clip(spec));
  REQUIRE(demuxer.has_value());
  return decode_all(*demuxer, options);
}

// Same size and same timestamps as `model`, meaningless bytes.
Packet garbage(const Packet& model) {
  AVPacket* raw = av_packet_alloc();
  REQUIRE(raw != nullptr);
  REQUIRE(av_new_packet(raw, model.av->size) == 0);
  for (int i = 0; i < raw->size; ++i) raw->data[i] = static_cast<std::uint8_t>((i * 37 + 11) & 0xFF);
  REQUIRE(av_packet_copy_props(raw, model.av.get()) == 0);
  Packet damaged = model;
  damaged.av = std::shared_ptr<AVPacket>(raw, PacketFree{});
  return damaged;
}

int sample(const DecodedFrame& frame, int plane, int x, int y, int bits) {
  const auto bytes = frame.data->host_plane(plane);
  const std::size_t offset = static_cast<std::size_t>(y) * frame.data->host_stride(plane) +
                             static_cast<std::size_t>(x) * (bits > 8 ? 2U : 1U);
  if (bits <= 8) return static_cast<int>(bytes[offset]);
  return static_cast<int>(bytes[offset]) | (static_cast<int>(bytes[offset + 1]) << 8);
}

// What a container announces of a picture whose edges it hides: top, bottom, left, right.
struct FreeParameters {
  void operator()(AVCodecParameters* par) const { avcodec_parameters_free(&par); }
};
using Parameters = std::unique_ptr<AVCodecParameters, FreeParameters>;
Parameters cropped_parameters(int width, int height, std::array<std::uint32_t, 4> edges) {
  Parameters par(avcodec_parameters_alloc());
  par->width = width;
  par->height = height;
  auto* data = av_packet_side_data_new(&par->coded_side_data, &par->nb_coded_side_data,
                                       AV_PKT_DATA_FRAME_CROPPING, 4 * edges.size(), 0);
  for (std::size_t i = 0; i < edges.size(); ++i) AV_WL32(data->data + 4 * i, edges[i]);
  return par;
}

}  // namespace

TEST_CASE("VideoDecoder: exact FFV1 pixels, pts and durations in microseconds", "[media][decoder]") {
  const std::vector<DecodedFrame> frames = decode_all(test::full_clip());
  REQUIRE(frames.size() == 30);
  for (std::size_t n = 0; n < frames.size(); ++n) {
    const DecodedFrame& frame = frames[n];
    CHECK(frame.pts_us == static_cast<std::int64_t>(n) * test::kFrameUs);
    CHECK(frame.duration_us == test::kFrameUs);
    CHECK(frame.width == 64);
    CHECK(frame.height == 48);
    CHECK(frame.format == PixelFormat::Yuv420p);
    REQUIRE(frame.data);
    CHECK(frame.data->memory() == FrameMemory::Host);
    CHECK(frame.data->plane_count() == 3);
    CHECK(frame.data->ready_event() == 0);
    CHECK(frame.data->ready_value() == 0);    // neither CUevent nor timeline semaphore
    CHECK(frame.data->native_pitch(0) == 0);  // host memory: the pitch is host_stride
    CHECK(frame.data->native_plane(0) == 0);
    CHECK(frame.data->host_stride(0) >= 64);
    CHECK(frame.data->host_plane(1).size() >= frame.data->host_stride(1) * 23 + 32);
    CHECK(frame.data->host_plane(3).empty());
    const int i = static_cast<int>(n);
    for (const auto& [x, y] : {std::pair{0, 0}, std::pair{63, 47}, std::pair{17, 29}}) {
      CHECK(sample(frame, 0, x, y, 8) == test::pattern(0, x, y, i, 8));
      CHECK(sample(frame, 1, x / 2, y / 2, 8) == test::pattern(1, x / 2, y / 2, i, 8));
      CHECK(sample(frame, 2, x / 2, y / 2, 8) == test::pattern(2, x / 2, y / 2, i, 8));
    }
  }
}

TEST_CASE("odd FFV1 4:4:4: the stream keeps its geometry, the decoding fallback stays explicit",
          "[media][decoder][geometry]") {
  const test::ClipSpec odd{.name = "ffv1-yuv444-impair.mkv",
                           .pixel_format = AV_PIX_FMT_YUV444P,
                           .width = 65,
                           .height = 49,
                           .frames = 2};
  auto demuxer = Demuxer::open(test::require_clip(odd));
  REQUIRE(demuxer);
  const TrackInfo& track = demuxer->tracks()[0];
  CHECK(track.width == 65);
  CHECK(track.height == 49);
  CHECK(track.decoded_crop());
  CHECK(track.decoded_width() == 64);
  CHECK(track.decoded_height() == 48);
  auto decoder = VideoDecoder::open(track, software());
  REQUIRE(decoder);
  const auto frames = drain(*demuxer, *decoder);
  REQUIRE(frames.size() == 2);
  for (const auto& frame : frames) {
    CHECK(frame.width == track.decoded_width());
    CHECK(frame.height == track.decoded_height());
    CHECK(frame.format == PixelFormat::Yuv420p);
  }
  // An even source is not declared cropped.
  const TrackInfo even{.width = 64, .height = 48};
  CHECK_FALSE(even.decoded_crop());
  CHECK(even.decoded_width() == even.width);
  CHECK(even.decoded_height() == even.height);
}

TEST_CASE("VideoDecoder: an untagged source receives the color guessed like mpv", "[media][decoder]") {
  const std::vector<DecodedFrame> frames = decode_all(test::full_clip());
  REQUIRE_FALSE(frames.empty());
  const kirari::ColorInfo& color = frames[0].color;
  CHECK(color.matrix == ColorMatrix::Bt601);   // 64x48: standard definition
  CHECK(color.primaries == Primaries::Bt709);  // neither 576 nor 480 lines
  CHECK(color.transfer == Transfer::Bt1886);
  CHECK(color.range == ColorRange::Limited);
  CHECK(color.siting == ChromaSiting::Left);
  CHECK_FALSE(color.hdr.has_value());
}

TEST_CASE("VideoDecoder: a negative PTS lets the next one be found", "[media][decoder]") {
  auto demuxer = Demuxer::open(test::require_clip(test::full_clip()));
  REQUIRE(demuxer);
  auto decoder = VideoDecoder::open(demuxer->tracks()[0], {.attempts = {HwApi::Software}, .threads = 1});
  REQUIRE(decoder);
  std::vector<DecodedFrame> frames;
  int seen = 0;
  while (!decoder->drained()) {
    auto frame = decoder->receive();
    REQUIRE(frame);
    if (*frame) {
      frames.push_back(std::move(**frame));
    } else if (!decoder->drained()) {
      auto packet = demuxer->read();
      REQUIRE(packet);
      if (!*packet) {
        REQUIRE(decoder->send_end());
      } else if ((*packet)->track == 0) {
        if (seen < 2) {
          const auto pts = seen == 0 ? -2 * test::kFrameUs : kirari::kNoPts;
          auto* stamped = av_packet_clone((*packet)->av.get());
          REQUIRE(stamped != nullptr);
          stamped->pts = pts;
          stamped->dts = pts;
          (*packet)->av = std::shared_ptr<const AVPacket>(stamped, PacketFree{});
          (*packet)->pts_us = pts;
          (*packet)->dts_us = pts;
        }
        ++seen;
        REQUIRE(decoder->send(**packet));
      }
    }
  }
  REQUIRE(frames.size() == 30);
  CHECK(frames[0].pts_us == -2 * test::kFrameUs);
  CHECK(frames[1].pts_us == -test::kFrameUs);
}

TEST_CASE("VideoDecoder: HDR10 ColorInfo from the side data, 10-bit pixels", "[media][decoder]") {
  const std::vector<DecodedFrame> frames = decode_all(test::hdr_clip());
  REQUIRE(frames.size() == 5);
  const DecodedFrame& frame = frames[2];
  CHECK(frame.format == PixelFormat::Yuv420p10);
  CHECK(sample(frame, 0, 5, 7, 10) == test::pattern(0, 5, 7, 2, 10));
  CHECK(sample(frame, 2, 3, 1, 10) == test::pattern(2, 3, 1, 2, 10));

  const kirari::ColorInfo& color = frame.color;
  CHECK(color.matrix == ColorMatrix::Bt2020Ncl);
  CHECK(color.primaries == Primaries::Bt2020);
  CHECK(color.transfer == Transfer::Pq);
  CHECK(color.range == ColorRange::Limited);
  CHECK(color.siting == ChromaSiting::TopLeft);
  REQUIRE(color.hdr.has_value());
  const kirari::HdrMetadata& hdr = *color.hdr;
  CHECK(hdr.primaries_xy[0] == Catch::Approx(0.708).margin(1e-4));
  CHECK(hdr.primaries_xy[1] == Catch::Approx(0.292).margin(1e-4));
  CHECK(hdr.primaries_xy[2] == Catch::Approx(0.170).margin(1e-4));
  CHECK(hdr.primaries_xy[5] == Catch::Approx(0.046).margin(1e-4));
  CHECK(hdr.white_xy[0] == Catch::Approx(0.3127).margin(1e-4));
  CHECK(hdr.white_xy[1] == Catch::Approx(0.3290).margin(1e-4));
  CHECK(hdr.max_luminance == Catch::Approx(1000.0));
  CHECK(hdr.min_luminance == Catch::Approx(0.0001).margin(1e-6));
  CHECK(hdr.max_cll == Catch::Approx(1000.0));
  CHECK(hdr.max_fall == Catch::Approx(400.0));
}

TEST_CASE("VideoDecoder: the container's colour completes a stream that says nothing", "[media][decoder]") {
  auto demuxer = Demuxer::open(test::container_pq_hevc());
  REQUIRE(demuxer);
  const auto tagged = kirari::media::track_color(demuxer->tracks()[0]);
  REQUIRE(tagged);
  CHECK(tagged->transfer == Transfer::Pq);
  const std::vector<DecodedFrame> frames = decode_all(*demuxer);
  REQUIRE_FALSE(frames.empty());
  CHECK(frames[0].color.transfer == Transfer::Pq);
  CHECK(frames[0].color.matrix == ColorMatrix::Bt2020Ncl);
  CHECK(frames[0].color.primaries == Primaries::Bt2020);
}

TEST_CASE("settle_color: HLG given beside the images is the colour of the track", "[media][decoder]") {
  auto demuxer = Demuxer::open(test::signalled_hlg_hevc());
  REQUIRE(demuxer);
  CHECK(kirari::media::track_color(demuxer->tracks()[0])->transfer == Transfer::Bt1886);
  kirari::media::settle_color(*demuxer, 0);
  const auto settled = kirari::media::track_color(demuxer->tracks()[0]);
  REQUIRE(settled);
  CHECK(settled->transfer == Transfer::Hlg);
  CHECK(settled->primaries == Primaries::Bt2020);
  // Reading starts again from the first image.
  const std::vector<DecodedFrame> frames = decode_all(*demuxer);
  REQUIRE(frames.size() == 3);
  CHECK(frames[0].color.transfer == Transfer::Hlg);
}

TEST_CASE("image_hdr_metadata: the HDR10 metadata the container does not give", "[media][decoder]") {
  auto demuxer = Demuxer::open(test::image_hdr10_hevc());
  REQUIRE(demuxer);
  const auto tagged = kirari::media::track_color(demuxer->tracks()[0]);
  REQUIRE(tagged);
  CHECK(tagged->transfer == Transfer::Pq);
  CHECK_FALSE(tagged->hdr);
  const auto hdr = kirari::media::image_hdr_metadata(*demuxer, 0);
  REQUIRE(hdr);
  CHECK(hdr->max_luminance == Catch::Approx(1000.0));
  CHECK(hdr->max_cll == Catch::Approx(1000.0));
  CHECK(hdr->max_fall == Catch::Approx(400.0));
  // Reading starts again from the first image.
  CHECK(decode_all(*demuxer).size() == 3);
}

TEST_CASE("VideoDecoder: the stream's left and top cropping is exact", "[media][decoder]") {
  auto demuxer = Demuxer::open(test::cropped_h264());
  REQUIRE(demuxer);
  const std::vector<DecodedFrame> frames = decode_all(*demuxer);
  REQUIRE(frames.size() == 3);
  CHECK(frames[0].width == demuxer->tracks()[0].decoded_width());
  CHECK(frames[0].height == demuxer->tracks()[0].decoded_height());
  CHECK(sample(frames[0], 0, 0, 0, 8) == 16 + 2 * 6);
  CHECK(sample(frames[0], 0, 57, 61, 8) == 16 + 2 * 63);
}

// --- The edges the container hides ---

TEST_CASE("VideoDecoder: the edges the container hides are out of the picture", "[media][decoder][crop]") {
  auto demuxer = Demuxer::open(test::require_clip(test::ClipSpec{
      .name = "hidden-edges.mkv", .frames = 3, .sample_aspect = {1, 1}, .hidden_edges = {8, 4, 6, 2}}));
  REQUIRE(demuxer);
  const TrackInfo& track = demuxer->tracks()[0];
  CHECK(track.width == 64 - 6 - 2);
  CHECK(track.height == 48 - 8 - 4);
  CHECK(track.crop == PictureCrop{.top = 8, .bottom = 4, .left = 6, .right = 2});
  // The pixels stay square: the container gives the shape of what it shows.
  CHECK((track.sample_aspect.num == 0 || track.sample_aspect.num == track.sample_aspect.den));
  CHECK_FALSE(track.decoded_crop());
  const std::vector<DecodedFrame> frames = decode_all(*demuxer);
  REQUIRE(frames.size() == 3);
  for (int n = 0; n < 3; ++n) {
    const DecodedFrame& frame = frames[static_cast<std::size_t>(n)];
    CHECK(frame.width == track.width);
    CHECK(frame.height == track.height);
    CHECK(sample(frame, 0, 0, 0, 8) == test::pattern(0, 6, 8, n, 8));
    CHECK(sample(frame, 0, 55, 35, 8) == test::pattern(0, 61, 43, n, 8));
    CHECK(sample(frame, 1, 0, 0, 8) == test::pattern(1, 3, 4, n, 8));
    CHECK(sample(frame, 2, 27, 17, 8) == test::pattern(2, 30, 21, n, 8));
  }
}

TEST_CASE("VideoDecoder: a converted picture hides its edges too, odd ones to the next pair",
          "[media][decoder][crop]") {
  auto demuxer = Demuxer::open(test::require_clip(test::ClipSpec{.name = "hidden-odd-edges.mkv",
                                                                 .pixel_format = AV_PIX_FMT_YUV444P,
                                                                 .frames = 1,
                                                                 .hidden_edges = {3, 0, 5, 0}}));
  REQUIRE(demuxer);
  const TrackInfo& track = demuxer->tracks()[0];
  CHECK(track.crop == PictureCrop{.top = 4, .left = 6});
  const std::vector<DecodedFrame> frames = decode_all(*demuxer);
  REQUIRE(frames.size() == 1);
  CHECK(frames[0].format == PixelFormat::Yuv420p);
  CHECK(frames[0].width == 58);
  CHECK(frames[0].height == 44);
  CHECK(sample(frames[0], 0, 0, 0, 8) == test::pattern(0, 6, 4, 0, 8));
}

TEST_CASE("VideoDecoder: the colour is guessed from the whole picture, not from what is shown of it",
          "[media][decoder][crop]") {
  // 720 lines are high definition, BT.709; the 544 shown would be read as BT.601.
  auto demuxer = Demuxer::open(test::require_clip(test::ClipSpec{.name = "hidden-bars-720.mkv",
                                                                 .width = 960,
                                                                 .height = 720,
                                                                 .frames = 1,
                                                                 .hidden_edges = {88, 88, 0, 0}}));
  REQUIRE(demuxer);
  const std::vector<DecodedFrame> frames = decode_all(*demuxer);
  REQUIRE(frames.size() == 1);
  CHECK(frames[0].height == 544);
  CHECK(frames[0].color.matrix == ColorMatrix::Bt709);
  const auto announced = track_color(demuxer->tracks()[0]);
  REQUIRE(announced);
  CHECK(announced->matrix == frames[0].color.matrix);
}

TEST_CASE("VideoDecoder: a Matroska whose display size is the whole picture's is not stretched",
          "[media][decoder][crop]") {
  // MKVToolNix leaves DisplayWidth and DisplayHeight at 64x48, square pixels: divided by the 56x36 shown,
  // they give 6:7.
  auto demuxer = Demuxer::open(test::require_clip(test::ClipSpec{.name = "hidden-edges-display.mkv",
                                                                 .frames = 1,
                                                                 .container_aspect = {6, 7},
                                                                 .hidden_edges = {8, 4, 6, 2}}));
  REQUIRE(demuxer);
  CHECK(demuxer->tracks()[0].width == 56);
  CHECK(demuxer->tracks()[0].sample_aspect == Rational{1, 1});
}

TEST_CASE("VideoDecoder: a stream of another size than the file announces keeps its edges",
          "[media][decoder][crop]") {
  const Parameters par = cropped_parameters(1920, 1080, {140, 140, 0, 0});
  const PictureCrop crop = container_crop(*par);
  const FramePtr frame(av_frame_alloc());
  frame->width = 1920;
  frame->height = 1080;
  ask_crop(*frame, crop, *par);
  CHECK(frame->crop_top == 140);
  CHECK(frame->crop_bottom == 140);
  const FramePtr other(av_frame_alloc());
  other->width = 1280;
  other->height = 720;
  ask_crop(*other, crop, *par);
  CHECK(other->crop_top == 0);
  CHECK(other->crop_bottom == 0);
}

TEST_CASE("shown_shape: the display size of the whole picture, or of what is shown",
          "[media][decoder][crop]") {
  const auto shape_in = [](int width, int height, AVRational read, AVRational stream,
                           std::array<std::uint32_t, 4> edges) {
    const Parameters par = cropped_parameters(width, height, edges);
    par->sample_aspect_ratio = stream;
    return av_q2d(shown_shape(read, *par));
  };
  const auto shape_of = [&shape_in](AVRational read, AVRational stream, std::array<std::uint32_t, 4> edges) {
    return shape_in(1280, 720, read, stream, edges);
  };
  constexpr AVRational kUnknown{0, 1};
  // 1280x720 divided by 1280x536 (MKVToolNix); 1280x536, as the standard has it.
  CHECK(shape_of({67, 90}, kUnknown, {92, 92, 0, 0}) == Catch::Approx(1.0));
  CHECK(shape_of({67, 90}, {1, 1}, {92, 92, 0, 0}) == Catch::Approx(1.0));
  CHECK(shape_of({1, 1}, {1, 1}, {92, 92, 0, 0}) == 1.0);
  // An edge of two lines: both readings are near square, the exact one is kept.
  CHECK(shape_of({718, 720}, {1, 1}, {2, 0, 0, 0}) == Catch::Approx(1.0));
  CHECK(shape_of({1, 1}, {1, 1}, {2, 0, 0, 0}) == 1.0);
  // Pixels that are not square: the stream's own shape tells the two apart, otherwise as mpv reads it.
  CHECK(shape_of({4, 3}, {4, 3}, {92, 92, 0, 0}) == Catch::Approx(4.0 / 3.0));
  CHECK(shape_of({4 * 67, 3 * 90}, {4, 3}, {92, 92, 0, 0}) == Catch::Approx(4.0 / 3.0));
  CHECK(shape_of({4 * 67, 3 * 90}, kUnknown, {92, 92, 0, 0}) == Catch::Approx(4.0 / 3.0));
  // 1440x1080 shown in 16:9, cut to three quarters of its height: read as square, or nearly, by chance.
  CHECK(shape_in(1440, 1080, {404, 405}, kUnknown, {136, 136, 0, 0}) == Catch::Approx(4.0 / 3.0));
  CHECK(shape_in(1440, 1080, {1, 1}, {4, 3}, {135, 135, 0, 0}) == Catch::Approx(4.0 / 3.0));
  // No display size in the file, and a stream that wrongly says 4:3: square, as without edges.
  CHECK(shape_of({1, 1}, {4, 3}, {92, 92, 0, 0}) == 1.0);
  // No edge hidden, or no shape: left alone.
  CHECK(shape_of({4, 3}, kUnknown, {0, 0, 0, 0}) == Catch::Approx(4.0 / 3.0));
  CHECK(shown_shape(kUnknown, *cropped_parameters(1280, 720, {92, 92, 0, 0})).num == 0);
}

TEST_CASE("container_crop: a request that leaves no picture is ignored", "[media][decoder][crop]") {
  const auto crop_of = [](std::array<std::uint32_t, 4> edges) {
    return container_crop(*cropped_parameters(1920, 1080, edges));
  };
  CHECK(crop_of({140, 140, 0, 0}) == PictureCrop{.top = 140, .bottom = 140});
  CHECK_FALSE(crop_of({0, 0, 0, 0}).any());
  CHECK_FALSE(crop_of({540, 540, 0, 0}).any());
  CHECK_FALSE(crop_of({0, 0, 0xFFFFFFFF, 0xFFFFFFFF}).any());
  CHECK_FALSE(crop_of({500, 500, 0, 0}).any());  // 1920x80: beyond the bounds of a video
  // What remains is even, or the export would refuse it.
  CHECK(crop_of({1, 0, 0, 1}) == PictureCrop{.top = 2, .right = 2});
}

TEST_CASE("VideoDecoder: B frames put back in order, exact pts at 24000/1001", "[media][decoder]") {
  const std::vector<DecodedFrame> frames = decode_all(test::bframes_clip());
  REQUIRE(frames.size() == 24);
  for (std::size_t n = 0; n < frames.size(); ++n) {
    const std::int64_t expected = av_rescale(static_cast<std::int64_t>(n) * 1001, 1'000'000, 24000);
    CHECK(frames[n].pts_us == expected);
    CHECK(test::frame_of_flat_luma(sample(frames[n], 0, 30, 20, 8)) == static_cast<int>(n));
  }
  CHECK(frames[1].duration_us == Catch::Approx(41708).margin(1));
}

TEST_CASE("VideoDecoder: damaged data loses frames, decoding goes on", "[media][decoder]") {
  // With frame threads, the error comes out on receive, mostly at end of stream; without threads, on send.
  // Both must finish the stream.
  const int threads = GENERATE(1, 0);
  const bool at_end = GENERATE(false, true);
  INFO("threads " << threads << (at_end ? ", damaged end" : ", damaged middle"));
  auto demuxer = Demuxer::open(test::require_clip(test::seek_clip()));
  REQUIRE(demuxer.has_value());
  auto decoder =
      VideoDecoder::open(demuxer->tracks()[0], {.attempts = {HwApi::Software}, .threads = threads});
  REQUIRE(decoder.has_value());
  int video = 0;
  int frames = 0;
  while (!decoder->drained()) {
    auto frame = decoder->receive();
    REQUIRE(frame.has_value());
    if (*frame) {
      ++frames;
      continue;
    }
    if (decoder->drained()) break;
    auto packet = demuxer->read();
    REQUIRE(packet.has_value());
    if (!*packet) {
      REQUIRE(decoder->send_end());
      continue;
    }
    if ((*packet)->track != 0) continue;
    ++video;
    const bool damaged = at_end ? video >= 29 : (video == 5 || video == 6);
    REQUIRE(decoder->send(damaged ? garbage(**packet) : **packet));
  }
  CHECK(decoder->data_errors() >= 1);
  CHECK(frames >= 24);
  CHECK(frames < 30);
}

TEST_CASE("VideoDecoder: a hardware decoder that fails mid-playback resumes in software",
          "[media][decoder]") {
  // Before the first image (the sent packets are replayed), in the middle of the first or second GOP
  // (replayed from its keyframe, images already shown dropped), on the third one's keyframe. On the keyframe,
  // the image held for its duration (held) comes from the previous GOP: the replay must start from the last
  // keyframe shown, not from the last one sent. Software resumes on one thread or on FFmpeg's.
  const int after = GENERATE(0, 5, 14, 20);
  const int threads = GENERATE(1, 0);
  INFO("failure at frame " << after << ", threads " << threads);
  test::ClipSpec clip = test::seek_clip();
  clip.name = "seek_bframes.mkv";
  clip.b_frames = 2;  // several packets sent before the first image
  const std::vector<DecodedFrame> clean = decode_all(clip);
  REQUIRE(clean.size() == 30);
  auto demuxer = Demuxer::open(test::require_clip(clip));
  REQUIRE(demuxer.has_value());
  auto decoder =
      VideoDecoder::open(demuxer->tracks()[0], {.attempts = {HwApi::Software}, .threads = threads});
  REQUIRE(decoder.has_value());
  REQUIRE(decoder->fail_as_hardware(HwApi::Vaapi, after, AVERROR(EIO)));
  CHECK(decoder->threads() == 1);
  const std::vector<DecodedFrame> frames = drain(*demuxer, *decoder);
  CHECK(decoder->api() == HwApi::Software);
  CHECK(decoder->threads() == (threads == 1 ? 1 : std::clamp(av_cpu_count(), 1, kAutoDecoderThreads)));
  REQUIRE(decoder->rejected().size() == 1);
  CHECK(decoder->rejected()[0].api == HwApi::Vaapi);
  // Each image once, in order, with the pixels of a decode in one go.
  REQUIRE(frames.size() == clean.size());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    INFO("frame " << i);
    CHECK(frames[i].pts_us == clean[i].pts_us);
    CHECK(sample(frames[i], 0, 0, 0, 8) == sample(clean[i], 0, 0, 0, 8));
  }
}

TEST_CASE("VideoDecoder: out-of-range options refused", "[media][decoder]") {
  auto demuxer = Demuxer::open(test::require_clip(test::full_clip()));
  REQUIRE(demuxer.has_value());
  const TrackInfo& video = demuxer->tracks()[0];
  const auto code = [&](const DecoderOptions& options) {
    auto decoder = VideoDecoder::open(video, options);
    return decoder ? std::optional<RefusalCode>() : std::optional(decoder.error().code);
  };
  CHECK(code(DecoderOptions{}) == RefusalCode::FieldOutOfRange);
  CHECK(code({.attempts = {HwApi::Software, HwApi::Software}}) == RefusalCode::FieldOutOfRange);
  CHECK(code({.attempts = {HwApi::Software}, .extra_hw_frames = 33}) == RefusalCode::FieldOutOfRange);
  CHECK(code({.attempts = {HwApi::Software}, .extra_hw_frames = -1}) == RefusalCode::FieldOutOfRange);
  CHECK(code({.attempts = {HwApi::Software}, .direct_surfaces = 33}) == RefusalCode::FieldOutOfRange);
  CHECK(code({.attempts = {HwApi::Software}, .direct_surfaces = -1}) == RefusalCode::FieldOutOfRange);
  CHECK(code({.attempts = {HwApi::Software}, .threads = 65}) == RefusalCode::FieldOutOfRange);
  CHECK(code(software()) == std::nullopt);
  auto audio = VideoDecoder::open(demuxer->tracks()[1], software());
  REQUIRE_FALSE(audio);
  CHECK(audio.error().code == RefusalCode::TrackUnavailable);
}

TEST_CASE("VideoDecoder: each discarded hardware attempt is named, software takes over", "[media][decoder]") {
  auto demuxer = Demuxer::open(test::require_clip(test::full_clip()));
  REQUIRE(demuxer.has_value());
  const TrackInfo& video = demuxer->tracks()[0];
  // Neither NVDEC nor VA-API has an FFV1 decoder: two refusals before any device. FFV1 is not a Vulkan Video
  // codec: without vulkan_compute, Vulkan refuses it too before any device, whether or not FFmpeg has
  // ffv1_vulkan (it depends on configure's glslc).
  const DecoderOptions options{.attempts = {HwApi::Cuda, HwApi::Vaapi, HwApi::Vulkan, HwApi::Software}};
  auto decoder = VideoDecoder::open(video, options);
  REQUIRE(decoder.has_value());
  CHECK(decoder->api() == HwApi::Software);
  REQUIRE(decoder->rejected().size() == 3);
  CHECK(decoder->rejected()[0].api == HwApi::Cuda);
  CHECK(decoder->rejected()[1].api == HwApi::Vaapi);
  CHECK(decoder->rejected()[2].api == HwApi::Vulkan);
  for (const Attempt& attempt : decoder->rejected()) {
    CHECK(attempt.why.code == RefusalCode::HwDecodeUnavailable);
    CHECK(attempt.why.detail.starts_with(name(attempt.api)));
  }
  CHECK(decoder->rejected()[2].why.detail.find("outside Vulkan Video") != std::string::npos);
}

TEST_CASE("VideoDecoder: FFV1 under Vulkan on option, decoded by the GPU or named software fallback",
          "[media][decoder][vulkan]") {
  // ffv1_vulkan (compute shaders) initializes at the first keyframe, in get_format, not at opening: the real
  // path can only be read once the stream is decoded, on the same decoder.
  auto demuxer = Demuxer::open(test::require_clip(test::full_clip()));
  REQUIRE(demuxer.has_value());
  auto decoder = VideoDecoder::open(demuxer->tracks()[0],
                                    {.attempts = {HwApi::Vulkan, HwApi::Software}, .vulkan_compute = true});
  REQUIRE(decoder.has_value());
  const std::vector<DecodedFrame> frames = drain(*demuxer, *decoder);
  REQUIRE(frames.size() == 30);
  const bool gpu = decoder->api() == HwApi::Vulkan;
  if (gpu) {
    CHECK(decoder->rejected().empty());
    CHECK(decoder->threads() == 1);
  } else {
    REQUIRE(decoder->rejected().size() == 1);
    CHECK(decoder->rejected()[0].api == HwApi::Vulkan);
    CHECK(decoder->rejected()[0].why.detail.starts_with("vulkan"));
    // Fallback before the first image: reopened in software on its threads, packets replayed.
    CHECK(decoder->threads() == std::clamp(av_cpu_count(), 1, kAutoDecoderThreads));
  }
  for (const DecodedFrame& frame : frames) {
    CHECK(frame.data->memory() == (gpu ? FrameMemory::Vulkan : FrameMemory::Host));
  }
}

TEST_CASE("VideoDecoder: without a software fallback, a named refusal lists the attempts",
          "[media][decoder]") {
  auto demuxer = Demuxer::open(test::require_clip(test::full_clip()));
  REQUIRE(demuxer.has_value());
  auto decoder = VideoDecoder::open(demuxer->tracks()[0], {.attempts = {HwApi::Cuda, HwApi::VideoToolbox}});
  REQUIRE_FALSE(decoder);
  CHECK(decoder.error().code == RefusalCode::DecoderUnavailable);
  CHECK(decoder.error().detail.find("cuda") != std::string::npos);
  CHECK(decoder.error().detail.find("videotoolbox") != std::string::npos);
}

TEST_CASE("VideoDecoder: a 4:4:4 Vulkan Video track goes to software without a GPU attempt (F28-03)",
          "[media][decoder]") {
  // Vulkan Video would keep its 4:4:4 or 4:2:2 images on the GPU, where no ingestion reads them; software
  // decoding converts them. The parameters of an HEVC RExt track, nothing to decode.
  AVCodecParameters* par = avcodec_parameters_alloc();
  REQUIRE(par != nullptr);
  par->codec_type = AVMEDIA_TYPE_VIDEO;
  par->codec_id = AV_CODEC_ID_HEVC;
  par->format = AV_PIX_FMT_YUV444P10LE;
  par->profile = AV_PROFILE_HEVC_REXT;
  par->width = 64;
  par->height = 48;
  auto copied = kirari::media::CodecParameters::copy_of(*par);
  avcodec_parameters_free(&par);
  REQUIRE(copied.has_value());
  TrackInfo track;
  track.index = 0;
  track.kind = kirari::media::TrackKind::Video;
  track.codec = "hevc";
  track.width = 64;
  track.height = 48;
  track.parameters = *copied;
  auto decoder = VideoDecoder::open(track, {.attempts = {HwApi::Vulkan, HwApi::Software}});
  REQUIRE(decoder.has_value());
  CHECK(decoder->api() == HwApi::Software);
  CHECK(decoder->rejected().empty());
}
