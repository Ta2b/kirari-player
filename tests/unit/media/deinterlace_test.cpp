// An interlaced image (two offset fields, combs every other line) comes out of bwdif without combs, in 1080i
// as in 480i, with its timestamp.
#include "media/deinterlace.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

using namespace kirari::media;

namespace {

// A bright square that advances 16 pixels per image: the bottom field shows it 8 pixels further.
FramePtr combed(int width, int height, int index) {
  FramePtr f(av_frame_alloc());
  f->width = width;
  f->height = height;
  f->format = AV_PIX_FMT_YUV420P;
  REQUIRE(av_frame_get_buffer(f.get(), 0) == 0);
  for (int y = 0; y < height; ++y) {
    const int left = (index * 16 + (y % 2) * 8) % (width / 2);
    for (int x = 0; x < width; ++x)
      f->data[0][y * f->linesize[0] + x] = x >= left && x < left + 64 ? 235 : 16;
  }
  for (int plane = 1; plane < 3; ++plane)
    for (int y = 0; y < height / 2; ++y)
      for (int x = 0; x < width / 2; ++x) f->data[plane][y * f->linesize[plane] + x] = 128;
  f->flags |= AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST;
  f->pts = index * 40'000;
  return f;
}

// The worst difference between two neighboring lines, relative to the square: combs bring it beyond 20.
double comb(const AVFrame& f) {
  double worst = 0.0;
  for (int y = 1; y + 1 < f.height; y += 2) {
    long sum = 0;
    for (int x = 0; x < f.width; ++x)
      sum += std::abs(f.data[0][y * f.linesize[0] + x] - f.data[0][(y - 1) * f.linesize[0] + x]);
    worst = std::max(worst, static_cast<double>(sum) / 64.0);  // relative to the square's width
  }
  return worst;
}

}  // namespace

TEST_CASE("bwdif removes the combing of an interlaced frame, 1080i and 480i", "[media][deinterlace]") {
  for (const auto& [width, height] : {std::pair{1920, 1080}, std::pair{720, 480}}) {
    CAPTURE(width, height);
    REQUIRE(comb(*combed(width, height, 3)) > 20.0);
    Deinterlacer deinterlacer;
    int out = 0;
    for (int i = 0; i < 6; ++i) {
      REQUIRE(deinterlacer.push(combed(width, height, i)));
      auto frame = deinterlacer.pull();
      REQUIRE(frame);
      if (!*frame) continue;
      CHECK((*frame)->pts == out * 40'000);
      CHECK(comb(**frame) < 20.0);
      ++out;
    }
    CHECK(deinterlacer.active());
    REQUIRE(deinterlacer.flush());
    while (true) {
      auto frame = deinterlacer.pull();
      REQUIRE(frame);
      if (!*frame) break;
      ++out;
    }
    CHECK(out == 6);
  }
}

namespace {

// A progressive image: the square at the position of image `index`, on all its lines.
void paint(AVFrame& f, int top_index, int bottom_index) {
  for (int y = 0; y < f.height; ++y) {
    const int index = y % 2 == 0 ? top_index : bottom_index;
    const int left = (index * 16) % (f.width / 2);
    for (int x = 0; x < f.width; ++x)
      f.data[0][y * f.linesize[0] + x] = x >= left && x < left + 64 ? 235 : 16;
  }
  for (int plane = 1; plane < 3; ++plane)
    for (int y = 0; y < f.height / 2; ++y)
      for (int x = 0; x < f.width / 2; ++x) f.data[plane][y * f.linesize[plane] + x] = 128;
}

FramePtr woven(int top_index, int bottom_index, int n) {
  FramePtr f(av_frame_alloc());
  f->width = 720;
  f->height = 480;
  f->format = AV_PIX_FMT_YUV420P;
  REQUIRE(av_frame_get_buffer(f.get(), 0) == 0);
  paint(*f, top_index, bottom_index);
  f->flags |= AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST;
  f->pts = n * 1'001'000LL / 30;  // 29,97 i/s
  f->duration = 1'001'000LL / 30;
  return f;
}

// The 3:2 telecine of `sources` images: fields A A, B B B, C C, D D D… sewn two by two (top, bottom).
std::vector<FramePtr> telecined(int sources) {
  std::vector<int> fields;  // the source image of each field, alternating top, bottom
  for (int i = 0; i < sources; ++i) fields.insert(fields.end(), i % 2 == 0 ? 2 : 3, i);
  std::vector<FramePtr> frames;
  for (std::size_t f = 0; f + 1 < fields.size(); f += 2)
    frames.push_back(woven(fields[f], fields[f + 1], static_cast<int>(frames.size())));
  return frames;
}

int square_index(const AVFrame& f, int y) {
  for (int x = 0; x < f.width; ++x)
    if (f.data[0][y * f.linesize[0] + x] > 128) return x / 16;
  return -1;
}

std::vector<FramePtr> run(Deinterlacer& deinterlacer, std::vector<FramePtr> frames) {
  std::vector<FramePtr> out;
  for (FramePtr& frame : frames) {
    REQUIRE(deinterlacer.push(std::move(frame)));
    while (true) {
      auto next = deinterlacer.pull();
      REQUIRE(next);
      if (!*next) break;
      out.push_back(std::move(*next));
    }
  }
  REQUIRE(deinterlacer.flush());
  while (true) {
    auto next = deinterlacer.pull();
    REQUIRE(next);
    if (!*next) break;
    out.push_back(std::move(*next));
  }
  return out;
}

}  // namespace

TEST_CASE("3:2 telecine at 29.97: the original frames, whole and in order", "[media][deinterlace]") {
  const std::vector<FramePtr> input = telecined(20);  // 50 fields, 25 interlaced images
  REQUIRE(input.size() == 25);
  Deinterlacer deinterlacer(FieldMode::InverseTelecine);
  std::vector<FramePtr> frames;
  for (const FramePtr& f : input) frames.emplace_back(av_frame_clone(f.get()));
  const std::vector<FramePtr> out = run(deinterlacer, std::move(frames));
  // decimate keeps 4 images out of 5: 20 images, each a whole source image, none duplicated.
  REQUIRE(out.size() == 20);
  int previous = -1;
  for (std::size_t i = 0; i < out.size(); ++i) {
    CAPTURE(i);
    const int top = square_index(*out[i], 100);
    CHECK(top == square_index(*out[i], 101));  // both fields come from the same image
    CHECK(comb(*out[i]) < 20.0);
    CHECK(top > previous);
    previous = top;
    if (i > 0) CHECK(out[i]->pts - out[i - 1]->pts == Catch::Approx(41'708).margin(2));
    CHECK(out[i]->duration == 41'708);
  }
}

// decimate rewrites the timestamps as first pts + n × 1001/24000: a gap in the source (lost TS packets,
// concatenated VOBs) would vanish and the image would run ahead of the sound (F28-02). The source's
// timestamps stay authoritative as soon as they drift from decimate's by more than one image.
TEST_CASE("telecine: a timestamp gap survives decimate", "[media][deinterlace]") {
  std::vector<FramePtr> input = telecined(40);  // 50 interlaced images
  REQUIRE(input.size() == 50);
  constexpr std::int64_t kGapUs = 10'000'000;
  for (std::size_t i = 25; i < input.size(); ++i) input[i]->pts += kGapUs;
  const std::int64_t last_in = input.back()->pts;
  Deinterlacer deinterlacer(FieldMode::InverseTelecine);
  const std::vector<FramePtr> out = run(deinterlacer, std::move(input));
  REQUIRE(out.size() >= 38);
  CHECK(out.front()->pts == 0);
  std::int64_t widest = 0;
  for (std::size_t i = 1; i < out.size(); ++i) {
    CAPTURE(i);
    CHECK(out[i]->pts > out[i - 1]->pts);
    widest = std::max(widest, out[i]->pts - out[i - 1]->pts);
  }
  CHECK(widest > kGapUs);
  CHECK(widest < kGapUs + 2 * 41'708);
  // The end stays on the source's clock, within one image.
  CHECK(std::abs(out.back()->pts - last_in) <= 41'708);
}

// fieldmatch only matches 8-bit images: a 10-bit source keeps its depth through the matching on an 8-bit
// copy (F28-05).
TEST_CASE("telecine: a 10-bit source keeps its 10 bits", "[media][deinterlace]") {
  std::vector<FramePtr> input;
  for (const FramePtr& eight : telecined(20)) {
    FramePtr deep(av_frame_alloc());
    deep->width = eight->width;
    deep->height = eight->height;
    deep->format = AV_PIX_FMT_YUV420P10LE;
    REQUIRE(av_frame_get_buffer(deep.get(), 0) == 0);
    REQUIRE(av_frame_copy_props(deep.get(), eight.get()) == 0);
    for (int plane = 0; plane < 3; ++plane) {
      const int h = plane == 0 ? eight->height : eight->height / 2;
      const int w = plane == 0 ? eight->width : eight->width / 2;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          reinterpret_cast<std::uint16_t*>(deep->data[plane] + y * deep->linesize[plane])[x] =
              static_cast<std::uint16_t>(eight->data[plane][y * eight->linesize[plane] + x] * 4 + 1);
    }
    input.push_back(std::move(deep));
  }
  Deinterlacer deinterlacer(FieldMode::InverseTelecine);
  const std::vector<FramePtr> out = run(deinterlacer, std::move(input));
  REQUIRE(out.size() == 20);
  for (const FramePtr& frame : out) {
    CHECK(frame->format == AV_PIX_FMT_YUV420P10LE);
    // The low bits of the source (the +1) survive: no round trip through 8 bits.
    const auto luma = reinterpret_cast<const std::uint16_t*>(frame->data[0] + 100 * frame->linesize[0]);
    CHECK((luma[700] == 16 * 4 + 1 || luma[700] == 235 * 4 + 1));
  }
}

TEST_CASE("bwdif renders the kept frame when the size changes", "[media][deinterlace]") {
  std::vector<FramePtr> frames;
  for (int i = 0; i < 5; ++i) frames.push_back(combed(720, 480, i));
  for (int i = 5; i < 10; ++i) frames.push_back(combed(1920, 1080, i));
  Deinterlacer deinterlacer;
  const std::vector<FramePtr> out = run(deinterlacer, std::move(frames));
  REQUIRE(out.size() == 10);
  for (std::size_t i = 0; i < out.size(); ++i) CHECK(out[i]->pts == static_cast<std::int64_t>(i) * 40'000);
  CHECK(out[4]->width == 720);
  CHECK(out[5]->width == 1920);
}

TEST_CASE("bwdif keeps the guessed timestamp of a frame without pts", "[media][deinterlace]") {
  std::vector<FramePtr> frames;
  for (int i = 0; i < 4; ++i) {
    FramePtr f = combed(720, 480, i);
    f->best_effort_timestamp = f->pts;
    f->pts = AV_NOPTS_VALUE;
    frames.push_back(std::move(f));
  }
  Deinterlacer deinterlacer;
  const std::vector<FramePtr> out = run(deinterlacer, std::move(frames));
  REQUIRE(out.size() == 4);
  for (std::size_t i = 0; i < out.size(); ++i) {
    CHECK(out[i]->pts == static_cast<std::int64_t>(i) * 40'000);
    CHECK(out[i]->best_effort_timestamp == out[i]->pts);
  }
}

namespace {

// Oblique stripes that advance 4 pixels per image, progressive, placed in an image marked interlaced: both
// fields are from the same instant (2:2 from a PAL DVD, progressive MBAFF).
FramePtr progressive_in_two_fields(int n) {
  FramePtr f(av_frame_alloc());
  f->width = 352;
  f->height = 288;
  f->format = AV_PIX_FMT_YUV420P;
  REQUIRE(av_frame_get_buffer(f.get(), 0) == 0);
  for (int y = 0; y < f->height; ++y) {
    for (int x = 0; x < f->width; ++x) {
      const int u = (x + y + 4 * n) % 32;
      f->data[0][y * f->linesize[0] + x] =
          static_cast<std::uint8_t>(30 + (u < 16 ? u * 12 : (32 - u) * 12) + (y / 8 % 4) * 5);
    }
  }
  for (int plane = 1; plane < 3; ++plane)
    for (int y = 0; y < f->height / 2; ++y)
      for (int x = 0; x < f->width / 2; ++x) f->data[plane][y * f->linesize[plane] + x] = 128;
  f->flags |= AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST;
  f->pts = n * 40'000;
  return f;
}

double squared_error(const AVFrame& a, const AVFrame& b) {
  double total = 0.0;
  for (int y = 0; y < a.height; ++y)
    for (int x = 0; x < a.width; ++x) {
      const double d = a.data[0][y * a.linesize[0] + x] - b.data[0][y * b.linesize[0] + x];
      total += d * d;
    }
  return total / (a.width * a.height);
}

double error_against_source(Deinterlacer& deinterlacer) {
  std::vector<FramePtr> frames;
  for (int n = 0; n < 25; ++n) frames.push_back(progressive_in_two_fields(n));
  const std::vector<FramePtr> out = run(deinterlacer, std::move(frames));
  REQUIRE(out.size() == 25);
  double total = 0.0;
  for (std::size_t i = 2; i < out.size(); ++i) {  // the graph's startup set aside
    const FramePtr source = progressive_in_two_fields(static_cast<int>(out[i]->pts / 40'000));
    total += squared_error(*out[i], *source);
  }
  return total / static_cast<double>(out.size() - 2);
}

}  // namespace

// Fields from the same instant do not lose half their vertical resolution. Measured outside the repository on
// this pattern: bwdif alone 39.9 dB, fieldmatch then bwdif without loss.
TEST_CASE("Fields of the same instant: fieldmatch weaves them back, bwdif alone interpolates them",
          "[media][deinterlace]") {
  Deinterlacer plain(FieldMode::Deinterlace);
  Deinterlacer matched(FieldMode::MatchFields);
  const double plain_error = error_against_source(plain);
  const double matched_error = error_against_source(matched);
  CAPTURE(plain_error, matched_error);
  CHECK(plain_error > 1.0);
  CHECK(matched_error < plain_error / 4.0);
}
