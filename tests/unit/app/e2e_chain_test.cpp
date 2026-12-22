// The shipped chain end to end, under software Vulkan: a synthetic SPAN ×2 and RIFE (written here, without a
// binary file), the stage layout and the correct image; and the colour matrix the stream announces, BT.601
// against BT.709. Hidden ([.e2e]) like the player's other cases.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "clip_writer.h"
#include "core/utf8_path.h"
#include "e2e_util.h"
#include "media/demuxer.h"
#include "media/video_decoder.h"
#include "onnx_builder.h"

namespace {

using namespace kirari::e2e;  // NOLINT(google-build-using-namespace)
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;
using kirari::lower::test::tensor_f16;
namespace onnx = kirari::lower::onnx;

void write_model(const fs::path& path, const ModelBuilder& model) {
  const std::string bytes = model.model().str();
  std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// The graphs in FP16, like the shipped models: the chain gives them F16 tensors. An identity SPAN ×2: each
// pixel copied onto its four sub-pixels (1×1 Conv to 12 planes, then DepthToSpace in CRD, like the real
// SPAN).
void write_span(const fs::path& path) {
  ModelBuilder m;
  m.input("input", {1, 3, -1, -1}, onnx::kFloat16);
  std::vector<float> w(12 * 3, 0.0F);
  for (int c = 0; c < 3; ++c) {
    for (int k = 0; k < 4; ++k) w[static_cast<std::size_t>((c * 4 + k) * 3 + c)] = 1.0F;
  }
  m.initializer(tensor_f16("w", {12, 3, 1, 1}, w))
      .initializer(tensor_f16("b", {12}, std::vector<float>(12, 0.0F)));
  m.node("Conv", {"input", "w", "b"}, {"c"});
  m.node("DepthToSpace", {"c"}, {"output"}, {attr_int("blocksize", 2), attr_string("mode", "CRD")});
  m.output("output", onnx::kFloat16);
  write_model(path, m);
}

// A RIFE v2 (7 planes: two frames and the instant) that returns the average of the two frames: on a still
// shot, the interpolated frame is the source.
void write_rife(const fs::path& path) {
  ModelBuilder m;
  m.input("input", {1, 7, -1, -1}, onnx::kFloat16);
  std::vector<float> w(3 * 7, 0.0F);
  for (int c = 0; c < 3; ++c) {
    w[static_cast<std::size_t>(c * 7 + c)] = 0.5F;
    w[static_cast<std::size_t>(c * 7 + 3 + c)] = 0.5F;
  }
  m.initializer(tensor_f16("w", {3, 7, 1, 1}, w))
      .initializer(tensor_f16("b", {3}, std::vector<float>(3, 0.0F)));
  m.node("Conv", {"input", "w", "b"}, {"output"});
  m.output("output", onnx::kFloat16);
  write_model(path, m);
}

// The mean absolute difference between two captures, over the band the playback bar does not cover.
double band_difference(const Picture& a, const Picture& b) {
  if (a.width != b.width || a.height != b.height) return 255.0;
  double sum = 0;
  int count = 0;
  for (int y = a.height * 30 / 100; y < a.height * 45 / 100; ++y) {
    for (int x = a.width * 3 / 8; x < a.width * 5 / 8; ++x) {
      for (int c = 0; c < 3; ++c) {
        const std::size_t at =
            (static_cast<std::size_t>(y) * static_cast<std::size_t>(a.width) + static_cast<std::size_t>(x)) *
                3 +
            static_cast<std::size_t>(c);
        sum += std::abs(static_cast<int>(a.rgb[at]) - static_cast<int>(b.rgb[at]));
        ++count;
      }
    }
  }
  return count > 0 ? sum / count : 255.0;
}

// The largest number of interpolated frames in the log's "RIFE ×2: N pairs, M interpolated" lines.
int most_interpolated(const std::string& output) {
  int most = 0;
  for (std::size_t at = output.find(" interpolated"); at != std::string::npos;
       at = output.find(" interpolated", at + 1)) {
    std::size_t from = at;
    while (from > 0 && output[from - 1] >= '0' && output[from - 1] <= '9') --from;
    if (from < at) most = std::max(most, std::stoi(output.substr(from, at - from)));
  }
  return most;
}

// The luma at the centre of each picture of an exported file (FFV1, 10 bits), in 8-bit levels.
std::vector<double> centre_lumas(const fs::path& file) {
  namespace media = kirari::media;
  std::vector<double> lumas;
  auto demuxer = media::Demuxer::open(file);
  REQUIRE(demuxer);
  auto decoder = media::VideoDecoder::open(demuxer->tracks()[0], {.attempts = {media::HwApi::Software}});
  REQUIRE(decoder);
  while (!decoder->drained()) {
    auto frame = decoder->receive();
    REQUIRE(frame);
    if (*frame) {
      const kirari::DecodedFrame& picture = **frame;
      REQUIRE(picture.format == kirari::PixelFormat::Yuv420p10);
      const auto luma = picture.data->host_plane(0);
      const std::size_t at = static_cast<std::size_t>(picture.height / 2) * picture.data->host_stride(0) +
                             static_cast<std::size_t>(picture.width / 2) * 2;
      lumas.push_back((std::to_integer<int>(luma[at]) + 256 * std::to_integer<int>(luma[at + 1])) / 4.0);
      continue;
    }
    if (decoder->drained()) break;
    auto packet = demuxer->read();
    REQUIRE(packet);
    if (!*packet)
      REQUIRE(decoder->send_end());
    else if ((*packet)->track == 0)
      REQUIRE(decoder->send(**packet));
  }
  return lumas;
}

kirari::media::test::ClipSpec plain_clip(std::string name) {
  return {.name = std::move(name),
          .width = 320,
          .height = 180,
          .frames = 50,
          .shot_frames = 50,
          .shot_lumas = {200}};
}

std::vector<std::string> base_args(const fs::path& clip, const fs::path& dir, const fs::path& snapshot) {
  return {"play",
          kirari::core::to_utf8(clip),
          "--software-gpu",
          "--mute",
          "--no-resume",
          "--window=640x360",
          "--seconds=2",
          "--data-dir=" + kirari::core::to_utf8(dir / "reglages"),
          "--snapshot=" + kirari::core::to_utf8(snapshot),
          "--snapshot-at=1.5"};
}

}  // namespace

TEST_CASE("End to end: synthetic SPAN ×2 and RIFE ×2 under Vulkan, the bare chain's frame", "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip(plain_clip("e2e-chain.mkv"));
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-chain");
  const fs::path source = alone(*clip, dir);
  const fs::path span = dir / "span_identite.onnx";
  const fs::path rife = dir / "rife_mean.onnx";
  write_span(span);
  write_rife(rife);
  // The bare chain (neither SPAN nor RIFE): the reference.
  std::vector<std::string> bare = base_args(source, dir, dir / "bare.ppm");
  bare.insert(bare.end(), {"--no-upscale", "--rife=0"});
  const Run reference = run_player(bare);
  INFO(reference.output);
  REQUIRE(reference.code == 0);
  // The shipped chain: SPAN then RIFE ×2, at a fixed factor (not Auto, which follows Xvfb's screen). The
  // first launch builds the engines (the capture may land on the preparation screen), the second reads them
  // from the cache and captures playback.
  const std::vector<std::string> engines = {"--model=" + kirari::core::to_utf8(span),
                                            "--rife-model=" + kirari::core::to_utf8(rife), "--rife=2"};
  for (const char* name : {"construction.ppm", "chain.ppm"}) {
    std::vector<std::string> full = base_args(source, dir, dir / name);
    full.insert(full.end(), engines.begin(), engines.end());
    const Run chain = run_player(full);
    INFO(chain.output);
    REQUIRE(chain.code == 0);
    // Both stages ran, without a fallback: SPAN loaded, RIFE counted (a still shot: held drawings).
    CHECK(chain.output.find("engine SPAN") != std::string::npos);
    CHECK(chain.output.find("RIFE ×2:") != std::string::npos);
    CHECK(chain.output.find("refused after preparation") == std::string::npos);
  }
  // An identity SPAN and a RIFE that averages two equal frames: the image is the bare chain's, within the
  // 8-bit render's rounding (and the final scaling filter, which starts from an image twice as large).
  const Picture expected = read_ppm(dir / "bare.ppm");
  const Picture got = read_ppm(dir / "chain.ppm");
  REQUIRE(expected.width > 0);
  REQUIRE(got.width == expected.width);
  CHECK(band_difference(expected, got) < 3.0);
  // An image that changes at every frame (MPEG-4, its own luma for each): RIFE interpolates pairs.
  kirari::media::test::ClipSpec moving{.name = "e2e-chain-motion.mkv",
                                       .codec = kirari::media::test::VideoCodec::Mpeg4,
                                       .width = 320,
                                       .height = 180,
                                       .frames = 50};
  const auto moving_clip = kirari::media::test::write_clip(moving);
  REQUIRE(moving_clip);
  std::vector<std::string> args = base_args(alone(*moving_clip, dir), dir, dir / "motion.ppm");
  args.insert(args.end(), engines.begin(), engines.end());
  const Run run = run_player(args);
  INFO(run.output);
  REQUIRE(run.code == 0);
  CHECK(most_interpolated(run.output) > 0);
}

// Two shots 26 levels of luma apart: under the threshold of RIFE's own measurement, a cut for the
// pre-analysis. Without its shots, the export blends the two shots at each cut, where playback does not.
TEST_CASE("End to end: the export cuts where the pre-analysis does", "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip({.name = "e2e-export-cuts.mkv",
                                                     .width = 320,
                                                     .height = 180,
                                                     .frames = 48,
                                                     .frame_rate = {24, 1},
                                                     .shot_frames = 12,
                                                     .shot_lumas = {60, 86}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-export-cuts");
  const fs::path rife = dir / "rife_mean.onnx";
  write_rife(rife);
  const fs::path exported = dir / "out" / "export.mkv";
  fs::create_directories(exported.parent_path());
  std::vector<std::string> args = base_args(alone(*clip, dir), dir, dir / "after.ppm");
  args.insert(args.end(), {"--no-upscale", "--rife=2", "--rife-model=" + kirari::core::to_utf8(rife),
                           "--keys=0.5:export-lossless=" + kirari::core::to_utf8(exported)});
  const Run run = run_player(args);
  INFO(run.output);
  REQUIRE(run.code == 0);
  REQUIRE(fs::exists(exported));
  const std::vector<double> lumas = centre_lumas(exported);
  REQUIRE(lumas.size() >= 95);
  // Twelve source pictures a shot, doubled: the middle of the first two shots, then each picture is one or
  // the other, none a blend of both.
  const double first = lumas[12];
  const double second = lumas[36];
  REQUIRE(std::abs(second - first) > 2.0);
  CAPTURE(lumas);
  CHECK(std::ranges::count_if(lumas, [&](double luma) {
          return std::abs(luma - first) > 0.5 && std::abs(luma - second) > 0.5;
        }) == 0);
}

TEST_CASE("End to end: a BT.601 stream renders in BT.601, not in BT.709", "[.e2e][app]") {
  const fs::path dir = fresh_dir("kirari-e2e-matrix");
  kirari::media::test::ClipSpec bt709 = plain_clip("e2e-bt709.mkv");
  bt709.color = {.primaries = AVCOL_PRI_BT709,
                 .transfer = AVCOL_TRC_BT709,
                 .matrix = AVCOL_SPC_BT709,
                 .range = AVCOL_RANGE_MPEG};
  kirari::media::test::ClipSpec bt601 = plain_clip("e2e-bt601.mkv");
  bt601.color = {.primaries = AVCOL_PRI_SMPTE170M,
                 .transfer = AVCOL_TRC_SMPTE170M,
                 .matrix = AVCOL_SPC_SMPTE170M,
                 .range = AVCOL_RANGE_MPEG};
  const auto clip709 = kirari::media::test::write_clip(bt709);
  const auto clip601 = kirari::media::test::write_clip(bt601);
  REQUIRE(clip709);
  REQUIRE(clip601);
  // Each clip in its own folder: side by side, one would be the other's next episode, and the "Next episode"
  // card would cover the measured area.
  fs::create_directories(dir / "709");
  fs::create_directories(dir / "601");
  std::vector<std::string> args709 = base_args(alone(*clip709, dir / "709"), dir, dir / "709.ppm");
  args709.insert(args709.end(), {"--no-upscale", "--rife=0", "--sdr"});
  const Run run709 = run_player(args709);
  INFO(run709.output);
  REQUIRE(run709.code == 0);
  std::vector<std::string> args601 = base_args(alone(*clip601, dir / "601"), dir, dir / "601.ppm");
  args601.insert(args601.end(), {"--no-upscale", "--rife=0", "--sdr"});
  const Run run601 = run_player(args601);
  INFO(run601.output);
  REQUIRE(run601.code == 0);
  const Picture a = read_ppm(dir / "709.ppm");
  const Picture b = read_ppm(dir / "601.ppm");
  REQUIRE(a.width >= 16);
  REQUIRE(a.height >= 16);
  REQUIRE(b.width == a.width);
  REQUIRE(b.height == a.height);
  // The same YUV (plane 0's pale green): in BT.709, RGB about 155, 238, 151; in BT.601, 161, 253, 154. Green
  // moves by about fifteen: an ignored matrix (both rendered in 709) leaves it at 0. On the flat area, the
  // average makes the measurement independent of the dither phase.
  std::array<int, 2> delta{};
  for (int y = a.height * 3 / 8 - 4; y <= a.height * 3 / 8 + 4; ++y) {
    for (int x = a.width / 2 - 4; x <= a.width / 2 + 4; ++x) {
      const auto pixel =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(a.width) + static_cast<std::size_t>(x)) * 3;
      for (std::size_t c = 0; c < delta.size(); ++c)
        delta[c] += static_cast<int>(b.rgb[pixel + c]) - static_cast<int>(a.rgb[pixel + c]);
    }
  }
  constexpr int area = 9 * 9;
  CHECK(delta[1] >= 8 * area);
  CHECK(delta[1] <= 22 * area);
  CHECK(delta[0] >= 2 * area);
  CHECK(delta[0] <= 12 * area);
}
