// An export's encoder choice: the order follows the render GPU, H.264 in 8 bits, FFV1 alone lossless, the
// reduced option set always included in the full set, and each quality option known to the encoder built.
#include "export/encoder_choice.h"

#include <algorithm>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
}

namespace kirari::exporter {
namespace {

std::vector<std::string> names(const std::vector<EncoderCandidate>& candidates) {
  std::vector<std::string> out;
  out.reserve(candidates.size());
  for (const EncoderCandidate& c : candidates) out.push_back(c.name);
  return out;
}

bool has(const std::vector<EncoderOption>& options, const std::string& key, const std::string& value) {
  return std::ranges::find(options, EncoderOption{.key = key, .value = value}) != options.end();
}

constexpr GpuVendor kVendors[] = {GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Intel, GpuVendor::Apple,
                                  GpuVendor::Other};

}  // namespace

TEST_CASE("Encoder: the vendor of a PCI identifier", "[export]") {
  CHECK(vendor_of(0x10DE) == GpuVendor::Nvidia);
  CHECK(vendor_of(0x1002) == GpuVendor::Amd);
  CHECK(vendor_of(0x1022) == GpuVendor::Amd);
  CHECK(vendor_of(0x8086) == GpuVendor::Intel);
  CHECK(vendor_of(0x106B) == GpuVendor::Apple);
  CHECK(vendor_of(0x13B5) == GpuVendor::Other);
}

TEST_CASE("Encoder: the render GPU's first", "[export]") {
  CHECK(names(encoder_candidates(Codec::Hevc, Quality::VeryHigh, GpuVendor::Nvidia)).front() == "hevc_nvenc");
  CHECK(names(encoder_candidates(Codec::Hevc, Quality::VeryHigh, GpuVendor::Amd)).front() == "hevc_vulkan");
  CHECK(names(encoder_candidates(Codec::Hevc, Quality::VeryHigh, GpuVendor::Intel)).front() == "hevc_qsv");
  CHECK(names(encoder_candidates(Codec::Hevc, Quality::VeryHigh, GpuVendor::Apple)).front() ==
        "hevc_videotoolbox");
  CHECK(names(encoder_candidates(Codec::Av1, Quality::High, GpuVendor::Nvidia)).front() == "av1_nvenc");
  CHECK(names(encoder_candidates(Codec::H264, Quality::High, GpuVendor::Amd)).front() == "h264_vulkan");
  CHECK(names(encoder_candidates(Codec::Hevc, Quality::High, GpuVendor::Amd))[1] == "hevc_amf");
}

TEST_CASE("Encoder: on an Intel, Vulkan Video before Quick Sync on the render device", "[export]") {
  const std::vector<std::string> shared =
      names(encoder_candidates(Codec::Hevc, Quality::High, GpuVendor::Intel, true));
  REQUIRE(shared.size() >= 2);
  CHECK(shared[0] == "hevc_vulkan");
  CHECK(shared[1] == "hevc_qsv");
  // Without the render device, Vulkan Video would read back each image like Quick Sync: Quick Sync first.
  CHECK(names(encoder_candidates(Codec::Hevc, Quality::High, GpuVendor::Intel, false)).front() == "hevc_qsv");
  // The other vendors do not change order.
  for (const GpuVendor vendor : {GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Apple, GpuVendor::Other}) {
    CHECK(names(encoder_candidates(Codec::Hevc, Quality::High, vendor, true)) ==
          names(encoder_candidates(Codec::Hevc, Quality::High, vendor, false)));
  }
  // AV1 has no Quick Sync: Vulkan Video first too.
  CHECK(names(encoder_candidates(Codec::Av1, Quality::High, GpuVendor::Intel, true)).front() == "av1_vulkan");
}

TEST_CASE("Encoder: NVENC reads CUDA memory, VA-API and Vulkan Video load their surfaces", "[export]") {
  for (const EncoderCandidate& c : encoder_candidates(Codec::Hevc, Quality::High, GpuVendor::Amd)) {
    if (c.name == "hevc_vaapi")
      CHECK(c.upload == Upload::Vaapi);
    else if (c.name == "hevc_vulkan")
      CHECK(c.upload == Upload::Vulkan);
    else if (c.name == "hevc_nvenc")
      CHECK(c.upload == Upload::Cuda);
    else
      CHECK(c.upload == Upload::Host);
  }
}

TEST_CASE("Encoder: 10-bit except H.264, no AV1 through Quick Sync or VideoToolbox", "[export]") {
  for (const GpuVendor vendor : kVendors) {
    for (const EncoderCandidate& c : encoder_candidates(Codec::Hevc, Quality::High, vendor)) CHECK(c.ten_bit);
    for (const EncoderCandidate& c : encoder_candidates(Codec::H264, Quality::High, vendor))
      CHECK_FALSE(c.ten_bit);
    for (const EncoderCandidate& c : encoder_candidates(Codec::Av1, Quality::High, vendor)) {
      CHECK(c.name != "av1_qsv");
      CHECK(c.name != "av1_videotoolbox");
    }
  }
}

TEST_CASE("Encoder: lossless, FFV1 alone, whatever the GPU", "[export]") {
  for (const GpuVendor vendor : kVendors) {
    const std::vector<EncoderCandidate> candidates =
        encoder_candidates(Codec::Lossless, Quality::VeryHigh, vendor);
    REQUIRE(candidates.size() == 1);
    CHECK(candidates.front().name == "ffv1");
    CHECK(candidates.front().upload == Upload::Host);
  }
}

TEST_CASE("Encoder: always at least one candidate, each with options", "[export]") {
  for (int codec = 0; codec < kCodecCount; ++codec) {
    for (int quality = 0; quality < kQualityCount; ++quality) {
      for (const GpuVendor vendor : kVendors) {
        const auto candidates =
            encoder_candidates(static_cast<Codec>(codec), static_cast<Quality>(quality), vendor);
        REQUIRE_FALSE(candidates.empty());
        for (const EncoderCandidate& c : candidates) {
          CHECK_FALSE(c.name.empty());
          CHECK_FALSE(c.label.empty());
          CHECK_FALSE(c.options.empty());
          CHECK_FALSE(c.fallback.empty());
        }
      }
    }
  }
}

TEST_CASE("Encoder: NVENC, quantization and passes by quality", "[export]") {
  const EncoderCandidate best = encoder_candidates(Codec::Hevc, Quality::VeryHigh, GpuVendor::Nvidia).front();
  CHECK(has(best.options, "cq", "17"));
  CHECK(has(best.options, "multipass", "qres"));
  CHECK(has(best.options, "temporal-aq", "1"));
  // The reduced set keeps rate control, without the temporal AQ an old GPU refuses.
  CHECK(has(best.fallback, "cq", "17"));
  CHECK_FALSE(has(best.fallback, "temporal-aq", "1"));
  for (const EncoderOption& option : best.fallback) CHECK(has(best.options, option.key, option.value));

  const EncoderCandidate standard =
      encoder_candidates(Codec::Hevc, Quality::Standard, GpuVendor::Nvidia).front();
  CHECK(has(standard.options, "cq", "24"));
  CHECK_FALSE(has(standard.options, "multipass", "qres"));
}

TEST_CASE("Encoder: NVENC, Ada and Blackwell options tried first", "[export]") {
  const EncoderCandidate best = encoder_candidates(Codec::Hevc, Quality::VeryHigh, GpuVendor::Nvidia).front();
  REQUIRE(best.recent.size() == 2);
  // UHQ first, then Ada alone: a UHQ refusal keeps the lookahead and the temporal filter.
  CHECK(has(best.recent[0], "tune", "uhq"));
  CHECK_FALSE(has(best.recent[1], "tune", "uhq"));
  for (const auto& recent : best.recent) {
    CHECK(has(recent, "lookahead_level", "3"));
    CHECK(has(recent, "tf_level", "4"));
    CHECK(has(recent, "bf", "4"));  // the temporal filter wants 4 B-frames
  }
  CHECK_FALSE(has(best.options, "tf_level", "4"));

  const EncoderCandidate h264 = encoder_candidates(Codec::H264, Quality::VeryHigh, GpuVendor::Nvidia).front();
  REQUIRE(h264.recent.size() == 1);
  CHECK(has(h264.recent[0], "lookahead_level", "3"));
  CHECK_FALSE(has(h264.recent[0], "tf_level", "4"));

  const EncoderCandidate high = encoder_candidates(Codec::Av1, Quality::High, GpuVendor::Nvidia).front();
  REQUIRE(high.recent.size() == 1);
  CHECK(has(high.recent[0], "tf_level", "4"));

  CHECK(encoder_candidates(Codec::Hevc, Quality::High, GpuVendor::Amd).front().recent.empty());
}

TEST_CASE("Encoder: labels", "[export]") {
  CHECK(label(Codec::Hevc) == "HEVC 10-bit");
  CHECK(label(Codec::Lossless) == "FFV1 4:2:0 10-bit, lossless codec");
  CHECK(label(Quality::VeryHigh) == "Very high");
  CHECK(label(Quality::Standard) == "Standard");
}

// E41-04: an encoder that does not know a rate-control option would encode at its default bitrate; such an
// option fails the attempt, the others are only reported.
TEST_CASE("Encoder: the options that set the quality are told apart", "[export]") {
  for (const char* key : {"cq", "crf", "qp", "global_quality", "rc", "rc_mode", "rate_control"})
    CHECK(sets_quality(key));
  for (const char* key : {"tune", "preset", "multipass", "tf_level", "lookahead_level", "spatial-aq", "bf"})
    CHECK_FALSE(sets_quality(key));
  // The hardware encoders of the GPU vendors set their quality explicitly: the rule has something to guard.
  for (const GpuVendor vendor : {GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Intel}) {
    const EncoderCandidate first = encoder_candidates(Codec::Hevc, Quality::VeryHigh, vendor).front();
    CHECK(std::ranges::any_of(first.options, [](const EncoderOption& o) { return sets_quality(o.key); }));
  }
}

// F41-07: mfenc.c sends `quality` to AVEncCommonQuality and `global_quality` to AVEncVideoEncodeQP, a
// quantizer.
TEST_CASE("Encoder: Media Foundation sets its quality, not a quantizer", "[export]") {
  for (const Codec codec : {Codec::Hevc, Codec::H264, Codec::Av1}) {
    for (const EncoderCandidate& c : encoder_candidates(codec, Quality::VeryHigh, GpuVendor::Other)) {
      if (!c.name.ends_with("_mf")) continue;
      CHECK(has(c.options, "quality", "90"));
      CHECK(has(c.options, "rate_control", "quality"));
      CHECK(
          std::ranges::none_of(c.options, [](const EncoderOption& o) { return o.key == "global_quality"; }));
    }
  }
  CHECK(sets_quality("quality"));
}

// F41-08: av1_vaapi has no qp option; its constant quantizer is global_quality, a q-index.
TEST_CASE("Encoder: AV1 through VA-API sets its q-index by global_quality", "[export]") {
  bool seen = false;
  for (const EncoderCandidate& c : encoder_candidates(Codec::Av1, Quality::High, GpuVendor::Intel)) {
    if (c.name != "av1_vaapi") continue;
    seen = true;
    CHECK(has(c.fallback, "rc_mode", "CQP"));
    CHECK(has(c.fallback, "global_quality", "92"));
    CHECK(std::ranges::none_of(c.options, [](const EncoderOption& o) { return o.key == "qp"; }));
  }
  CHECK(seen);
  const EncoderCandidate hevc = [] {
    for (const EncoderCandidate& c : encoder_candidates(Codec::Hevc, Quality::High, GpuVendor::Intel))
      if (c.name == "hevc_vaapi") return c;
    return EncoderCandidate{};
  }();
  CHECK(has(hevc.fallback, "qp", "20"));
}

// A quality option the encoder does not know makes the attempt fail (video_encoder.cpp): every encoder of
// this FFmpeg build must know each quality option it is given, or it never opens.
TEST_CASE("Encoder: each quality option exists in the encoder built", "[export]") {
  for (int codec = 0; codec < kCodecCount; ++codec) {
    for (int quality = 0; quality < kQualityCount; ++quality) {
      for (const GpuVendor vendor : kVendors) {
        for (const EncoderCandidate& c :
             encoder_candidates(static_cast<Codec>(codec), static_cast<Quality>(quality), vendor)) {
          const AVCodec* found = avcodec_find_encoder_by_name(c.name.c_str());
          if (found == nullptr) continue;
          AVCodecContext* context = avcodec_alloc_context3(found);
          REQUIRE(context != nullptr);
          std::vector<std::vector<EncoderOption>> sets{c.options, c.fallback};
          sets.insert(sets.end(), c.recent.begin(), c.recent.end());
          for (const auto& set : sets) {
            for (const EncoderOption& option : set) {
              if (!sets_quality(option.key)) continue;
              INFO(c.name << ": " << option.key);
              CHECK(av_opt_find(context, option.key.c_str(), nullptr, 0, AV_OPT_SEARCH_CHILDREN) != nullptr);
            }
          }
          avcodec_free_context(&context);
        }
      }
    }
  }
}

}  // namespace kirari::exporter
