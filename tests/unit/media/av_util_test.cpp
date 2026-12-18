// av_util.h's timestamps at the bounds: neither undefined subtraction nor false "without timestamp".
#include "media/av_util.h"

#include <cstdint>
#include <limits>

#include <catch2/catch_test_macros.hpp>

#include "core/frame.h"

TEST_CASE("av_util : un horodatage qui déborde reste sans horodatage, le décalage sature", "[media]") {
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  // 1 s per tick: av_rescale_q overflows and returns INT64_MIN.
  CHECK(kirari::media::to_us(kMax / 2, AVRational{1, 1}, 0) == kirari::kNoPts);
  CHECK(kirari::media::to_us(-kMax / 2, AVRational{1, 1}, 0) == kirari::kNoPts);
  CHECK(kirari::media::to_us(-1'000, AVRational{1, 1'000'000}, kMax) == kirari::kNoPts + 1);
  CHECK(kirari::media::to_us(2, AVRational{1, 1}, 500'000) == 1'500'000);
  CHECK(kirari::media::from_us(kMax, AVRational{1, 1'000'000}, 10) == kMax);
}

TEST_CASE("av_util : le seek compare les distances même entre les extrêmes", "[media]") {
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  constexpr std::int64_t kMin = kirari::kNoPts + 1;
  CHECK(kirari::media::time_distance(kMin, kMax) == std::numeric_limits<std::uint64_t>::max() - 1);
  CHECK(kirari::media::time_distance(kMax, kMin) == kirari::media::time_distance(kMin, kMax));
  CHECK(kirari::media::add_saturated(kMax - 1, 10) == kMax);
  CHECK(kirari::media::duration_to_us(kMax / 2, AVRational{1, 1}) == 0);
}

// NVDEC is not tried for a chroma beyond 4:2:0, which CUDA ingestion does not take.
TEST_CASE("av_util : chroma au-delà du 4:2:0, par le format ou, inconnu, par le profil", "[media]") {
  using kirari::media::chroma_beyond_420;
  AVCodecParameters av{};
  av.codec_id = AV_CODEC_ID_HEVC;
  av.format = AV_PIX_FMT_YUV420P10LE;
  CHECK_FALSE(chroma_beyond_420(av));
  av.format = AV_PIX_FMT_YUV444P10LE;
  CHECK(chroma_beyond_420(av));
  av.format = AV_PIX_FMT_YUV422P10LE;  // 4:2:2 HEVC, which NVDEC decodes on RTX 50
  CHECK(chroma_beyond_420(av));
  av.format = AV_PIX_FMT_GRAY8;  // a single plane: nothing to subsample
  CHECK_FALSE(chroma_beyond_420(av));
  av.format = AV_PIX_FMT_NONE;
  av.profile = AV_PROFILE_HEVC_REXT;
  CHECK(chroma_beyond_420(av));
  av.profile = AV_PROFILE_HEVC_MAIN_10;
  CHECK_FALSE(chroma_beyond_420(av));
  av.codec_id = AV_CODEC_ID_VP9;
  av.profile = AV_PROFILE_VP9_1;
  CHECK(chroma_beyond_420(av));
  av.codec_id = AV_CODEC_ID_AV1;
  av.profile = AV_PROFILE_AV1_MAIN;
  CHECK_FALSE(chroma_beyond_420(av));
}
