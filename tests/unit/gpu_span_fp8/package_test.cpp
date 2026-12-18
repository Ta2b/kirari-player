// The FP8 SPAN weight package: round trip, refusal of a damaged file, sizes taken (without a GPU).
#include "gpu/span_fp8/package.h"

#include <cstring>
#include <limits>

#include <catch2/catch_test_macros.hpp>

#include "../../support/span_fp8_synthetic.h"

namespace kirari::gpu::span_fp8 {
namespace {

using testing::synthetic;

std::vector<std::byte> valid_bytes() {
  return serialize(synthetic());
}

bool supported(int height, int width) {
  return size_refusal(height, width).empty();
}

}  // namespace

TEST_CASE("un paquet écrit se relit à l'identique", "[span_fp8]") {
  Package original = synthetic();
  original.scales[3] = 0.125F;
  original.blocks[7].attention.bias[63] = -2.5F;
  original.pixel.weights.back() = 0x3C00;  // 1,0
  const std::vector<std::byte> bytes = serialize(original);
  const auto back = parse(bytes);
  REQUIRE(back);
  CHECK(back->scales == original.scales);
  CHECK(back->first.weights == original.first.weights);
  CHECK(back->blocks[7].attention.bias == original.blocks[7].attention.bias);
  CHECK(back->blocks[0].conv[2].weights.size() == std::size_t{64} * 9 * 64);
  CHECK(back->concat.weights.size() == std::size_t{64} * 256);
  CHECK(back->pixel.weights == original.pixel.weights);
  CHECK(back->pixel.bias.size() == 48U);
}

TEST_CASE("le drapeau du FP16 natif se relit, seul ou avec l'accumulateur f16", "[span_fp8]") {
  Package original = synthetic();
  original.fp16 = true;
  const auto back = parse(serialize(original));
  REQUIRE(back);
  CHECK(back->fp16);
  CHECK_FALSE(back->acc16);
  original.acc16 = true;
  const auto both = parse(serialize(original));
  REQUIRE(both);
  CHECK(both->fp16);
  CHECK(both->acc16);
}

TEST_CASE("le drapeau d'accumulateur f16 se relit, un drapeau inconnu est refusé (3.5a)", "[span_fp8]") {
  Package original = synthetic();
  CHECK_FALSE(parse(serialize(original))->acc16);
  original.acc16 = true;
  std::vector<std::byte> bytes = serialize(original);
  const auto back = parse(bytes);
  REQUIRE(back);
  CHECK(back->acc16);
  CHECK_FALSE(back->fp16);
  bytes[36] = std::byte{0x08};  // flags: magic 8 + 28 bytes; outside the payload, the CRC holds
  const auto unknown = parse(bytes);
  REQUIRE_FALSE(unknown);
  CHECK(unknown.error().code == RefusalCode::FormatUnsupported);
}

TEST_CASE("les sommes f32 du SPAN natif se relisent, jamais sans le FP16", "[span_fp8]") {
  Package original = synthetic();
  original.fp16 = true;
  original.acc32 = true;
  std::vector<std::byte> bytes = serialize(original);
  const auto back = parse(bytes);
  REQUIRE(back);
  CHECK(back->fp16);
  CHECK(back->acc32);
  bytes[36] = std::byte{0x04};  // the f32 sums alone, on an FP8 package
  const auto alone = parse(bytes);
  REQUIRE_FALSE(alone);
  CHECK(alone.error().code == RefusalCode::FormatUnsupported);
  original.fp16 = false;  // an FP8 package does not write it
  CHECK_FALSE(parse(serialize(original))->acc32);
}

TEST_CASE("un paquet tronqué, abîmé ou d'une autre version est refusé", "[span_fp8]") {
  const std::vector<std::byte> good = valid_bytes();
  REQUIRE(parse(good));

  CHECK_FALSE(parse({}));
  CHECK_FALSE(parse(std::span(good).first(good.size() - 1)));
  CHECK_FALSE(parse(std::span(good).first(kHeaderBytes)));

  std::vector<std::byte> flipped = good;
  flipped[good.size() / 2] ^= std::byte{0x10};  // a bit changes: the checksum sees it
  const auto crc = parse(flipped);
  REQUIRE_FALSE(crc);
  CHECK(crc.error().code == RefusalCode::FileUnreadable);

  std::vector<std::byte> magic = good;
  magic[0] = std::byte{'X'};
  CHECK(parse(magic).error().code == RefusalCode::FormatUnsupported);

  std::vector<std::byte> version = good;
  version[8] = std::byte{3};
  CHECK(parse(version).error().code == RefusalCode::FormatUnsupported);

  std::vector<std::byte> blocks = good;
  blocks[12] = std::byte{9};  // 9 blocks: beyond what the kernels carry
  CHECK(parse(blocks).error().code == RefusalCode::FormatUnsupported);
  std::vector<std::byte> fewer = good;
  fewer[12] = std::byte{5};  // the header says 5 blocks, the payload carries 8
  CHECK(parse(fewer).error().code == RefusalCode::FormatUnsupported);
}

TEST_CASE("une échelle nulle ou un poids infini rend le paquet inutilisable", "[span_fp8]") {
  Package zero = synthetic();
  zero.scales[10] = 0.0F;
  CHECK_FALSE(parse(serialize(zero)));

  Package inf = synthetic();
  inf.blocks[2].conv[1].weights[5] = 0x7C00;  // +infini
  CHECK_FALSE(parse(serialize(inf)));

  Package nan = synthetic();
  nan.first.bias[0] = std::numeric_limits<float>::quiet_NaN();
  CHECK_FALSE(parse(serialize(nan)));
}

TEST_CASE("un paquet v1 b8f64 se relit toujours, un v2 à 5 blocs aussi (3.2b)", "[span_fp8]") {
  std::vector<std::byte> v1 = valid_bytes();
  // The header of a version 1: version 1, 8 blocks, 64 channels, reserved 0 (the payload, and its CRC,
  // identical).
  v1[8] = std::byte{1};
  for (std::size_t i = 20; i < 24; ++i) v1[i] = std::byte{0};
  const auto old = parse(v1);
  REQUIRE(old);
  CHECK(old->blocks.size() == 8U);
  CHECK(old->real_channels == 64);
  // A version 1 with 5 blocks does not exist.
  std::vector<std::byte> v1_five = v1;
  v1_five[12] = std::byte{5};
  CHECK_FALSE(parse(v1_five));
  // Nor a version 1 that carries a flag: the f16 accumulator belongs to version 2.
  std::vector<std::byte> v1_acc16 = v1;
  v1_acc16[36] = std::byte{0x01};
  const auto acc16 = parse(v1_acc16);
  REQUIRE_FALSE(acc16);
  CHECK(acc16.error().code == RefusalCode::FormatUnsupported);
  CHECK(parse(v1_five).error().detail.find("2 à 8 blocs") != std::string::npos);

  Package five = synthetic(0.01F, 5);
  five.real_channels = 48;
  const auto back = parse(serialize(five));
  REQUIRE(back);
  CHECK(back->blocks.size() == 5U);
  CHECK(back->real_channels == 48);
  CHECK(back->scales[15] == 0.05F);
  CHECK(back->scales[16] == 1.0F);  // beyond the 1 + 3·5 scales used
  Package none = synthetic(0.01F, 5);
  none.blocks.clear();
  CHECK_FALSE(parse(serialize(none)));
  // A single block: the kernels refuse it, and so does reading, from the start.
  CHECK_FALSE(parse(serialize(synthetic(0.01F, 1))));
  CHECK(parse(serialize(synthetic(0.01F, 2))));
}

TEST_CASE("le CRC-32 est celui de zlib", "[span_fp8]") {
  constexpr char kText[] = "123456789";
  std::vector<std::byte> bytes(9);
  std::memcpy(bytes.data(), kText, 9);
  CHECK(crc32(bytes) == 0xCBF43926U);  // classic check value of the IEEE CRC-32
  CHECK(crc32({}) == 0U);
}

TEST_CASE("les tailles que les noyaux prennent", "[span_fp8]") {
  CHECK(supported(1088, 1920));  // the 1080p working size
  CHECK(supported(1080, 1920));
  CHECK(supported(720, 1280));
  CHECK(supported(2160, 3840));
  CHECK(size_refusal(1088, 1920).empty());
  // No more multiple of 128 feature pixels (129,600 at 960×540).
  CHECK(supported(540, 960));
  CHECK(supported(900, 1600));
  CHECK(supported(480, 854));
  CHECK_FALSE(supported(541, 960));
  CHECK_FALSE(supported(1087, 1920));
  CHECK_FALSE(supported(1088, 1919));
  CHECK_FALSE(supported(0, 1920));
  CHECK_FALSE(supported(-2, 1920));
  CHECK_FALSE(supported(1088, 40000));
  CHECK(size_refusal(541, 960).find("paires") != std::string::npos);
  // A single ceiling: 8K UHD in all, beyond which the kernels' strides overflow int.
  CHECK(supported(4320, 7680));
  CHECK_FALSE(supported(4608, 8192));
  CHECK_FALSE(supported(16384, 16384));
  CHECK(size_refusal(4608, 8192).find("8K") != std::string::npos);
}

}  // namespace kirari::gpu::span_fp8
