// Le paquet de poids du SPAN FP8 : aller-retour, refus d'un fichier abîmé, tailles prises (sans GPU).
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
  bytes[36] = std::byte{0x08};  // drapeaux : magie 8 + 28 octets ; hors de la charge, le CRC tient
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
  bytes[36] = std::byte{0x04};  // les sommes f32 seules, sur un paquet FP8
  const auto alone = parse(bytes);
  REQUIRE_FALSE(alone);
  CHECK(alone.error().code == RefusalCode::FormatUnsupported);
  original.fp16 = false;  // un FP8 ne l'écrit pas
  CHECK_FALSE(parse(serialize(original))->acc32);
}

TEST_CASE("un paquet tronqué, abîmé ou d'une autre version est refusé", "[span_fp8]") {
  const std::vector<std::byte> good = valid_bytes();
  REQUIRE(parse(good));

  CHECK_FALSE(parse({}));
  CHECK_FALSE(parse(std::span(good).first(good.size() - 1)));
  CHECK_FALSE(parse(std::span(good).first(kHeaderBytes)));

  std::vector<std::byte> flipped = good;
  flipped[good.size() / 2] ^= std::byte{0x10};  // un bit change : la somme de contrôle le voit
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
  blocks[12] = std::byte{9};  // 9 blocs : au-delà de ce que les noyaux portent
  CHECK(parse(blocks).error().code == RefusalCode::FormatUnsupported);
  std::vector<std::byte> fewer = good;
  fewer[12] = std::byte{5};  // l'en-tête dit 5 blocs, la charge en porte 8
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
  // L'en-tête d'une version 1 : version 1, 8 blocs, 64 canaux, réservé 0 (la charge, et son CRC, identiques).
  v1[8] = std::byte{1};
  for (std::size_t i = 20; i < 24; ++i) v1[i] = std::byte{0};
  const auto old = parse(v1);
  REQUIRE(old);
  CHECK(old->blocks.size() == 8U);
  CHECK(old->real_channels == 64);
  // Une version 1 à 5 blocs n'existe pas.
  std::vector<std::byte> v1_five = v1;
  v1_five[12] = std::byte{5};
  CHECK_FALSE(parse(v1_five));
  // Ni une version 1 qui porte un drapeau : l'accumulateur f16 est de la version 2 (B02-07).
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
  CHECK(back->scales[16] == 1.0F);  // au-delà des 1 + 3·5 échelles servies
  Package none = synthetic(0.01F, 5);
  none.blocks.clear();
  CHECK_FALSE(parse(serialize(none)));
  // Un seul bloc : les noyaux le refusent, la lecture aussi, dès le départ (A02-10).
  CHECK_FALSE(parse(serialize(synthetic(0.01F, 1))));
  CHECK(parse(serialize(synthetic(0.01F, 2))));
}

TEST_CASE("le CRC-32 est celui de zlib", "[span_fp8]") {
  constexpr char kText[] = "123456789";
  std::vector<std::byte> bytes(9);
  std::memcpy(bytes.data(), kText, 9);
  CHECK(crc32(bytes) == 0xCBF43926U);  // valeur de contrôle classique du CRC-32 IEEE
  CHECK(crc32({}) == 0U);
}

TEST_CASE("les tailles que les noyaux prennent", "[span_fp8]") {
  CHECK(supported(1088, 1920));  // la taille de travail de 1080p
  CHECK(supported(1080, 1920));
  CHECK(supported(720, 1280));
  CHECK(supported(2160, 3840));
  CHECK(size_refusal(1088, 1920).empty());
  // Étape 3.1 : plus de multiple de 128 pixels de caractéristiques (129 600 en 960×540).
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
  // Un seul plafond : 8K UHD en tout, au-delà les pas des noyaux débordent l'int (B02-04).
  CHECK(supported(4320, 7680));
  CHECK_FALSE(supported(4608, 8192));
  CHECK_FALSE(supported(16384, 16384));
  CHECK(size_refusal(4608, 8192).find("8K") != std::string::npos);
}

}  // namespace kirari::gpu::span_fp8
