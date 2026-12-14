// L'UTF-8 conforme (RFC 3629), un seul validateur pour les balises des conteneurs, les sous-titres et les
// noms de modèles : ni forme trop longue, ni moitié de paire UTF-16, ni code au-delà de U+10FFFF. Le deuxième
// octet borne ces cas selon l'octet de tête. tools/ci/check-utilities.sh refuse une copie locale.
#pragma once

#include <cstddef>
#include <string_view>

namespace kirari::core {

// Longueur de la séquence UTF-8 conforme qui commence à text[i], 0 si elle est invalide.
constexpr std::size_t utf8_sequence_length(std::string_view text, std::size_t i) {
  const auto lead = static_cast<unsigned char>(text[i]);
  std::size_t extra = 0;
  unsigned char lo = 0x80;
  unsigned char hi = 0xBF;
  if (lead < 0x80) {
    return 1;
  } else if (lead >= 0xC2 && lead <= 0xDF) {
    extra = 1;
  } else if (lead >= 0xE0 && lead <= 0xEF) {
    extra = 2;
    if (lead == 0xE0) lo = 0xA0;
    if (lead == 0xED) hi = 0x9F;
  } else if (lead >= 0xF0 && lead <= 0xF4) {
    extra = 3;
    if (lead == 0xF0) lo = 0x90;
    if (lead == 0xF4) hi = 0x8F;
  } else {
    return 0;
  }
  for (std::size_t k = 1; k <= extra; ++k) {
    if (i + k >= text.size()) return 0;
    const auto next = static_cast<unsigned char>(text[i + k]);
    if (k == 1 ? next < lo || next > hi : (next & 0xC0) != 0x80) return 0;
  }
  return extra + 1;
}

// Vrai si tout text est de l'UTF-8 conforme.
constexpr bool is_utf8(std::string_view text) {
  for (std::size_t i = 0; i < text.size();) {
    const std::size_t length = utf8_sequence_length(text, i);
    if (length == 0) return false;
    i += length;
  }
  return true;
}

}  // namespace kirari::core
