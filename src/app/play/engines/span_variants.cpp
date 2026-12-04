// Les variantes natives de SPAN ; le contrat est dans span_variants.h.
#include "app/play/engines/span_variants.h"

#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>

#include "core/file_sync.h"
#include "gpu/span_fp8/onnx_weights.h"
#include "gpu/span_fp8/package.h"
#include "prepare/sha256.h"
#include "prepare/utf8.h"

namespace kirari::app::play {
namespace {

constexpr std::size_t kShortSha = 16;
constexpr std::string_view kExtension = ".span8";

constexpr std::string_view infix(SpanVariantKind kind) {
  return kind == SpanVariantKind::Fp32Native ? "-fp32n-" : "-fp16c-";
}

// Le paquet au chemin path, s'il se lit et porte le drapeau fp16, et acc32 tel que demandé ; faux sinon
// (absent, abîmé, autre).
bool native_readable(const std::filesystem::path& path, bool acc32) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  const std::vector<char> raw{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  const auto* first = reinterpret_cast<const std::byte*>(raw.data());
  const auto parsed = gpu::span_fp8::parse(std::span<const std::byte>(first, raw.size()));
  return parsed && parsed->fp16 && parsed->acc32 == acc32;
}

}  // namespace

// --- Variantes, chemins et paquets natifs ---

bool span_native_model(const std::filesystem::path& span) {
  return span.stem().u8string().find(u8"ArtCNN") == std::u8string::npos;
}

TierSupport span_tiers(const std::filesystem::path& span, bool native_engine) {
  return TierSupport{.quality = native_engine && span_native_model(span)};
}

std::filesystem::path span_variant_path(SpanVariantKind kind, const std::filesystem::path& span,
                                        const std::filesystem::path& dir, std::string_view sha256) {
  // Par path et non par string : un nom Unicode ne passe pas par la page de code sous Windows.
  std::filesystem::path path = dir / span.stem();
  path += std::format("{}{}", infix(kind), sha256.substr(0, kShortSha));
  path += kExtension;
  return path;
}

std::string_view variant_text(SpanVariantKind kind) {
  return kind == SpanVariantKind::Fp32Native ? "FP32 native" : "FP16 native";
}

std::expected<SpanVariant, Refusal> native_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                                   const std::filesystem::path& dir) {
  const bool acc32 = kind == SpanVariantKind::Fp32Native;
  if (!span_native_model(span))
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported,
                                   std::format("{} : pas un SPAN d'AnimeJaNai", prepare::utf8_path(span))});
  auto sha = prepare::sha256_file_known(span);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::filesystem::path path = span_variant_path(kind, span, dir, *sha);
  if (!native_readable(path, acc32)) {
    // Les poids du modèle tels quels, rangés pour les noyaux : rien à calibrer, une fraction de seconde.
    auto package = gpu::span_fp8::package_from_onnx_file(span);
    if (!package) return std::unexpected(std::move(package.error()));
    package->fp16 = true;
    package->acc32 = acc32;
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    const std::vector<std::byte> bytes = gpu::span_fp8::serialize(*package);
    if (auto written = core::write_atomic(path, bytes); !written)
      return std::unexpected(std::move(written.error()));
  }
  return SpanVariant{.kind = kind, .onnx = path};
}

// --- Ordre des variantes, noms de fichiers ---

std::vector<SpanVariantKind> span_variant_order(PrecisionTier tier, const SpanVariantCaps& caps) {
  std::vector<SpanVariantKind> order;
  if (tier == PrecisionTier::Quality && caps.native16) order.push_back(SpanVariantKind::Fp32Native);
  if (caps.native16) order.push_back(SpanVariantKind::Fp16Native);
  return order;
}

std::optional<std::string> span_variant_source(const std::string& file, SpanVariantKind* kind) {
  const std::string_view name(file);
  if (!name.ends_with(kExtension)) return std::nullopt;
  const std::string_view stem = name.substr(0, name.size() - kExtension.size());
  for (const SpanVariantKind candidate : {SpanVariantKind::Fp16Native, SpanVariantKind::Fp32Native}) {
    const std::string_view mark = infix(candidate);
    if (stem.size() <= mark.size() + kShortSha) continue;
    const std::string_view tail = stem.substr(stem.size() - mark.size() - kShortSha);
    if (!tail.starts_with(mark)) continue;
    bool hex = true;
    for (const char c : tail.substr(mark.size()))
      hex = hex && ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
    if (!hex) continue;
    if (kind != nullptr) *kind = candidate;
    return std::string(stem.substr(0, stem.size() - tail.size())) + ".onnx";  // la source est un ONNX
  }
  return std::nullopt;
}

}  // namespace kirari::app::play
