// SPAN's native variants; the contract is in span_variants.h.
#include "app/play/engines/span_variants.h"

#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "gpu/span_fp8/onnx_weights.h"
#include "gpu/span_fp8/package.h"
#include "onnx/artcnn_native.h"
#include "onnx/sha256.h"

namespace kirari::app::play {
namespace {

constexpr std::size_t kShortSha = 16;
constexpr std::string_view kPackageExtension = ".span8";
constexpr std::string_view kOnnxExtension = ".onnx";
constexpr std::string_view kInt8Infix = "-int8-";

// The digit of the native packages is the revision of the weight layout (gpu/span_fp8/onnx_weights.cpp): the
// cache key is otherwise only the ONNX's SHA. A changed layout raises this digit, and the old package is no
// longer read. INT8 is a copy of the ONNX, without a layout.
constexpr std::string_view infix(SpanVariantKind kind) {
  switch (kind) {
    case SpanVariantKind::Fp32Native:
      return "-fp32n2-";
    case SpanVariantKind::Int8:
      return kInt8Infix;
    case SpanVariantKind::Fp16Native:
      break;
  }
  return "-fp16c2-";
}

constexpr std::string_view extension(SpanVariantKind kind) {
  return kind == SpanVariantKind::Int8 ? kOnnxExtension : kPackageExtension;
}

// The folders where to look for the INT8 SPAN: the SPAN's (shipped models), then dir.
std::vector<std::filesystem::path> int8_places(const std::filesystem::path& span,
                                               const std::filesystem::path& dir) {
  std::vector<std::filesystem::path> places{span.parent_path()};
  if (!dir.empty() && dir != span.parent_path()) places.push_back(dir);
  return places;
}

// The package at path path, if it reads and carries the fp16 flag, and acc32 as requested; false otherwise
// (missing, damaged, other).
bool native_readable(const std::filesystem::path& path, bool acc32) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  const std::vector<char> raw{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  const auto* first = reinterpret_cast<const std::byte*>(raw.data());
  const auto parsed = gpu::span_fp8::parse(std::span<const std::byte>(first, raw.size()));
  return parsed && parsed->fp16 && parsed->acc32 == acc32;
}

// Native ArtCNN: the backend recognizes the ONNX by this copy (onnx/artcnn_native.h) and refuses it itself if
// it is not ArtCNN; nothing to pack, the name already carries the source's SHA-256.
std::expected<SpanVariant, Refusal> artcnn_variant(const std::filesystem::path& span,
                                                   const std::filesystem::path& path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error)) {
    std::ifstream in(span, std::ios::binary);
    const std::vector<char> raw{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (!in.good() && !in.eof())
      return std::unexpected(
          Refusal{RefusalCode::FileUnreadable, std::format("{} illisible", core::to_utf8(span))});
    std::filesystem::create_directories(path.parent_path(), error);
    const auto* first = reinterpret_cast<const std::byte*>(raw.data());
    if (auto written = core::write_atomic(path, std::span<const std::byte>(first, raw.size())); !written)
      return std::unexpected(std::move(written.error()));
  }
  return SpanVariant{.kind = SpanVariantKind::Fp16Native, .onnx = path};
}

}  // namespace

// --- Variants, paths and native packages ---

bool span_native_model(const std::filesystem::path& span) {
  return span.stem().u8string().find(u8"ArtCNN") == std::u8string::npos;
}

TierSupport span_tiers(const std::filesystem::path& span, const TierEngine& engine) {
  return TierSupport{.performance = engine.int8 && int8_variant_present(span, engine.int8_dir),
                     .quality = engine.native && span_native_model(span)};
}

bool int8_variant_present(const std::filesystem::path& span, const std::filesystem::path& dir) {
  std::u8string prefix = span.stem().u8string();
  prefix += u8"-int8-";
  for (const std::filesystem::path& place : int8_places(span, dir)) {
    std::error_code error;
    for (std::filesystem::directory_iterator it(place, error), end; !error && it != end;
         it.increment(error)) {
      const std::u8string name = it->path().filename().u8string();
      if (name.starts_with(prefix) && it->path().extension() == kOnnxExtension) return true;
    }
  }
  return false;
}

std::expected<SpanVariant, Refusal> int8_variant(const std::filesystem::path& span,
                                                 const std::filesystem::path& dir) {
  auto sha = onnx::sha256_file_known(span);
  if (!sha) return std::unexpected(std::move(sha.error()));
  for (const std::filesystem::path& place : int8_places(span, dir)) {
    std::filesystem::path path = span_variant_path(SpanVariantKind::Int8, span, place, *sha);
    std::error_code error;
    if (std::filesystem::is_regular_file(path, error))
      return SpanVariant{.kind = SpanVariantKind::Int8, .onnx = std::move(path)};
  }
  return std::unexpected(Refusal{RefusalCode::FileUnreadable,
                                 std::format("{} : pas de SPAN INT8 de ce modèle (SHA-256 {})",
                                             core::to_utf8(span.filename()), sha->substr(0, kShortSha))});
}

std::filesystem::path span_variant_path(SpanVariantKind kind, const std::filesystem::path& span,
                                        const std::filesystem::path& dir, std::string_view sha256) {
  // By path and not by string: a Unicode name does not go through the code page under Windows.
  std::filesystem::path path = dir / span.stem();
  path += std::format("{}{}", infix(kind), sha256.substr(0, kShortSha));
  path += extension(kind);
  return path;
}

std::string_view variant_text(SpanVariantKind kind) {
  switch (kind) {
    case SpanVariantKind::Fp32Native:
      return "FP32 native";
    case SpanVariantKind::Int8:
      return "INT8";
    case SpanVariantKind::Fp16Native:
      break;
  }
  return "FP16 native";
}

std::expected<SpanVariant, Refusal> native_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                                   const std::filesystem::path& dir) {
  const bool acc32 = kind == SpanVariantKind::Fp32Native;
  const bool artcnn = !span_native_model(span);
  if (artcnn && kind != SpanVariantKind::Fp16Native)
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported,
                std::format("{} : ArtCNN natif en FP16 seulement (sommes f32)", core::to_utf8(span))});
  auto sha = onnx::sha256_file_known(span);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::filesystem::path path = span_variant_path(kind, span, dir, *sha);
  if (artcnn)
    return artcnn_variant(span, std::filesystem::path(path).replace_extension(onnx::kArtcnnNativeExtension));
  if (!native_readable(path, acc32)) {
    // The model's weights as they are, packed for the kernels: nothing to calibrate, a fraction of a second.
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

// --- Order of the variants, file names ---

std::vector<SpanVariantKind> span_variant_order(PrecisionTier tier, const SpanVariantCaps& caps) {
  std::vector<SpanVariantKind> order;
  if (tier == PrecisionTier::Performance && caps.int8) order.push_back(SpanVariantKind::Int8);
  if (tier == PrecisionTier::Quality && caps.native16) order.push_back(SpanVariantKind::Fp32Native);
  if (caps.native16) order.push_back(SpanVariantKind::Fp16Native);
  return order;
}

std::optional<std::string> span_variant_source(const std::string& file, SpanVariantKind* kind) {
  const std::string_view name(file);
  for (const SpanVariantKind candidate :
       {SpanVariantKind::Fp16Native, SpanVariantKind::Fp32Native, SpanVariantKind::Int8}) {
    const std::string_view ext = extension(candidate);
    if (!name.ends_with(ext)) continue;
    const std::string_view stem = name.substr(0, name.size() - ext.size());
    const std::string_view mark = infix(candidate);
    if (stem.size() <= mark.size() + kShortSha) continue;
    const std::string_view tail = stem.substr(stem.size() - mark.size() - kShortSha);
    if (!tail.starts_with(mark)) continue;
    bool hex = true;
    for (const char c : tail.substr(mark.size()))
      hex = hex && ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
    if (!hex) continue;
    if (kind != nullptr) *kind = candidate;
    return std::string(stem.substr(0, stem.size() - tail.size())) + ".onnx";  // the source is an ONNX
  }
  return std::nullopt;
}

}  // namespace kirari::app::play
