// SPAN's native variants; the contract is in span_variants.h.
#include "app/play/engines/span_variants.h"

#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/file_sync.h"
#include "core/log.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "gpu/span_fp8/onnx_weights.h"
#include "gpu/span_fp8/package.h"
#include "onnx/artcnn_native.h"

namespace kirari::app::play {
namespace {

constexpr std::size_t kShortSha = 16;
constexpr std::string_view kPackageExtension = ".span8";

// The digit of the native packages is the revision of the weight layout (gpu/span_fp8/onnx_weights.cpp): the
// cache key is otherwise only the ONNX's SHA. A changed layout raises this digit, and the old package is no
// longer read.
constexpr std::string_view infix(SpanVariantKind kind) {
  return kind == SpanVariantKind::Fp32Native ? "-fp32n2-" : "-fp16c2-";
}

// The other copies of kept's name and infix in its folder (same prefix, same extension, another SHA-256):
// those of a replaced model, which no load reads any more.
void purge_other_shas(const std::filesystem::path& kept) {
  std::u8string prefix = kept.stem().u8string();
  if (prefix.size() < kShortSha) return;
  prefix.resize(prefix.size() - kShortSha);
  std::error_code error;
  for (std::filesystem::directory_iterator it(kept.parent_path(), error), end; !error && it != end;
       it.increment(error)) {
    const std::filesystem::path& file = it->path();
    if (file == kept || file.extension() != kept.extension()) continue;
    const std::u8string stem = file.stem().u8string();
    if (stem.size() != prefix.size() + kShortSha || !stem.starts_with(prefix)) continue;
    std::error_code gone;
    std::filesystem::remove(file, gone);
  }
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
// it is not ArtCNN; nothing to pack, the name already carries the source's SHA-256 (sha256), which the copy
// must still have: a folder copied halfway leaves a file no opening could read.
std::expected<SpanVariant, Refusal> artcnn_variant(const std::filesystem::path& span,
                                                   const std::filesystem::path& path,
                                                   std::string_view sha256) {
  if (const auto copied = core::sha256_file_known(path); !copied || *copied != sha256) {
    std::ifstream in(span, std::ios::binary);
    const std::vector<char> raw{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (!in.good() && !in.eof())
      return std::unexpected(
          Refusal{RefusalCode::FileUnreadable, std::format("{} unreadable", core::to_utf8(span))});
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    const auto* first = reinterpret_cast<const std::byte*>(raw.data());
    if (auto written = core::write_atomic(path, std::span<const std::byte>(first, raw.size())); !written)
      return std::unexpected(std::move(written.error()));
    purge_other_shas(path);
  }
  return SpanVariant{.kind = SpanVariantKind::Fp16Native, .onnx = path};
}

}  // namespace

// --- Variants, paths and native packages ---

bool span_native_model(const std::filesystem::path& span) {
  return span.stem().u8string().find(u8"ArtCNN") == std::u8string::npos;
}

TierSupport span_tiers(const std::filesystem::path& span, const TierEngine& engine) {
  return TierSupport{.quality = engine.native && span_native_model(span)};
}

std::filesystem::path span_variant_path(SpanVariantKind kind, const std::filesystem::path& span,
                                        const std::filesystem::path& dir, std::string_view sha256) {
  // By path and not by string: a Unicode name does not go through the code page under Windows.
  std::filesystem::path path = dir / span.stem();
  path += std::format("{}{}", infix(kind), sha256.substr(0, kShortSha));
  path += kPackageExtension;
  return path;
}

std::string_view variant_text(SpanVariantKind kind) {
  return kind == SpanVariantKind::Fp32Native ? "FP32 native" : "FP16 native";
}

std::expected<SpanVariant, Refusal> native_variant(SpanVariantKind kind, const std::filesystem::path& span,
                                                   const std::filesystem::path& dir) {
  const bool acc32 = kind == SpanVariantKind::Fp32Native;
  const bool artcnn = !span_native_model(span);
  if (artcnn && kind != SpanVariantKind::Fp16Native)
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported,
                std::format("{}: native ArtCNN in FP16 only (f32 sums)", core::to_utf8(span))});
  auto sha = core::sha256_file_known(span);
  if (!sha) return std::unexpected(std::move(sha.error()));
  const std::filesystem::path path = span_variant_path(kind, span, dir, *sha);
  if (artcnn)
    return artcnn_variant(span, std::filesystem::path(path).replace_extension(onnx::kArtcnnNativeExtension),
                          *sha);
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
    purge_other_shas(path);
  }
  return SpanVariant{.kind = kind, .onnx = path};
}

// --- Order of the variants, file names ---

std::optional<SpanVariant> SpanVariantQueue::next() {
  while (at_ < wanted_.size()) {
    const SpanVariantKind kind = wanted_[at_++];
    auto made = native_variant(kind, span_, dir_);
    if (made) return std::move(*made);
    log_channel("app")->warn("SPAN {}: {}", variant_text(kind), made.error().detail);
    refusal_ = std::move(made.error());
  }
  return std::nullopt;
}

std::vector<SpanVariantKind> span_variant_order(PrecisionTier tier, const SpanVariantCaps& caps) {
  if (!caps.native16) return {};
  // Balance keeps the f16 sums: 62.8 dB on a real picture, where the f32 sums take 3.8 ms more of a frame
  // (docs/engines.md).
  if (tier != PrecisionTier::Quality || !caps.acc32) return {SpanVariantKind::Fp16Native};
  return {SpanVariantKind::Fp32Native, SpanVariantKind::Fp16Native};
}

std::optional<std::string> span_variant_source(const std::string& file, SpanVariantKind* kind) {
  const std::string_view name(file);
  for (const SpanVariantKind candidate : {SpanVariantKind::Fp16Native, SpanVariantKind::Fp32Native}) {
    const std::string_view ext = kPackageExtension;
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
