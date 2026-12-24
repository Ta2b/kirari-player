// The export's pure computations; the contract is in export_job.h.
#include "app/play/export/export_job.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <numeric>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <array>
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/mount.h>
#include <sys/param.h>
#else
#include <sys/vfs.h>
#endif

#include "app/play/export/screenshot_files.h"
#include "app/play/i18n/i18n.h"
#include "app/play/session/external_subtitles.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/source_fit.h"
#include "core/log.h"
#include "core/text.h"
#include "core/utf8_path.h"
#include "export/track_copy.h"

namespace kirari::app::play {
namespace {

int even(double value) {
  return std::max(2, static_cast<int>(std::lround(value / 2.0)) * 2);
}

}  // namespace

// --- Copied tracks ---

exporter::CopyChoice export_copies(const ExportJob& job, const TrackMenu& tracks,
                                   const PlaySettings& running) {
  // Set on an external file, the subtitle delay says nothing of the video's own tracks.
  const int chosen = tracks.subtitle_selected.value_or(-1);
  const int subtitle = chosen < kExternalSubtitleBase ? chosen : -1;
  const bool shift_subtitle = job.subtitle_delay && subtitle >= 0;
  return {.audio = tracks.audio_selected.value_or(-1),
          .subtitle = subtitle,
          .subtitles_off = !tracks.subtitle_selected,
          .audio_delay_us = job.audio_delay ? std::int64_t{running.audio_delay_ms} * 1000 : 0,
          .subtitle_delay_us = shift_subtitle ? std::int64_t{running.subtitle_delay_ms} * 1000 : 0};
}

std::string export_left_out(std::span<const media::TrackInfo> tracks, int video,
                            exporter::Container container) {
  std::vector<std::string> names;
  for (const media::TrackInfo& track : tracks) {
    if (track.index == video) continue;
    const exporter::SourceTrack source{.codec = track.parameters ? &track.parameters->av() : nullptr,
                                       .cover = track.attached_picture,
                                       .attachment = track.kind == media::TrackKind::Attachment,
                                       .filename = track.filename,
                                       .mime_type = track.mime_type};
    if (exporter::track_copy(container, source) != exporter::TrackCopy::LeftOut) continue;
    std::string name = exporter::left_out_name(source);
    if (!name.empty() && !std::ranges::contains(names, name)) names.push_back(std::move(name));
  }
  std::string text;
  for (const std::string& name : names) text += text.empty() ? name : ", " + name;
  return text;
}

// --- Chain and grade ---

Factor export_factor(const PlaySettings& s) {
  const Factor factor = factor_of(s);
  return s.rife_auto && factor.num > factor.den ? Factor{.num = 2, .den = 1} : factor;
}

Factor export_factor(const PlaySettings& s, double source_fps) {
  return motion_off_for_rate(s, source_fps) ? Factor{} : export_factor(s);
}

PlaySettings export_chain(const PlaySettings& s) {
  PlaySettings out = s;
  out.hdr_native = false;
  out.grade = false;
  // On Auto, playback takes what the screen shows (×6 at 144 Hz); the export, watched on a TV or a phone,
  // takes ×2 whatever the screen. A multiplier chosen by hand stays.
  const Factor factor = export_factor(s);
  out.rife_auto = false;
  out.rife_factor = factor.num;
  out.rife_factor_den = factor.den;
  return out;
}

ExportGrade export_grade(const PlaySettings& chain, bool source_hdr, exporter::Codec codec,
                         ExportRange range) {
  if (!chain.grade || source_hdr) return ExportGrade::None;
  if (range == ExportRange::Sdr || codec == exporter::Codec::H264) return ExportGrade::Sdr;
  return ExportGrade::Hdr10;
}

bool export_range_allowed(ExportRange range, exporter::Codec codec) {
  return range != ExportRange::Hdr10 || codec != exporter::Codec::H264;
}

bool export_banding(bool source_hdr, exporter::Codec codec) {
  return source_hdr && !export_range_allowed(ExportRange::Hdr10, codec);
}

std::optional<ColorInfo> export_color(ExportGrade grade) {
  switch (grade) {
    case ExportGrade::None:
      return std::nullopt;
    case ExportGrade::Sdr:
      return ColorInfo{};  // BT.709, limited levels, BT.1886
    case ExportGrade::Hdr10:
      break;
  }
  // The BT.2020 primaries and the D65 white for the mastering display: the grade works in this gamut.
  HdrMetadata hdr{.primaries_xy = {0.708F, 0.292F, 0.170F, 0.797F, 0.131F, 0.046F},
                  .white_xy = {0.3127F, 0.3290F},
                  .max_luminance = static_cast<float>(kExportPeakNits),
                  .min_luminance = 0.0001F,
                  .max_cll = static_cast<float>(kExportPeakNits),
                  .max_fall = 0.0F};  // unknown: not announced
  return ColorInfo{.matrix = ColorMatrix::Bt2020Ncl,
                   .range = ColorRange::Limited,
                   .transfer = Transfer::Pq,
                   .primaries = Primaries::Bt2020,
                   .siting = ChromaSiting::Left,
                   .hdr = hdr};
}

// --- Size and frame rate ---

ExportSize chain_output(const PlaySettings& chain, int source_width, int source_height) {
  const WorkSize work = chain_work_size(chain, source_width, source_height);
  const int factor = span_runs(chain, source_height) ? kSpanFactor : 1;
  return {.width = work.width * factor, .height = work.height * factor};
}

ExportSize export_size(ExportSize chain, ExportSize source, int height) {
  if (height == kExportSourceHeight) return source;
  if (height == kExportChainHeight || chain.height <= 0) return chain;
  const double aspect = static_cast<double>(chain.width) / static_cast<double>(chain.height);
  return {.width = even(aspect * height), .height = even(height)};
}

std::optional<Refusal> export_size_problem(ExportSize size) {
  if (even_dimensions(size.width, size.height)) return std::nullopt;
  return Refusal{
      .code = RefusalCode::ShapeInvalid,
      .detail = std::format("4:2:0 export: size {}x{} not even, no implicit resize", size.width, size.height),
      .key = std::string(kExportOddSizeKey)};
}

std::optional<Refusal> export_source_problem(ExportSize source) {
  if (even_dimensions(source.width, source.height)) return std::nullopt;
  return Refusal{
      .code = RefusalCode::ShapeInvalid,
      .detail = std::format("export: source {}x{} odd, decoding would crop it", source.width, source.height),
      .key = std::string(kExportOddSourceKey)};
}

media::Rational export_rate(media::Rational source, Factor factor) {
  if (source.num <= 0 || source.den <= 0) return {};
  media::Rational out = source;
  if (factor.num > factor.den && factor.den > 0) {
    out.num = source.num * factor.num;
    out.den = source.den * factor.den;
  }
  const int divisor = std::gcd(out.num, out.den);
  return {.num = out.num / divisor, .den = out.den / divisor};
}

// --- Output file ---

std::string export_rate_text(media::Rational rate) {
  if (rate.num <= 0 || rate.den <= 0) return {};
  if (rate.num % rate.den == 0) return std::to_string(rate.num / rate.den);
  std::string text = std::format("{:.3f}", static_cast<double>(rate.num) / static_cast<double>(rate.den));
  while (text.back() == '0') text.pop_back();
  if (text.back() == '.') text.pop_back();
  return text;
}

std::filesystem::path default_export_path(const std::filesystem::path& source, ExportSize size,
                                          media::Rational rate, std::optional<std::size_t> max_path) {
  const std::string fps = export_rate_text(rate);
  const std::string suffix = std::format(" [kirari {}x{}{}]", size.width, size.height,
                                         fps.empty() ? std::string() : std::format(" {}fps", fps));
  const std::filesystem::path dir = source.parent_path();
  // The full name fits under NAME_MAX (255 bytes) with the suffix, "(999)" and the extension.
  std::string stem = utf8_prefix(core::to_utf8(source.stem()), kNameStemBytes);
  // Byte by byte, as a screenshot's: the system counts in its own characters.
  while (stem.size() > 1 && (dir / core::path_from_utf8(stem + suffix + " (999).mkv")).native().size() >
                                max_path.value_or(kFilePathMax)) {
    std::string shorter = utf8_prefix(stem, stem.size() - 1);
    if (shorter.empty()) break;
    stem = std::move(shorter);
  }
  const std::string base = stem + suffix;
  std::filesystem::path path = dir / core::path_from_utf8(base + ".mkv");
  std::error_code error;
  for (int n = 2; std::filesystem::exists(path, error) && n < 1000; ++n)
    path = dir / core::path_from_utf8(std::format("{} ({}).mkv", base, n));
  // Past "(999)", no name is offered rather than overwriting an existing file.
  if (std::filesystem::exists(path, error)) return {};
  return path;
}

std::uintmax_t export_bytes_floor(ExportSize size, media::Rational rate, std::int64_t duration_us,
                                  exporter::Codec codec) {
  constexpr double kLosslessBitsPerPixel = 2.0;
  if (codec != exporter::Codec::Lossless || duration_us <= 0 || rate.num <= 0 || rate.den <= 0 ||
      size.width <= 0 || size.height <= 0)
    return 0;
  const double frames = static_cast<double>(duration_us) / 1e6 * rate.num / rate.den;
  const double pixels = static_cast<double>(size.width) * size.height;
  return static_cast<std::uintmax_t>(frames * pixels * kLosslessBitsPerPixel / 8.0);
}

bool on_fat32(const std::filesystem::path& dir) {
#ifdef _WIN32
  std::array<wchar_t, MAX_PATH + 1> volume{};
  std::array<wchar_t, MAX_PATH + 1> fs{};
  if (GetVolumePathNameW(dir.c_str(), volume.data(), static_cast<DWORD>(volume.size())) == 0) return false;
  if (GetVolumeInformationW(volume.data(), nullptr, 0, nullptr, nullptr, nullptr, fs.data(),
                            static_cast<DWORD>(fs.size())) == 0)
    return false;
  return std::wstring_view(fs.data()).starts_with(L"FAT");
#elif defined(__APPLE__)
  struct statfs info{};
  return statfs(dir.c_str(), &info) == 0 && std::string_view(info.f_fstypename) == "msdos";
#else
  struct statfs info{};
  return statfs(dir.c_str(), &info) == 0 && info.f_type == 0x4d44;  // MSDOS_SUPER_MAGIC
#endif
}

std::optional<Refusal> destination_problem(const std::filesystem::path& output,
                                           const std::filesystem::path& source, std::uintmax_t floor_bytes,
                                           const std::function<bool(const std::filesystem::path&)>& fat) {
  std::error_code error;
  if (output.empty() || output.filename().empty() || std::filesystem::equivalent(output, source, error))
    return Refusal{RefusalCode::FileUnwritable, "the exported file would replace the source"};
  const auto parent = output.parent_path();
  if (!parent.empty() && !std::filesystem::is_directory(parent, error))
    return Refusal{RefusalCode::FileUnwritable, std::format("folder not found: {}", core::to_utf8(parent))};
  const std::filesystem::path dir = parent.empty() ? "." : parent;
  if (fat(dir))
    return Refusal{.code = RefusalCode::FileUnwritable,
                   .detail = std::format("FAT32, a file stops at 4 GiB: {}", core::to_utf8(dir)),
                   .key = std::string(kExportFatKey)};
  // The probe's name has the destination's length: a path the system refuses (Windows without long paths,
  // a name past 255 bytes) is refused now, not at the end of the export.
  std::filesystem::path::string_type name = output.filename().native();
  name.insert(name.begin(), '.');
  if (name.size() > 2) name.pop_back();
  const std::filesystem::path probe = dir / name;
  {
    std::ofstream file(probe, std::ios::binary | std::ios::out | std::ios::noreplace);
    if (!(file << 'x'))
      return Refusal{RefusalCode::FileUnwritable, std::format("write refused: {}", core::to_utf8(probe))};
  }
  std::filesystem::remove(probe, error);
  // Two error codes: a source without a size (a stream) must not skip the room check.
  std::error_code space_error;
  std::error_code size_error;
  const auto space = std::filesystem::space(dir, space_error);
  const std::uintmax_t source_bytes = std::filesystem::file_size(source, size_error);
  constexpr std::uintmax_t kMinFree = 512ULL << 20;
  if (!space_error && space.available < std::max(kMinFree, floor_bytes))
    return Refusal{RefusalCode::InsufficientSpace,
                   std::format("{} MiB free in {}, the file needs at least {} MiB", space.available >> 20,
                               core::to_utf8(dir), std::max(kMinFree, floor_bytes) >> 20)};
  if (!space_error && !size_error && space.available < source_bytes)
    log_channel("app")->warn("export: {} MiB free, the source takes {}", space.available >> 20,
                             source_bytes >> 20);
  return std::nullopt;
}

// --- Labels ---

const char* codec_label(exporter::Codec codec) {
  switch (codec) {
    case exporter::Codec::Hevc:
      return i18n::tr("HEVC 10-bit");
    case exporter::Codec::Av1:
      return i18n::tr("AV1 10-bit");
    case exporter::Codec::H264:
      return i18n::tr("H.264 8-bit");
    case exporter::Codec::Lossless:
      return i18n::tr("FFV1 4:2:0 10-bit, lossless codec");
  }
  return "?";
}

const char* quality_label(exporter::Quality quality) {
  switch (quality) {
    case exporter::Quality::VeryHigh:
      return i18n::tr("Very high quality");
    case exporter::Quality::High:
      return i18n::tr("High quality");
    case exporter::Quality::Standard:
      return i18n::tr("Standard quality");
  }
  return "?";
}

}  // namespace kirari::app::play
