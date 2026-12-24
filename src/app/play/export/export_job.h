// An export requested by the Export tab of the settings menu: the chain (Video > Upscaling and
// Interpolation), the size, the codec, the quality and the file. The export's pure computations (encoded
// size, output rate, file name) live here, tested without a GPU; export_run.h carries it out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>

#include "app/play/player/options.h"
#include "app/play/session/tracks.h"
#include "app/play/settings/settings.h"
#include "core/frame.h"
#include "export/container.h"
#include "export/encoder_choice.h"
#include "media/track.h"

namespace kirari::app::play {

// The encoded height: that of the chain's output, that of the source, or a fixed height.
inline constexpr int kExportChainHeight = 0;
inline constexpr int kExportSourceHeight = -1;

// The graded file's format: Auto follows the codec (HDR10 in 10 bits, SDR in H.264), HDR10 or SDR forced.
enum class ExportRange : std::uint8_t { Auto, Hdr10, Sdr };
inline constexpr int kExportRangeCount = 3;

struct ExportJob {
  PlaySettings chain;               // the export's chain, reduced by export_chain
  int height = kExportChainHeight;  // or kExportSourceHeight, or a number of rows
  exporter::Codec codec = exporter::Codec::Hevc;
  exporter::Quality quality = exporter::Quality::VeryHigh;
  bool constant_rate = true;              // WriterConfig::constant_rate
  ExportRange range = ExportRange::Auto;  // the grade is turned off by chain.grade, apart from playback
  std::filesystem::path output;           // .mkv, .mp4 or .mov
  // The playback's audio delay compensates this output device's latency (kept per device): it goes into
  // the file only when the tab asks for it.
  bool audio_delay = false;
  bool subtitle_delay = true;   // the playback's, which corrects the video's own subtitles
  exporter::CopyChoice copies;  // the tracks chosen during playback (export_copies)
  friend bool operator==(const ExportJob&, const ExportJob&) = default;
};

// The tracks the file copies as playback left them: the chosen audio and subtitle tracks become the default
// ones (an external subtitle file is not copied); the delays shift them if the job takes them.
exporter::CopyChoice export_copies(const ExportJob& job, const TrackMenu& tracks,
                                   const PlaySettings& running);

// What the file of a source leaves out in this container, of the tracks the player read (video: the exported
// one), as the end of the export says it (ExportWriter::left_out): "audio truehd, cover image". Empty:
// nothing.
std::string export_left_out(std::span<const media::TrackInfo> tracks, int video,
                            exporter::Container container);

// The automatic frame rate becomes ×2 in the file; a source outside the anime frame rates stays at ×1.
Factor export_factor(const PlaySettings& s);
Factor export_factor(const PlaySettings& s, double source_fps);

// An export's chain: the settings' chain without HDR or grade: the chain's image as is, as playback gives it
// in SDR. Auto becomes ×2, which does not depend on the screen. The grade is applied when the export renders
// (export_grade).
PlaySettings export_chain(const PlaySettings& s);

// The anime HDR grade on export: nothing when it is off (Export tab's checkbox, apart from playback) or when
// the source is already HDR (it goes through as is); otherwise an HDR10 file (PQ BT.2020) or the same grade
// brought back to SDR BT.709, as on an SDR screen. Auto takes HDR10 in a 10-bit codec; H.264 (8 bits, where
// PQ would band) always comes out in SDR, even if HDR10 is requested.
enum class ExportGrade : std::uint8_t { None, Hdr10, Sdr };
ExportGrade export_grade(const PlaySettings& chain, bool source_hdr, exporter::Codec codec,
                         ExportRange range = ExportRange::Auto);
// H.264 does not carry HDR10: the HDR10 choice is greyed out there.
bool export_range_allowed(ExportRange range, exporter::Codec codec);
// An HDR source goes through as is: on the 8 bits of H.264, its gradients come out in steps.
bool export_banding(bool source_hdr, exporter::Codec codec);
// The peak of an HDR10 export: the screen is not known, the grade aims at the one playback takes when the
// screen does not report its own, and the file announces it (mastering and MaxCLL).
inline constexpr int kExportPeakNits = 1000;
// The stream tag of a graded export: HDR10 at peak kExportPeakNits, or SDR BT.709; nothing without a grade
// (the source's then, media::track_color).
std::optional<ColorInfo> export_color(ExportGrade grade);

struct ExportSize {
  int width = 0;
  int height = 0;
  friend bool operator==(const ExportSize&, const ExportSize&) = default;
};

// The chain's output for a source: the work size (chain_work_size), doubled when SPAN runs.
ExportSize chain_output(const PlaySettings& chain, int source_width, int source_height);

// The requested size: chain output or exact source, or height rows at the chain's aspect ratio (only this
// requested resize rounds to the even dimensions of 4:2:0).
ExportSize export_size(ExportSize chain, ExportSize source, int height);
// All current output formats are in 4:2:0, with positive and even dimensions.
std::optional<Refusal> export_size_problem(ExportSize size);
// Decoding an odd source crops it; refuse the export even if the requested size is even.
std::optional<Refusal> export_source_problem(ExportSize source);

// The frame rate of the exported frames: the source's multiplied by the interpolation (nothing more without
// it), reduced. {0, 1} if the source's is unknown.
media::Rational export_rate(media::Rational source, Factor factor);
// "48", "47.952": three decimals at most, without trailing zeros, with a dot; empty if it is unknown. The
// file name and the export screen write it the same way.
std::string export_rate_text(media::Rational rate);

// The smallest plausible size of the file: for FFV1, 2 bits per pixel (raw 4:2:0 10-bit takes 15; a ratio
// above 7.5 is not expected even on flat anime, not measured), so that an export the disk cannot hold is
// refused before it starts rather than after hours. 0 for the lossy codecs, whose size depends too much on
// the picture to refuse on an estimate, and for an unknown duration or rate.
std::uintmax_t export_bytes_floor(ExportSize size, media::Rational rate, std::int64_t duration_us,
                                  exporter::Codec codec);

// The folder is on a FAT (FAT32, vfat, msdos): a file there does not exceed 4 GiB.
bool on_fat32(const std::filesystem::path& dir);

// The destination, checked before preparing the engines so that a refusal does not come after them: not the
// source, an existing folder that accepts a file whose name is as long as the destination's (a path beyond
// the system's limit is refused there too), at least 512 MiB free and floor_bytes (export_bytes_floor), and
// not on a FAT drive (kExportFatKey: a file stops at 4 GiB, which an episode in 4K exceeds). fat: on_fat32,
// replaced by the tests.
std::optional<Refusal> destination_problem(
    const std::filesystem::path& output, const std::filesystem::path& source, std::uintmax_t floor_bytes,
    const std::function<bool(const std::filesystem::path&)>& fat = on_fat32);

// "Episode 01 [kirari 3840x2160 47.952fps].mkv" next to the source; "(2)", "(3)"… if the name is taken; an
// empty path if "(999)" is too. The source's name is bounded to 160 bytes, less when the whole path would
// pass max_path (by default the longest the system opens, kFilePathMax).
std::filesystem::path default_export_path(const std::filesystem::path& source, ExportSize size,
                                          media::Rational rate, std::optional<std::size_t> max_path = {});

// The codec and the quality in the interface's language ("HEVC 10-bit", "Very high quality"); exporter::label
// keeps the logs' wording.
const char* codec_label(exporter::Codec codec);
const char* quality_label(exporter::Quality quality);

}  // namespace kirari::app::play
