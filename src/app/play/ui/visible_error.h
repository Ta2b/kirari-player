// An error told to the user: a sentence in the interface's language, not the technical detail of a refusal,
// which the caller writes to the log. Only an update's refusals already carry their sentence (update_error).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/player/pumped_task.h"
#include "core/types.h"

namespace kirari::app::play {

// --- Refusal keys ---

// Refusals to state plainly on opening: the refusal key tells them apart.
inline constexpr std::string_view kDolbyVision5Key = "dolby-vision-5";
inline constexpr std::string_view kAudioOnlyKey = "audio-only";
inline constexpr std::string_view kVideoCodecKey = "video-codec";  // a codec the player does not open
inline constexpr std::string_view kFileMissingKey = "file-missing";
inline constexpr std::string_view kFolderKey = "folder";
inline constexpr std::string_view kImageSubtitlesKey = "image-subtitles";
// Subtitles added during playback (session/subtitle_link.h, player/subtitle_add.h).
inline constexpr std::string_view kLinkUnreachableKey = "subtitle-link.unreachable";
inline constexpr std::string_view kLinkNotSubtitlesKey = "subtitle-link.not-subtitles";
inline constexpr std::string_view kNoFileDialogKey = "file-dialog";
inline constexpr std::string_view kNoXdgMimeKey =
    "xdg-mime-missing";  // the tool that sets the default player
inline constexpr std::string_view kAudioReplacedKey = "audio-replaced";
inline constexpr std::string_view kSubtitlesLostKey = "subtitles-lost";
inline constexpr std::string_view kSurfaceLostKey = "surface-lost";  // the screen, not the card
// A DeviceLost that keep_cuda_loss (live/chain_verdict.h) kept against the CUDA chain: the relaunch says so.
inline constexpr std::string_view kCudaCrashKey = "cuda-crash";
inline constexpr std::string_view kSpanOddSizeKey = "span.odd-size";
inline constexpr std::string_view kExportOddSizeKey = "export.odd-size";
inline constexpr std::string_view kExportOddSourceKey = "export.odd-source";
inline constexpr std::string_view kExportFatKey = "export.fat32";
// A source that changes size: an export, whose file has a single one, and timestamps that start over where
// the container gives no other way to what follows (player/source_resize.h).
inline constexpr std::string_view kExportResizedKey = "export.resized";
inline constexpr std::string_view kStartsOverKey = "source.starts-over";
inline constexpr std::string_view kTemporalFixSizeKey = "temporal-fix.size";

// --- Code families ---

namespace detail {

// Refusal codes by family, one sentence each: a table rather than a sixty-case switch.
enum class ErrorFamily : std::uint8_t {
  Other,
  Unreadable,
  FileIo,
  DiskFull,
  GpuMemory,
  AudioOutput,
  DeviceLost,
  Cancelled,
  Setting,
  Damaged,
  Model,
  Hdr,
  Seek,
  Audio,
  Subtitles,
  CacheBusy,
  Builder,
  Component,
  Driver,
  Internal,
  Encode,
  Resized,
};

inline constexpr std::array kErrorFamilies{
    std::pair{RefusalCode::MediaUnreadable, ErrorFamily::Unreadable},
    std::pair{RefusalCode::DecoderUnavailable, ErrorFamily::Unreadable},
    std::pair{RefusalCode::DecodeFailed, ErrorFamily::Unreadable},
    std::pair{RefusalCode::HwDecodeUnavailable, ErrorFamily::Unreadable},
    std::pair{RefusalCode::TrackUnavailable, ErrorFamily::Unreadable},
    std::pair{RefusalCode::FormatUnsupported, ErrorFamily::Unreadable},
    std::pair{RefusalCode::SourceResized, ErrorFamily::Resized},
    std::pair{RefusalCode::FileUnreadable, ErrorFamily::FileIo},
    std::pair{RefusalCode::FileUnwritable, ErrorFamily::FileIo},
    std::pair{RefusalCode::IoFailed, ErrorFamily::FileIo},
    std::pair{RefusalCode::CacheIo, ErrorFamily::FileIo},
    std::pair{RefusalCode::InsufficientSpace, ErrorFamily::DiskFull},
    std::pair{RefusalCode::GpuMemoryExhausted, ErrorFamily::GpuMemory},
    std::pair{RefusalCode::AudioDeviceUnavailable, ErrorFamily::AudioOutput},
    std::pair{RefusalCode::DeviceLost, ErrorFamily::DeviceLost},
    std::pair{RefusalCode::Cancelled, ErrorFamily::Cancelled},
    std::pair{RefusalCode::ProfileUnreadable, ErrorFamily::Setting},
    std::pair{RefusalCode::FieldMissing, ErrorFamily::Setting},
    std::pair{RefusalCode::FieldType, ErrorFamily::Setting},
    std::pair{RefusalCode::FieldOutOfRange, ErrorFamily::Setting},
    std::pair{RefusalCode::FormatVersion, ErrorFamily::Setting},
    std::pair{RefusalCode::KeyUnknown, ErrorFamily::Setting},
    std::pair{RefusalCode::OptionUnknown, ErrorFamily::Setting},
    std::pair{RefusalCode::SequenceOrder, ErrorFamily::Setting},
    std::pair{RefusalCode::HashMismatch, ErrorFamily::Damaged},
    std::pair{RefusalCode::ModelUnreadable, ErrorFamily::Model},
    std::pair{RefusalCode::ModelMismatch, ErrorFamily::Model},
    std::pair{RefusalCode::OnnxMalformed, ErrorFamily::Model},
    std::pair{RefusalCode::OnnxExternalData, ErrorFamily::Model},
    std::pair{RefusalCode::OnnxUnsupported, ErrorFamily::Model},
    std::pair{RefusalCode::InputMismatch, ErrorFamily::Model},
    std::pair{RefusalCode::OperatorUnknown, ErrorFamily::Model},
    std::pair{RefusalCode::GraphInvalid, ErrorFamily::Model},
    std::pair{RefusalCode::ShapeInvalid, ErrorFamily::Model},
    std::pair{RefusalCode::HdrUnavailable, ErrorFamily::Hdr},
    std::pair{RefusalCode::SeekFailed, ErrorFamily::Seek},
    std::pair{RefusalCode::AudioCodecUnavailable, ErrorFamily::Audio},
    std::pair{RefusalCode::AudioDecodeFailed, ErrorFamily::Audio},
    std::pair{RefusalCode::SubtitleUnreadable, ErrorFamily::Subtitles},
    std::pair{RefusalCode::SubtitleFormat, ErrorFamily::Subtitles},
    std::pair{RefusalCode::SubtitleAtlasFull, ErrorFamily::Subtitles},
    std::pair{RefusalCode::SubtitleBacklog, ErrorFamily::Subtitles},
    std::pair{RefusalCode::LibassFailed, ErrorFamily::Subtitles},
    std::pair{RefusalCode::CacheBusy, ErrorFamily::CacheBusy},
    std::pair{RefusalCode::BuilderFailed, ErrorFamily::Builder},
    std::pair{RefusalCode::BuilderTimeout, ErrorFamily::Builder},
    std::pair{RefusalCode::ReceiptInvalid, ErrorFamily::Builder},
    std::pair{RefusalCode::SdkRejected, ErrorFamily::Builder},
    std::pair{RefusalCode::LibraryUnavailable, ErrorFamily::Component},
    std::pair{RefusalCode::AbiMismatch, ErrorFamily::Component},
    std::pair{RefusalCode::VendorCallFailed, ErrorFamily::Driver},
    std::pair{RefusalCode::VulkanCallFailed, ErrorFamily::Driver},
    std::pair{RefusalCode::DeviceMismatch, ErrorFamily::Driver},
    std::pair{RefusalCode::DeviceUnavailable, ErrorFamily::Driver},
    std::pair{RefusalCode::FeatureUnavailable, ErrorFamily::Driver},
    std::pair{RefusalCode::ThreadUnavailable, ErrorFamily::Internal},
    std::pair{RefusalCode::ThreadFailed, ErrorFamily::Internal},
    std::pair{RefusalCode::PacketBacklog, ErrorFamily::Internal},
    std::pair{RefusalCode::EncoderUnavailable, ErrorFamily::Encode},
    std::pair{RefusalCode::EncodeFailed, ErrorFamily::Encode},
};

inline ErrorFamily error_family(RefusalCode code) {
  for (const auto& [known, family] : kErrorFamilies)
    if (known == code) return family;
  return ErrorFamily::Other;
}

// Those of subtitles added during playback; empty for the others.
inline std::string added_subtitles_error(std::string_view key) {
  if (key == kLinkUnreachableKey) return i18n::tr("the link does not answer or refuses the download");
  if (key == kLinkNotSubtitlesKey)
    return i18n::tr("the link must lead to the ASS, SRT or WebVTT file itself, not to a page or an archive");
  if (key == kNoFileDialogKey)
    return i18n::tr("the file dialog could not open: drop the file on the window instead");
  return {};
}

// The refusals their key names, before their family; empty for the others.
inline std::string keyed_error(std::string_view key) {
  if (std::string added = added_subtitles_error(key); !added.empty()) return added;
  if (key == kDolbyVision5Key)
    return i18n::tr("Dolby Vision profile 5 is not supported (no HDR10 or SDR picture in this file)");
  if (key == kAudioOnlyKey) return i18n::tr("this file has sound only, no picture to play");
  if (key == kVideoCodecKey) return i18n::tr("this video format is not supported");
  if (key == kFileMissingKey) return i18n::tr("the file is not there (moved, or its drive is unplugged)");
  if (key == kFolderKey) return i18n::tr("this is a folder, not a video");
  if (key == kNoAnswerKey) return i18n::tr("its disk or network share does not answer");
  if (key == kImageSubtitlesKey)
    return i18n::tr("image subtitles (PGS, VobSub) are not supported: no subtitles");
  if (key == kNoXdgMimeKey)
    return i18n::tr(
        "xdg-mime not found (xdg-utils package): right-click a video > Open with > Kirari and "
        "tick \"always\"");
  if (key == kAudioReplacedKey)
    return i18n::tr("the audio track of your languages cannot be played: another one plays instead");
  if (key == kSubtitlesLostKey)
    return i18n::tr("the subtitles could not be drawn: playback continues without them");
  if (key == kSurfaceLostKey)
    return i18n::tr("the display was turned off or disconnected: restart the player");
  if (key == kSpanOddSizeKey)
    return i18n::tr("this SPAN model needs even work dimensions: choose ArtCNN or an even working size");
  if (key == kExportOddSizeKey)
    return i18n::tr("export needs even width and height: choose a fixed output resolution");
  if (key == kExportOddSourceKey)
    return i18n::tr("export is unavailable for an odd-sized source because decoding would crop it");
  if (key == kExportFatKey)
    return i18n::tr(
        "this drive is FAT32, where a file stops at 4 GiB: choose a folder on an NTFS, exFAT or "
        "ext4 drive");
  if (key == kExportResizedKey)
    return i18n::tr("the video changes size partway, and an exported file keeps a single size");
  if (key == kStartsOverKey)
    return i18n::tr("the video changes size and its timestamps start over: what follows cannot be reached");
  if (key == kTemporalFixSizeKey)
    return i18n::tr("temporal stabilization needs even work dimensions (multiples of four at half size)");
  return {};
}
}  // namespace detail

// --- Sentence shown ---

// The GPU engine: the refused driver and the exceeded timeout say what helps, the rest stays general.
inline std::string builder_error(RefusalCode code) {
  if (code == RefusalCode::SdkRejected)
    return i18n::tr("the GPU engine could not be prepared: update the graphics driver");
  if (code == RefusalCode::BuilderTimeout)
    return i18n::tr("the GPU engine took too long to prepare: try again");
  return i18n::tr("the GPU engine could not be prepared");
}

inline std::string visible_error(const Refusal& refusal) {
  if (std::string keyed = detail::keyed_error(refusal.key); !keyed.empty()) return keyed;
  switch (detail::error_family(refusal.code)) {
    case detail::ErrorFamily::Unreadable:
      return i18n::tr("the file cannot be read (unknown format, damaged or missing)");
    case detail::ErrorFamily::FileIo:
      return i18n::tr("a file could not be read or written");
    case detail::ErrorFamily::DiskFull:
      return i18n::tr("not enough disk space");
    case detail::ErrorFamily::GpuMemory:
      return i18n::tr("not enough GPU memory");
    case detail::ErrorFamily::AudioOutput:
      return i18n::tr("the audio output changed or is unavailable");
    case detail::ErrorFamily::DeviceLost:
      return i18n::tr("the graphics card stopped responding: restart the player");
    case detail::ErrorFamily::Cancelled:
      return i18n::tr("cancelled");
    case detail::ErrorFamily::Setting:
      return i18n::tr("a setting or option has a value the player does not accept");
    case detail::ErrorFamily::Damaged:
      return i18n::tr("a downloaded file is damaged: try again");
    case detail::ErrorFamily::Model:
      return i18n::tr("the model file is missing or cannot be used");
    case detail::ErrorFamily::Hdr:
      return i18n::tr("HDR is not available on this display");
    case detail::ErrorFamily::Seek:
      return i18n::tr("this position cannot be reached in the file");
    case detail::ErrorFamily::Audio:
      return i18n::tr("the audio track cannot be played");
    case detail::ErrorFamily::Subtitles:
      return i18n::tr("the subtitles cannot be shown");
    case detail::ErrorFamily::CacheBusy:
      return i18n::tr("another player window is preparing the same engine: try again in a moment");
    case detail::ErrorFamily::Builder:
      return builder_error(refusal.code);
    case detail::ErrorFamily::Component:
      return i18n::tr("a component of the player is missing or out of date: reinstall it");
    case detail::ErrorFamily::Driver:
      return i18n::tr("the graphics card or its driver refused an operation");
    case detail::ErrorFamily::Internal:
      return i18n::tr("an internal task failed: restart the player");
    case detail::ErrorFamily::Encode:
      return i18n::tr("the export could not encode the video");
    case detail::ErrorFamily::Resized:
      return i18n::tr("the video changes size too often to be played");
    case detail::ErrorFamily::Other:
      break;
  }
  return i18n::tr_format("error {} (details in the log)", name(refusal.code));
}

// An update's failure (updater.h, update_install.h): their refusals already say the cause in the interface's
// language (no network, manifest expired, a copy that cannot update itself), which a family's sentence would
// turn into a wrong one ("the file cannot be read"). The family's sentence stays for a refusal without its
// own text, a full disk and a cancellation.
inline std::string update_error(const Refusal& refusal) {
  const detail::ErrorFamily family = detail::error_family(refusal.code);
  if (refusal.detail.empty() || family == detail::ErrorFamily::DiskFull ||
      family == detail::ErrorFamily::Cancelled)
    return visible_error(refusal);
  return refusal.detail;
}

}  // namespace kirari::app::play
