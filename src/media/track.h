// A file's tracks and chapters, as the container describes them. No FFmpeg header here: the modules that
// decode themselves (audio, subs) reach AVCodecParameters through CodecParameters::av().
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/frame.h"
#include "core/types.h"
#include "media/picture_crop.h"

struct AVCodecParameters;

namespace kirari::media {

enum class TrackKind : std::uint8_t { Video, Audio, Subtitle, Attachment };

struct Rational {
  int num = 0;
  int den = 1;
  friend bool operator==(const Rational&, const Rational&) = default;
};

// Immutable copy of a track's codec parameters.
class CodecParameters {
 public:
  static std::expected<std::shared_ptr<const CodecParameters>, Refusal> copy_of(
      const AVCodecParameters& source);
  ~CodecParameters();
  CodecParameters(const CodecParameters&) = delete;
  CodecParameters& operator=(const CodecParameters&) = delete;

  const AVCodecParameters& av() const { return *params_; }
  // Codec private data: ASS header, AAC configuration, an attachment's font.
  std::span<const std::byte> extradata() const;

 private:
  explicit CodecParameters(AVCodecParameters* params) : params_(params) {}
  AVCodecParameters* params_;
};

struct TrackInfo {
  int index = -1;  // stream index in the container
  TrackKind kind = TrackKind::Video;
  std::string codec;     // FFmpeg short name: "mpeg4", "aac", "ass", "ttf"
  std::string language;  // container tag ("jpn", "en-US"), empty if absent
  std::string title;
  bool is_default = false;
  bool forced = false;
  bool attached_picture = false;  // cover image: never chosen as video
  bool original = false;          // the content's original language (Matroska's FlagOriginal)
  bool commentary = false;
  bool hearing_impaired = false;
  // The broadcast programs that name it, each one a picture with its sounds and subtitles (MPEG-TS); empty:
  // none does, or the container has no programs.
  std::vector<int> programs;
  std::int64_t duration_us = 0;  // 0 if unknown

  // Video: logical size of the picture, without the edges the container hides; not rounded.
  int width = 0;
  int height = 0;
  PictureCrop crop;  // the edges the container hides, already out of width and height
  // Size of the pixels handed to the chain by to_decoded_frame (frame_data.cpp), possibly cropped.
  constexpr int decoded_width() const { return chain_dimension(width); }
  constexpr int decoded_height() const { return chain_dimension(height); }
  constexpr bool decoded_crop() const { return decoded_width() != width || decoded_height() != height; }
  Rational frame_rate;  // average rate, {0, 1} if unknown; the film's if telecined
  // Interlaced at 29.97 fps, 3:2 telecine that comes out at 23.976 (Deinterlacer, InverseTelecine).
  bool inverse_telecine = false;
  // Announced at 29.97 fps, film at 23.976 whose pictures say they repeat a field (media/pulldown.h). Its
  // interlaced passages, if any, are telecine or video (Deinterlacer, FilmPassages).
  bool soft_telecine = false;
  constexpr bool telecined() const { return inverse_telecine || soft_telecine; }
  // The container tags the track interlaced, and the measurement (FieldAlignmentMeter) saw that both fields
  // of each image are from the same instant: fieldmatch stitches them back before bwdif
  // (FieldMode::MatchFields).
  bool interlaced = false;
  bool field_match = false;
  // Its images are rebuilt from their fields: Deinterlacer needs every line of them, and the repeated fields
  // the pictures announce.
  constexpr bool in_fields() const { return interlaced || telecined(); }
  // The analysis may take its images reduced by NVDEC: neither the fields nor the hidden edges would come out
  // of them.
  constexpr bool reducible() const { return !in_fields() && !crop.any(); }
  Rational sample_aspect;  // pixel shape (SAR): the stream's, otherwise the container's; {0, 1} if unknown
  // What the container tags (codecpar): nothing if unset, or outside these three values.
  std::optional<ColorMatrix> color_matrix;
  bool full_range = false;
  // The colour of the decoded frames where it is not the one the container tags, which it replaces: after a
  // change of size (follow_resize), or given beside the images (media/signalled_color.h).
  std::optional<ColorInfo> frame_color;
  int dolby_vision_profile = 0;  // the container's Dolby Vision configuration; 0: none

  int sample_rate = 0;  // audio
  int channels = 0;

  std::string filename;  // attachment
  std::string mime_type;

  std::shared_ptr<const CodecParameters> parameters;
};

// The color of a video track as the container and the stream tag it, guessed as for a decoded image (same
// rules): known before the first image. Nothing for a track that is not video, or whose color falls outside
// core/frame.h's vocabulary.
std::optional<ColorInfo> track_color(const TrackInfo& track);

// The stream changed size on the way, and the container still announces the first one: the track takes the
// size, the pixel shape and the colour of `seen`, a frame decoded after the change. Its rate stays the
// container's, which one frame does not give.
void follow_resize(TrackInfo& track, const DecodedFrame& seen);

// The planar format, read by both ingestions, in which a CUDA chain receives the images of a track that NVDEC
// does not take: 4:4:4, whose surfaces no ingestion reads (frame_data.h), and over 8 bits H.264 before the
// RTX 50 series or a picture whose top or left edge the file hides (PictureCrop::needs_host). Nothing for the
// others: NVDEC's interleaved chroma, a 4:2:2 that only CUDA reads whole, or a container that does not say.
// Judged from the track alone, not from what the card decodes: an AV1 track that an RTX 20 leaves to the CPU
// gets nothing either.
std::optional<PixelFormat> software_planar_format(const TrackInfo& track);

// Why the video track's images would be refused (no decoder for them, pixel format nothing converts, RGB,
// matrix or transfer outside the vocabulary), stated at probing rather than at the first image, once the
// chain is built. Nothing if they can be read, or if the container does not say.
std::optional<Refusal> unreadable_video(const TrackInfo& track);

struct Chapter {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;  // the start when the container gives no end
  std::string title;
};

// Attachment libass can load as a font: non-empty name and data, font MIME type, or failing that a font
// extension (badly tagged MKVs).
bool is_font(const TrackInfo& track);
// The name and MIME type of an attachment say it is a font: decided before copying its bytes.
bool is_font_attachment(std::string_view filename, std::string_view mime_type);

}  // namespace kirari::media
