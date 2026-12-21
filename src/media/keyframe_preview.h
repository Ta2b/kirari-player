// The seek bar thumbnails: the keyframe closest to an instant, read by a demuxer and a software decoder
// separate from playback, reduced to a few hundred pixels in 8-bit RGBA. Like YouTube or mpv (thumbfast): a
// keyframe and not the exact image, to decode only one image per thumbnail; the offset goes from 0 to the
// interval between keyframes (often 2 to 10 s in an encoded episode). Decoding a keyframe is also what the
// calibration's still images use (stills.cpp).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <stop_token>
#include <vector>

#include "core/frame.h"
#include "core/types.h"

namespace kirari::media {

class Demuxer;
class VideoDecoder;
struct TrackInfo;

// The first image decoded after a seek to the keyframe nearest target_us; nothing if the seek or decoding
// fails (at most 400 packets read) or if stop is requested.
std::optional<DecodedFrame> keyframe_at(Demuxer& demuxer, VideoDecoder& decoder, int track,
                                        std::int64_t target_us, const std::stop_token& stop = {});

// A thumbnail: 8-bit RGBA, full alpha, row by row without padding.
struct PreviewImage {
  int width = 0;
  int height = 0;
  std::int64_t pts_us = kNoPts;
  std::vector<std::uint8_t> rgba;
};

// frame reduced to width pixels wide (height at the displayed aspect ratio, even: pixel_aspect is the track's
// pixel shape, the SAR of an anamorphic DVD), each pixel the average of 4 × 4 points of the image.
// FormatUnsupported refusal: HDR or wide-gamut image (its colors cannot be read in sRGB without the chain),
// format or memory not handled.
std::expected<PreviewImage, Refusal> preview_of(const DecodedFrame& frame, int width,
                                                double pixel_aspect = 1.0);

class KeyframePreview {
 public:
  // Refused: unreadable file, no video track, HDR video, decoder missing. stop interrupts opening, and the
  // reads of at() (a retry on a hesitating share included) through Demuxer::interrupt.
  static std::expected<KeyframePreview, Refusal> open(const std::filesystem::path& file, int width,
                                                      std::stop_token stop = {});
  KeyframePreview(KeyframePreview&&) noexcept;
  KeyframePreview& operator=(KeyframePreview&&) noexcept;
  ~KeyframePreview();

  // The thumbnail of the keyframe nearest target_us; DecodeFailed refusal if stop is requested along the way.
  std::expected<PreviewImage, Refusal> at(std::int64_t target_us);
  // The file's duration; 0: unknown.
  std::int64_t duration_us() const;

 private:
  struct State;
  explicit KeyframePreview(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

}  // namespace kirari::media
