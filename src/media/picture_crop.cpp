// The edges of a coded picture its container asks to hide (picture_crop.h).
#include "media/picture_crop.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "media/video_bounds.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/packet.h>
#include <libavutil/frame.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/rational.h>
}

namespace kirari::media {
namespace {

// AV_PKT_DATA_FRAME_CROPPING: four 32-bit little-endian numbers, top, bottom, left, right.
constexpr std::size_t kCropBytes = 16;
// A display size in whole pixels rounds the shape it gives: one line in 360. Beyond, another shape is meant.
constexpr double kSameShape = 0.003;
constexpr std::int64_t kMaxTerm = std::int64_t{1} << 24;

// The request as the container writes it; nothing when it hides no edge.
struct Asked {
  std::int64_t top = 0;
  std::int64_t bottom = 0;
  std::int64_t left = 0;
  std::int64_t right = 0;
};
std::optional<Asked> asked_of(const AVCodecParameters& par) {
  const AVPacketSideData* data =
      av_packet_side_data_get(par.coded_side_data, par.nb_coded_side_data, AV_PKT_DATA_FRAME_CROPPING);
  if (data == nullptr || data->size < kCropBytes) return std::nullopt;
  const Asked asked{.top = AV_RL32(data->data),
                    .bottom = AV_RL32(data->data + 4),
                    .left = AV_RL32(data->data + 8),
                    .right = AV_RL32(data->data + 12)};
  if (asked.top + asked.bottom + asked.left + asked.right == 0) return std::nullopt;
  return asked;
}

// What remains of a side of `size` once the two edges are hidden: the first edge, rounded up to even, and the
// even length after it. A length under 2: nothing left.
struct Span {
  std::int64_t first = 0;
  std::int64_t length = 0;
};
Span kept(std::int64_t size, std::int64_t before, std::int64_t after) {
  const std::int64_t first = before + before % 2;
  const std::int64_t left = size - first - after;
  return {.first = first, .length = left < 2 ? 0 : left - left % 2};
}

}  // namespace

PictureCrop container_crop(const AVCodecParameters& par) {
  const std::optional<Asked> asked = asked_of(par);
  if (!asked) return {};
  const Span columns = kept(par.width, asked->left, asked->right);
  const Span lines = kept(par.height, asked->top, asked->bottom);
  if (columns.length == 0 || lines.length == 0) return {};
  // Within par's size from here on: they fit in an int.
  const auto width = static_cast<int>(columns.length);
  const auto height = static_cast<int>(lines.length);
  if (video_out_of_bounds(width, height)) return {};
  return {.top = static_cast<int>(lines.first),
          .bottom = par.height - static_cast<int>(lines.first) - height,
          .left = static_cast<int>(columns.first),
          .right = par.width - static_cast<int>(columns.first) - width};
}

AVRational shown_shape(const AVRational& read, const AVCodecParameters& par) {
  const std::optional<Asked> asked = asked_of(par);
  if (!asked || read.num <= 0 || read.den <= 0) return read;
  const std::int64_t width = par.width - asked->left - asked->right;
  const std::int64_t height = par.height - asked->top - asked->bottom;
  if (width <= 0 || height <= 0) return read;
  // From the proportions of what is shown to those of the whole picture.
  AVRational widened{1, 1};
  av_reduce(&widened.num, &widened.den, width * par.height, par.width * height, kMaxTerm);
  const AVRational whole = av_mul_q(read, widened);
  // A stream that says nothing, or square as encoders write by default, settles nothing.
  const AVRational& stream = par.sample_aspect_ratio;
  const bool told = stream.num > 0 && stream.den > 0 && stream.num != stream.den;
  const auto away = [&stream](const AVRational& shape) {
    return std::abs(av_q2d(shape) / av_q2d(stream) - 1.0);
  };
  // Square is also what a file without a display size gives, whatever its stream says.
  if (read.num == read.den) return told && away(whole) <= kSameShape ? whole : read;
  return told && away(read) <= kSameShape && away(read) < away(whole) ? read : whole;
}

void ask_crop(AVFrame& frame, const PictureCrop& crop, const AVCodecParameters& announced) {
  if (!crop.any() || frame.width != announced.width || frame.height != announced.height) return;
  frame.crop_top = static_cast<std::size_t>(crop.top);
  frame.crop_bottom = static_cast<std::size_t>(crop.bottom);
  frame.crop_left = static_cast<std::size_t>(crop.left);
  frame.crop_right = static_cast<std::size_t>(crop.right);
}

}  // namespace kirari::media
