// The edges of a coded picture its container asks to hide (picture_crop.h).
#include "media/picture_crop.h"

#include <cstddef>
#include <cstdint>

#include "media/video_bounds.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/packet.h>
#include <libavutil/frame.h>
#include <libavutil/intreadwrite.h>
}

namespace kirari::media {
namespace {

// AV_PKT_DATA_FRAME_CROPPING: four 32-bit little-endian numbers, top, bottom, left, right.
constexpr std::size_t kCropBytes = 16;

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
  const AVPacketSideData* data =
      av_packet_side_data_get(par.coded_side_data, par.nb_coded_side_data, AV_PKT_DATA_FRAME_CROPPING);
  if (data == nullptr || data->size < kCropBytes) return {};
  const std::int64_t top = AV_RL32(data->data);
  const std::int64_t bottom = AV_RL32(data->data + 4);
  const std::int64_t left = AV_RL32(data->data + 8);
  const std::int64_t right = AV_RL32(data->data + 12);
  if (top + bottom + left + right == 0) return {};
  const Span columns = kept(par.width, left, right);
  const Span lines = kept(par.height, top, bottom);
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

void ask_crop(AVFrame& frame, const PictureCrop& crop, const AVCodecParameters& announced) {
  if (!crop.any() || frame.width != announced.width || frame.height != announced.height) return;
  frame.crop_top = static_cast<std::size_t>(crop.top);
  frame.crop_bottom = static_cast<std::size_t>(crop.bottom);
  frame.crop_left = static_cast<std::size_t>(crop.left);
  frame.crop_right = static_cast<std::size_t>(crop.right);
}

}  // namespace kirari::media
