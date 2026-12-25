// The edges of a coded picture its container asks to hide (Matroska PixelCrop, MP4 clean aperture): black
// bars or a damaged border the author left in the stream and out of the picture. Followed like mpv does.
#pragma once

struct AVCodecParameters;
struct AVFrame;

namespace kirari::media {

// Columns and lines to hide on each side.
struct PictureCrop {
  int top = 0;
  int bottom = 0;
  int left = 0;
  int right = 0;
  constexpr bool any() const { return top > 0 || bottom > 0 || left > 0 || right > 0; }
  // A picture in GPU memory only loses its right and its bottom (av_frame_apply_cropping).
  constexpr bool needs_host() const { return top > 0 || left > 0; }
  friend bool operator==(const PictureCrop&, const PictureCrop&) = default;
};

// What the container asks, on the size it announces. The top and the left are rounded up to an even number,
// two columns or lines sharing one of chroma, and the right and the bottom so that what remains is even too.
// Nothing asked, or a request that would leave no playable picture: no crop.
PictureCrop container_crop(const AVCodecParameters& par);

// The frame's crop, if it still has the size the container announced: a stream that changes its size on the
// way is no longer the picture the container describes. FFmpeg's own fields carry it to to_decoded_frame.
void ask_crop(AVFrame& frame, const PictureCrop& crop, const AVCodecParameters& announced);

}  // namespace kirari::media
