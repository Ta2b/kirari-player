// The edges of a coded picture its container asks to hide: black bars or a damaged border the author left in
// the stream and out of the picture. Matroska's PixelCrop, which mpv follows too, and the clean aperture of
// MP4, which mpv leaves out and the ffmpeg tool follows.
#pragma once

struct AVCodecParameters;
struct AVFrame;
struct AVRational;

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

// The pixel shape of a Matroska that hides its edges, from the one FFmpeg reads. The standard gives the
// display size of what is shown, and FFmpeg divides it so; MKVToolNix, where most of these files come from,
// leaves the display size of the whole picture, which would stretch what is shown. Read on the whole picture,
// as mpv does (demuxer-mkv-crop-compat), unless the shape FFmpeg reads is the stream's own, or square.
AVRational shown_shape(const AVRational& read, const AVCodecParameters& par);

// The frame's crop, if it still has the size the container announced: a stream that changes its size on the
// way is no longer the picture the container describes. FFmpeg's own fields carry it to to_decoded_frame.
void ask_crop(AVFrame& frame, const PictureCrop& crop, const AVCodecParameters& announced);

}  // namespace kirari::media
