// An owned FFmpeg image: av_frame_free at its end, without an FFmpeg header here.
#pragma once

#include <memory>

struct AVFrame;

namespace kirari::exporter {

struct OwnedFrameFree {
  void operator()(AVFrame* frame) const noexcept;  // export_writer.cpp
};
using OwnedFrame = std::unique_ptr<AVFrame, OwnedFrameFree>;

}  // namespace kirari::exporter
