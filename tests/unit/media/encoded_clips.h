// Two short clips in formats no encoder of our FFmpeg writes on every platform (HEVC, AV1), kept as base64:
// no binary file enters the repository. 36 images 64x64 at 24000/1001 fps, uniform luma per image like the
// clips of clip_writer.h (frame_of_flat_luma), one keyframe every 12.
#pragma once

#include <filesystem>

namespace kirari::media::test {

// Closed GOP (IDR), 8 B-frames: the IDR gives several ready images back at once.
std::filesystem::path closed_gop_hevc();
// With 5 decoding threads or more, dav1d keeps several images ahead.
std::filesystem::path av1();

}  // namespace kirari::media::test
