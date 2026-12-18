// Clips shared by the media tests.
#pragma once

#include <filesystem>
#include <string>

#include "clip_writer.h"

namespace kirari::media::test {

inline constexpr std::int64_t kFrameUs = 40'000;  // 25 im/s
inline constexpr char kFontBytes[] = "OTTO police factice";

// Lossless FFV1, 30 images 64x48 at 25 fps; jpn and eng audio (default); complete fre subtitles (default) and
// forced fre; a font; 3 chapters.
ClipSpec full_clip();
// MPEG-4, one keyframe every 10 images, uniform luma per image; one audio and one subtitle, for the exact
// seek and the source thread.
ClipSpec seek_clip();
// FFV1 10 bits, BT.2020, PQ, siting haut-gauche, HDR10.
ClipSpec hdr_clip();
// MP4, MPEG-4 with B-frames, 24000/1001 fps.
ClipSpec bframes_clip();
// MPEG-4, one keyframe every 10 images, the first video at image 5; audio that starts at 0.
ClipSpec late_video_clip();

// Encoded by a named GPU encoder (h264_nvenc…): 36 images 256x144 at 25 fps, one keyframe every 12, uniform
// luma per image; 144 lines is not a multiple of the macroblocks, the decoded image is cropped.
ClipSpec gpu_clip(const std::string& encoder);

// Eighteen still shots of 6 s at 24 fps (FFV1 320x180, limited BT.709), one keyframe per shot: the first
// dark, the fifth bright. Replaces, for the tests, the calibration video that is no longer shipped.
ClipSpec shots_clip();

// Writes the clip and fails the test if it could not be written.
std::filesystem::path require_clip(const ClipSpec& spec);
// Like require_clip, but SKIP with the reason if the encoder does not open here (no NVIDIA GPU in CI).
std::filesystem::path require_gpu_clip(const ClipSpec& spec);

}  // namespace kirari::media::test
