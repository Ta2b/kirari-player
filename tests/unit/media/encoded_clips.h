// Short clips in formats no encoder of our FFmpeg writes on every platform (HEVC, AV1), kept as base64: no
// binary file enters the repository. 64x64 at 24000/1001 fps. The first and the last: 36 images, uniform luma
// per image like the clips of clip_writer.h (frame_of_flat_luma), one keyframe every 12.
#pragma once

#include <filesystem>

namespace kirari::media::test {

// Closed GOP (IDR), 8 B-frames: the IDR gives several ready images back at once.
std::filesystem::path closed_gop_hevc();
// As broadcasters send HLG: the SPS and the container say the BT.2020 curve, which an SDR set reads, and a
// SEI beside the images says HLG.
std::filesystem::path signalled_hlg_hevc();
// PQ, its HDR10 metadata in the images only, as a transport stream carries them: the container has none.
std::filesystem::path image_hdr10_hevc();
// PQ BT.2020 for the container alone: the stream says nothing of its colour.
std::filesystem::path container_pq_hevc();
// 58x62 pixels shown of the 64x64 coded: 6 columns cropped on the left and 2 rows at the top. The luma of
// coded column x is 16 + 2x.
std::filesystem::path cropped_h264();
// With 5 decoding threads or more, dav1d keeps several images ahead.
std::filesystem::path av1();

}  // namespace kirari::media::test
