// HLG sent for two audiences: the stream tags the BT.2020 curve, which an SDR set reads, and a message beside
// the images (alternative_transfer_characteristics, ITU-R BT.2100 and ETSI TS 101 154) gives HLG to the
// others. The decoder applies it; an MKV or an MP4, whose tags are read without decoding, only knows the
// first.
#pragma once

#include "media/demuxer.h"

namespace kirari::media {

// Decodes one image of a track tagged BT.2020 without an HDR curve, and gives the track its colour if it is
// HDR (TrackInfo::frame_color). Nothing is read on any other track. The demuxer then starts again from the
// beginning.
void settle_color(Demuxer& demuxer, int video_track);

}  // namespace kirari::media
