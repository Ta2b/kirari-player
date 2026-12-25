// Small test clips, generated in the build folder by libavformat and FFmpeg's native encoders: no binary file
// enters the repository.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include <libavcodec/defs.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
}

namespace kirari::media::test {

enum class VideoCodec : std::uint8_t { Mpeg4, Mpeg2, Flv1, Ffv1 };  // Flv1 has no B-frames
// The two fields of an image of a clip in shots: from the same film image; from the images of a 2:3 pulldown,
// four of the film for five of the video; or from two instants, as a camera films them.
enum class Fields : std::uint8_t { Progressive, Telecined, Native };

// A coded picture of an NTSC DVD: the instant each of its fields shows, and the flags its header carries. It
// lasts two fields, three with repeat_first.
struct CodedPicture {
  int top = 0;
  int bottom = 0;
  bool progressive = true;
  bool top_first = true;
  bool repeat_first = false;
};

struct AudioSpec {
  std::string language;
  std::string title;
  bool is_default = false;
  // FFmpeg encoder of a pure tone, instead of the PCM: "tta", "wavpack", "adpcm_ms" (that
  // the player does not read), "truehd" (1200 packets per second), or "aac".
  std::string encoder;
};

struct SubtitleEvent {
  std::int64_t start_ms = 0;
  std::int64_t duration_ms = 0;
  std::string text;
};

struct SubtitleSpec {
  std::string language;
  std::string title;
  bool is_default = false;
  bool forced = false;
  std::vector<SubtitleEvent> events;
  bool image = false;  // a PGS track instead of ASS, without events: the writer draws no picture
  bool commentary = false;
  bool hearing_impaired = false;
};

struct AttachmentSpec {
  std::string filename;
  std::string mime_type;
  std::string data;
};

struct ChapterSpec {
  std::int64_t start_ms = 0;
  std::int64_t end_ms = 0;
  std::string title;
};

struct ColorSpec {
  AVColorPrimaries primaries = AVCOL_PRI_UNSPECIFIED;
  AVColorTransferCharacteristic transfer = AVCOL_TRC_UNSPECIFIED;
  AVColorSpace matrix = AVCOL_SPC_UNSPECIFIED;
  AVColorRange range = AVCOL_RANGE_UNSPECIFIED;
  AVChromaLocation siting = AVCHROMA_LOC_UNSPECIFIED;
  bool hdr10 = false;  // mastering BT.2020 1000 / 0,0001 nits, MaxCLL 1000, MaxFALL 400
};

struct ClipSpec {
  std::string name;                    // file name in the clips folder
  std::string container = "matroska";  // or "mp4", "avi", "mpegts", "vob", "flv"
  bool m2ts = false;                   // "mpegts" as on a Blu-ray: 192-byte packets, TrueHD allowed
  VideoCodec codec = VideoCodec::Ffv1;
  AVPixelFormat pixel_format = AV_PIX_FMT_YUV420P;
  int width = 64;
  int height = 48;
  int frames = 30;
  AVRational frame_rate{25, 1};
  int gop = 10;
  AVFieldOrder field_order = AV_FIELD_UNKNOWN;  // what the container says of the fields (Matroska FieldOrder)
  AVRational sample_aspect{0, 1};               // pixel shape (SAR); {0, 1}: square, unstated
  // The pixel shape the container alone gives, which the stream does not; {0, 1}: sample_aspect, in both.
  AVRational container_aspect{0, 1};
  // The edges the container asks to hide: top, bottom, left, right (Matroska PixelCrop, MP4 clean aperture).
  std::array<std::uint32_t, 4> hidden_edges{};
  int b_frames = 0;
  // pts of each image in steps of 1/frame_rate (variable-rate video); empty: 0, 1, 2… A clip at thousands of
  // images per second takes one-millisecond steps.
  std::vector<std::int64_t> frame_ticks;
  int video_delay = 0;  // pts of the first video image, in images; audio starts at audio_start_ms
  std::int64_t audio_start_ms = 0;
  // From when to when the PCM tracks have no packet: a hole, a late start or an early end. {0, 0}: none.
  std::pair<std::int64_t, std::int64_t> audio_hole_ms;
  ColorSpec color;
  // Side video tracks without packets (MPEG-4): announced width and height, beside the main video.
  std::vector<std::pair<int, int>> extra_videos;
  bool extra_videos_first = false;  // before the main video, which has the default flag
  std::vector<AudioSpec> audio;     // stereo 48 kHz: 16-bit PCM in 20 ms packets, unless `encoder`
  // "mpegts": the tracks of each broadcast program, in the order they are added (the side videos, the main
  // one and the sounds); empty: a single program holds them all.
  std::vector<std::vector<unsigned>> programs;
  std::vector<SubtitleSpec> subtitles;
  // True: the subtitle lines are interleaved with the images by timestamp, as in a real file; false: they all
  // follow the images, at the end of the file.
  bool interleave_subtitles = false;
  std::vector<AttachmentSpec> attachments;
  std::vector<ChapterSpec> chapters;
  // Named FFmpeg encoder (h264_nvenc, hevc_nvenc, av1_nvenc…) instead of `codec`'s: uniform luma per image
  // like Mpeg4, constant qp. Empty: `codec`'s native encoder.
  std::string encoder;
  // Still shots (FFV1): shot_frames > 0, shot n / shot_frames, a soft gradient around its luma
  // shot_lumas[shot] and a specific chroma; hard cut from one shot to the next.
  int shot_frames = 0;
  std::vector<int> shot_lumas;
  std::vector<int> flash_images;  // the images of a still shot drawn white
  // Not Progressive: a moving pattern instead of the gradient, top field first, and shot_frames counts the
  // instants filmed.
  Fields fields = Fields::Progressive;
  int drawing_instants = 1;  // how many instants filmed in a row show the same drawing, within a shot
  // Mpeg2 only: the clip picture by picture instead of `frames`, at 30000/1001, each picture stamped where
  // the fields before it end. A bright square tells the instant of each line (square_slot).
  std::vector<CodedPicture> pictures;
};

// Writes the clip (temporary file then rename) and returns its path.
std::expected<std::filesystem::path, std::string> write_clip(const ClipSpec& spec);

// The two clips, in "mpegts", end to end in one file, `name`: a capture that changes on the way. The second
// one's video_delay carries on the first one's timestamps; at 0, they start over.
std::expected<std::filesystem::path, std::string> join_clips(const std::string& name, const ClipSpec& first,
                                                             const ClipSpec& second);

// Why the clip's video encoder does not open on this machine (absent from this FFmpeg build, no GPU, driver),
// std::nullopt if it opens.
std::optional<std::string> encoder_unavailable(const ClipSpec& spec);

// Lossless pattern (FFV1): value of plane (0 Y, 1 U, 2 V) at point (x, y) of image n, on 8 or 10 bits.
int pattern(int plane, int x, int y, int n, int bits);

// Lossy pattern (MPEG-4, MPEG-2): uniform luma specific to each image, chroma 128.
int flat_luma(int n);
// Image whose decoded uniform luma equals `value` (within ±3), or -1.
int frame_of_flat_luma(int value);

// Clip of coded pictures: the square moves by one slot of kSquareSlot pixels per instant, and comes back
// after kSquareSlots.
inline constexpr int kSquareSlot = 16;
inline constexpr int kSquareSlots = 16;

inline constexpr char kAssHeader[] =
    "[Script Info]\nScriptType: v4.00+\nPlayResX: 64\nPlayResY: 48\n\n"
    "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
    "BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
    "Alignment, "
    "MarginL, MarginR, MarginV, Encoding\n"
    "Style: "
    "Default,Sans,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n\n"
    "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";

}  // namespace kirari::media::test
