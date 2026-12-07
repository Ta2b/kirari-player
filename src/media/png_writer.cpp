// Une image RGBA 8 bits en PNG (png_writer.h).
#include "media/png_writer.h"

#include <cstring>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
}

#include "core/file_sync.h"
#include "media/av_util.h"

namespace kirari::media {

std::expected<void, Refusal> write_png(const std::filesystem::path& file, int width, int height,
                                       std::span<const std::uint8_t> rgba) {
  if (width <= 0 || height <= 0 ||
      rgba.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U)
    return refuse(RefusalCode::FieldOutOfRange, "image PNG : taille et pixels ne s'accordent pas");
  const AVCodec* codec = avcodec_find_encoder(AV_CODEC_ID_PNG);
  if (codec == nullptr) return refuse(RefusalCode::LibraryUnavailable, "encodeur PNG absent de FFmpeg");
  const CodecContextPtr context(avcodec_alloc_context3(codec));
  const FramePtr frame(av_frame_alloc());
  const PacketPtr packet(av_packet_alloc());
  if (!context || !frame || !packet) return refuse(RefusalCode::DecodeFailed, "image PNG");
  context->width = width;
  context->height = height;
  context->pix_fmt = AV_PIX_FMT_RGB24;
  context->time_base = {1, 1};
  if (const int error = avcodec_open2(context.get(), codec, nullptr); error < 0)
    return refuse_av(RefusalCode::DecodeFailed, "avcodec_open2 (PNG)", error);
  frame->width = width;
  frame->height = height;
  frame->format = AV_PIX_FMT_RGB24;
  // La capture est en sRGB (ScreenCapture) : le dire au fichier, que l'encodeur marque d'un bloc sRGB.
  frame->color_primaries = AVCOL_PRI_BT709;
  frame->color_trc = AVCOL_TRC_IEC61966_2_1;
  if (const int error = av_frame_get_buffer(frame.get(), 0); error < 0)
    return refuse_av(RefusalCode::DecodeFailed, "av_frame_get_buffer (PNG)", error);
  // L'alpha de l'écran est plein : un PNG RGB est un quart plus léger.
  const std::uint8_t* from = rgba.data();
  for (int y = 0; y < height; ++y) {
    std::uint8_t* to = frame->data[0] + static_cast<std::ptrdiff_t>(y) * frame->linesize[0];
    for (int x = 0; x < width; ++x, from += 4, to += 3) std::memcpy(to, from, 3);
  }
  if (const int error = avcodec_send_frame(context.get(), frame.get()); error < 0)
    return refuse_av(RefusalCode::DecodeFailed, "avcodec_send_frame (PNG)", error);
  if (const int error = avcodec_receive_packet(context.get(), packet.get()); error < 0)
    return refuse_av(RefusalCode::DecodeFailed, "avcodec_receive_packet (PNG)", error);

  return core::write_atomic(file, std::span(reinterpret_cast<const std::byte*>(packet->data),
                                            static_cast<std::size_t>(packet->size)));
}

}  // namespace kirari::media
