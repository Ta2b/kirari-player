// Le logo de l'accueil (logo.h) : décodage PNG par FFmpeg, texture inscrite auprès d'ImGui.
#include "app/play/ui/logo.h"

#include <cstring>
#include <memory>

#include <SDL3/SDL_surface.h>
#include <SDL3/SDL_video.h>
#include <imgui.h>
#include <imgui_internal.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

namespace kirari::app::play {
namespace {

struct CodecFree {
  void operator()(AVCodecContext* context) const { avcodec_free_context(&context); }
};
struct PacketFree {
  void operator()(AVPacket* packet) const { av_packet_free(&packet); }
};
struct FrameFree {
  void operator()(AVFrame* frame) const { av_frame_free(&frame); }
};

}  // namespace

std::optional<RgbaImage> decode_png(std::string_view bytes) {
  const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_PNG);
  if (codec == nullptr || bytes.empty()) return std::nullopt;
  const std::unique_ptr<AVCodecContext, CodecFree> context(avcodec_alloc_context3(codec));
  const std::unique_ptr<AVPacket, PacketFree> packet(av_packet_alloc());
  const std::unique_ptr<AVFrame, FrameFree> frame(av_frame_alloc());
  if (!context || !packet || !frame || avcodec_open2(context.get(), codec, nullptr) < 0) return std::nullopt;
  // Le décodeur lit jusqu'à AV_INPUT_BUFFER_PADDING_SIZE octets au-delà des données : une copie bordée de
  // zéros.
  if (av_new_packet(packet.get(), static_cast<int>(bytes.size())) < 0) return std::nullopt;
  std::memcpy(packet->data, bytes.data(), bytes.size());
  if (avcodec_send_packet(context.get(), packet.get()) < 0 ||
      avcodec_send_packet(context.get(), nullptr) < 0 ||
      avcodec_receive_frame(context.get(), frame.get()) < 0)
    return std::nullopt;
  if (frame->format != AV_PIX_FMT_RGBA || frame->width <= 0 || frame->height <= 0) return std::nullopt;
  RgbaImage image{.width = frame->width, .height = frame->height};
  const auto row = static_cast<std::size_t>(image.width) * 4;
  image.pixels.resize(row * static_cast<std::size_t>(image.height));
  for (int y = 0; y < image.height; ++y)
    std::memcpy(image.pixels.data() + (row * static_cast<std::size_t>(y)),
                frame->data[0] + (static_cast<std::ptrdiff_t>(frame->linesize[0]) * y), row);
  return image;
}

void set_window_icon(SDL_Window* window) {
  if (window == nullptr) return;
  std::optional<RgbaImage> image = decode_png(kLogoPng);
  if (!image) return;
  // SDL_PIXELFORMAT_RGBA32 : les octets dans l'ordre R, G, B, A, quel que soit le boutisme.
  SDL_Surface* surface = SDL_CreateSurfaceFrom(image->width, image->height, SDL_PIXELFORMAT_RGBA32,
                                               image->pixels.data(), image->width * 4);
  if (surface == nullptr) return;
  (void)SDL_SetWindowIcon(window, surface);  // copiée par SDL
  SDL_DestroySurface(surface);
}

LogoTexture::LogoTexture() {
  const std::optional<RgbaImage> image = decode_png(kLogoPng);
  if (!image) return;
  texture_ = std::make_unique<ImTextureData>();
  texture_->Create(ImTextureFormat_RGBA32, image->width, image->height);
  std::memcpy(texture_->GetPixels(), image->pixels.data(), image->pixels.size());
  ImGui::RegisterUserTexture(texture_.get());
}

LogoTexture::~LogoTexture() {
  if (texture_ && ImGui::GetCurrentContext() != nullptr) ImGui::UnregisterUserTexture(texture_.get());
}

}  // namespace kirari::app::play
