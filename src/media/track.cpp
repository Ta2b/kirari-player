// A file's tracks (track.h): copy of the codec parameters, recognition of attached fonts.
#include "media/track.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <string_view>

#include "core/text.h"

extern "C" {
#include <libavcodec/codec_par.h>
}

namespace kirari::media {
namespace {

// MIME types and extensions of attached fonts, taken from the-database-mpv sub/sd_ass.c:151-165
// (font_mimetypes, font_exts). Behavior pinned by tests/unit/media/demuxer_test.cpp.
constexpr std::array<std::string_view, 10> kFontMimeTypes{
    "application/x-truetype-font",
    "application/vnd.ms-opentype",
    "application/x-font-otf",
    "application/x-font-ttf",
    "application/x-font",  // probably wrong, but present in MKVs
    "application/font-sfnt",
    "font/collection",
    "font/otf",
    "font/sfnt",
    "font/ttf",
};
constexpr std::array<std::string_view, 4> kFontExtensions{".ttf", ".ttc", ".otf", ".otc"};

}  // namespace

std::expected<std::shared_ptr<const CodecParameters>, Refusal> CodecParameters::copy_of(
    const AVCodecParameters& source) {
  AVCodecParameters* params = avcodec_parameters_alloc();
  if (params == nullptr || avcodec_parameters_copy(params, &source) < 0) {
    avcodec_parameters_free(&params);
    return std::unexpected(
        Refusal{RefusalCode::MediaUnreadable, "paramètres de codec : mémoire insuffisante"});
  }
  return std::shared_ptr<const CodecParameters>(new CodecParameters(params));
}

CodecParameters::~CodecParameters() {
  avcodec_parameters_free(&params_);
}

std::span<const std::byte> CodecParameters::extradata() const {
  if (params_->extradata == nullptr || params_->extradata_size <= 0) return {};
  return std::as_bytes(std::span(params_->extradata, static_cast<std::size_t>(params_->extradata_size)));
}

// Like attachment_is_font (sd_ass.c:166-186): name and data required, then the MIME type, then the extension
// for badly tagged MKVs.
bool is_font_attachment(std::string_view filename, std::string_view mime_type) {
  if (filename.empty()) return false;
  const std::string mime = core::ascii_lower(mime_type);
  if (std::ranges::find(kFontMimeTypes, mime) != kFontMimeTypes.end()) return true;
  const std::string name = core::ascii_lower(filename);
  return std::ranges::any_of(kFontExtensions, [&](std::string_view ext) { return name.ends_with(ext); });
}

bool is_font(const TrackInfo& track) {
  if (track.kind != TrackKind::Attachment) return false;
  if (!track.parameters || track.parameters->extradata().empty()) return false;
  return is_font_attachment(track.filename, track.mime_type);
}

}  // namespace kirari::media
