// The text of an AVERROR code, a single one for all modules. Header only, module av: core does not link
// FFmpeg, the modules that include it already link it. av_err2str is a C99 macro (compound literal), unusable
// in C++.
#pragma once

#include <array>
#include <cerrno>
#include <format>
#include <string>

extern "C" {
#include <libavutil/error.h>
}

namespace kirari::av {

inline std::string av_error_text(int error) {
  // The refusals most seen when opening a file, in French (the rest keeps FFmpeg's text).
  switch (error) {
    case AVERROR_INVALIDDATA:
      return "format non reconnu ou fichier abîmé (Invalid data found when processing input)";
    case AVERROR(ENOENT):
      return "fichier introuvable (No such file or directory)";
    case AVERROR(EACCES):
      return "accès refusé (Permission denied)";
    case AVERROR(EIO):
      return "fichier tronqué ou illisible (Input/output error)";
    default:
      break;
  }
  std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
  if (av_strerror(error, text.data(), text.size()) < 0) return std::format("erreur FFmpeg {}", error);
  return text.data();
}

}  // namespace kirari::av
