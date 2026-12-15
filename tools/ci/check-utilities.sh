#!/usr/bin/env bash
# Les petits utilitaires n'existent qu'une fois (P5.13) : refuse dans core/types.h, trim, ascii_lower et
# iequal et split dans core/text.h, parse_int dans core/charconv.h, le texte d'un AVERROR dans av/av_error.h, le demi-flottant dans
# kernels/ref/half.h, la longueur d'une séquence UTF-8 dans core/utf8.h, Overloaded dans core/overloaded.h, l'empreinte
# SHA-256 écrite dans core/text.h, l'heure Unix dans core/wall_clock.h et l'instant monotone en µs dans core/clock.h. Une
# copie locale dans src/ est refusée, hors commentaires et chaînes.
set -euo pipefail
cd "$(dirname "$0")/../.."
# motif perl ;; fichiers qui seuls peuvent le contenir (motif) ;; ce qu'il faut écrire à la place. vt_pixels.cpp
# garde son _Float16 matériel et retombe sur kernels/ref/half.h sans lui.
rules=(
  'std::unexpected<\w*:*Refusal>\s+refuse\(\s*RefusalCode\s+\w+\s*,\s*std::string\s+\w+\s*\)\s*\{ ;; src/core/types.h ;; core/types.h : kirari::refuse'
  'std::(?:tolower|toupper)\s*\( ;; src/core/text.h ;; core::ascii_lower (core/text.h)'
  'std::string_view\s+(?:trim|trimmed)\s*\(\s*std::string_view ;; src/core/text.h ;; core::trim (core/text.h)'
  'std::vector<std::string_view>\s+split\s*\(\s*std::string_view ;; src/core/text.h ;; core::split (core/text.h)'
  'std::optional<int>\s+(?:number|parse_int|whole_number|to_int|read_int)\s*\(\s*std::string_view\s+\w+\s*\) ;; src/core/charconv.h ;; core::parse_int (core/charconv.h)'
  '\bav_strerror\s*\( ;; src/av/av_error.h ;; av::av_error_text (av/av_error.h)'
  'std::uint16_t\s+(?:to_half|float_to_half)\s*\(\s*float ;; src/kernels/ref/half.h ;; kernels::ref::float_to_half'
  'lead\s*>=\s*0x[cC]2\b ;; src/core/utf8.h ;; core::utf8_sequence_length (core/utf8.h)'
  'struct\s+Overloaded\b ;; src/core/overloaded.h ;; core::Overloaded (core/overloaded.h)'
  'bool\s+is_sha256\w*\s*\(\s*std::string_view ;; src/core/text.h ;; core::is_sha256_hex (core/text.h)'
  'system_clock::now\(\)\.time_since_epoch\(\) ;; src/core/wall_clock.h ;; core::unix_now_s ou unix_now_ms (core/wall_clock.h)'
  'steady_clock::now\(\)\.time_since_epoch\(\)\) ;; src/core/clock.h ;; host_now_us (core/clock.h)'
)
status=0
for rule in "${rules[@]}"; do
  pattern=${rule%% ;; *}
  rest=${rule#* ;; }
  owner=${rest%% ;; *}
  instead=${rest#* ;; }
  hits=$(git ls-files -z -- 'src/*.cpp' 'src/*.h' 'src/*.mm' 'src/*.cu' ':!src/kernels/ref/half.cpp' |
    KIRARI_RE="$pattern" KIRARI_OWNER="$owner" xargs -0 perl -ne '
      BEGIN { $re = qr/$ENV{KIRARI_RE}/ }
      next if $ARGV =~ /^(?:$ENV{KIRARI_OWNER})$/;
      (my $code = $_) =~ s{"(?:\\.|[^"\\])*"}{""}g;
      $code =~ s{//.*}{};
      print "$ARGV:$.: $_" if $code =~ $re;
      close ARGV if eof;')
  if [[ -n "$hits" ]]; then
    printf '%s\n' "$hits"
    echo "::error::copie locale d'un utilitaire partagé : utiliser $instead"
    status=1
  fi
done
exit "$status"
