// Les noms et libellés des choix, la validation des réglages et ce que coûte un changement (live_part,
// change_between) ; le contrat est dans settings.h, la lecture et l'écriture de play.toml dans
// settings_toml.cpp et settings_schema.cpp.
#include "app/play/settings/settings.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "app/play/settings/settings_refuse.h"
#include "app/play/ui/ui_scale.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/chain_shape.h"
#include "core/utf8_path.h"
#include "render/cube_lut.h"

namespace kirari::app::play {

// --- Noms et libellés des choix ---

namespace {

struct DownscaleName {
  Downscale filter;
  std::string_view key;
  std::string_view label;
};
// Dans l'ordre des valeurs de core::DownscaleFilter.
constexpr std::array<DownscaleName, kDownscaleCount> kDownscales{{
    {Downscale::Area, "area", "Area"},
    {Downscale::Spline36, "spline36", "Spline36"},
    {Downscale::Bilinear, "bilinear", "Bilinear"},
    {Downscale::Bicubic, "bicubic", "Bicubic"},
    {Downscale::Mitchell, "mitchell", "Mitchell"},
    {Downscale::CatmullRom, "catmull-rom", "Catmull-Rom"},
    {Downscale::Hermite, "hermite", "Hermite"},
}};

template <class T>
std::expected<void, Refusal> check(std::string_view key, T value, core::Range<T> range) {
  if (range.contains(value)) return {};
  return refuse_key(RefusalCode::FieldOutOfRange, std::string(key),
                    std::format(" : {} hors de {} à {}", value, range.lo, range.hi));
}

// La taille de l'interface : 0 (automatique) ou kUiScalePercent.
std::expected<void, Refusal> check_ui_scale(int percent) {
  if (percent == 0) return {};
  return check("general.interface_size", percent, kUiScalePercent);
}

// Des balises de langue : lettres et tirets (« fre », « en-US »).
std::expected<void, Refusal> check_languages(std::string_view key,
                                             const std::vector<std::string>& languages) {
  for (const std::string& tag : languages) {
    const bool letters = !tag.empty() && tag.size() <= 16 && std::ranges::all_of(tag, [](char c) {
      return std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '-';
    });
    if (!letters)
      return refuse_key(RefusalCode::FieldOutOfRange, std::string(key),
                        std::format(" : « {} » n'est pas une balise de langue", tag));
  }
  return {};
}

bool is_noise(std::string_view token) {
  // b5f48, SPANF3, unshuffle, fp16, 1x3xHxW, dyn-HW, op21, dynamo : la fabrique du modèle.
  if (token.starts_with("SPAN") || token == "unshuffle" || token == "fp16" || token == "rgb" ||
      token == "dynamo" || token.starts_with("dyn-") || token.starts_with("1x3x"))
    return true;
  if (token.size() >= 3 && token.starts_with("op") && std::isdigit(static_cast<unsigned char>(token[2])))
    return true;
  if (token.size() >= 4 && token[0] == 'b' && std::isdigit(static_cast<unsigned char>(token[1])) &&
      token.find('f') != std::string_view::npos)
    return true;
  return false;
}

// Le blanc des surfaces à vérifier : Auto (0) est hors de la plage du curseur, mais valable.
int surface_checked(const PlaySettings& s) {
  return s.surface_white == 0 ? kSurfaceWhite.lo : s.surface_white;
}

}  // namespace

std::string model_label(const std::string& file) {
  if (const auto size = anime4k_size(file)) return anime4k_label(*size);
  std::string_view name = file;
  if (name.ends_with(".onnx")) name.remove_suffix(5);
  if (name.starts_with("2x_")) name.remove_prefix(3);
  if (name.starts_with("AnimeJaNai_")) name.remove_prefix(11);
  std::string out;
  while (!name.empty()) {
    const std::size_t cut = name.find('_');
    const std::string_view token = name.substr(0, cut);
    if (!is_noise(token)) {
      std::string word(token);
      // « V3.1Sharp1 » : « V3.1 Sharp1 ».
      if (const std::size_t sharp = word.find("Sharp"); sharp != std::string::npos && sharp > 0)
        word.insert(sharp, " ");
      out += out.empty() ? word : " " + word;
    }
    if (cut == std::string_view::npos) break;
    name.remove_prefix(cut + 1);
  }
  return out.empty() ? file : out;
}

std::string rife_label(const std::string& file) {
  std::string_view name = file;
  if (name.ends_with(".onnx")) name.remove_suffix(5);
  if (!name.starts_with("rife_v")) return file;
  name.remove_prefix(6);
  std::string out = "RIFE ";
  for (const char c : name) out += c == '_' ? ' ' : c;
  return out;
}

std::string_view name(MotionEngine engine) {
  switch (engine) {
    case MotionEngine::Rife:
      return "rife";
    case MotionEngine::DistilDrba:
      return "distil_drba";
    case MotionEngine::Apple:
      return "apple";
    case MotionEngine::Gmfss:
      return "gmfss_union";
  }
  return "rife";
}

std::string_view label(MotionEngine engine) {
  switch (engine) {
    case MotionEngine::Rife:
      return "RIFE";
    case MotionEngine::DistilDrba:
      return "DistilDRBA";
    case MotionEngine::Apple:
      return "Apple (retired)";
    case MotionEngine::Gmfss:
      return "GMFSS Fortuna Union";
  }
  return "RIFE";
}

std::string_view name(SpanOrder order) {
  switch (order) {
    case SpanOrder::Auto:
      return "auto";
    case SpanOrder::Before:
      return "before";
    case SpanOrder::After:
      return "after";
  }
  return "auto";
}

std::string_view label(SpanOrder order) {
  switch (order) {
    case SpanOrder::Auto:
      return i18n::tr("Auto (after SPAN above 1080p or from ×3)");
    case SpanOrder::Before:
      return i18n::tr("Before SPAN (best quality)");
    case SpanOrder::After:
      return i18n::tr("After SPAN (fastest)");
  }
  return i18n::tr("Auto (after SPAN above 1080p or from ×3)");
}

std::string_view name(FinalScaler scaler) {
  switch (scaler) {
    case FinalScaler::Default:
      return "default";
    case FinalScaler::EwaLanczos:
      return "ewa_lanczos";
    case FinalScaler::EwaLanczosSharp:
      return "ewa_lanczos_sharp";
  }
  return "default";
}

std::string_view label(FinalScaler scaler) {
  switch (scaler) {
    case FinalScaler::Default:
      return i18n::tr("libplacebo default");
    case FinalScaler::EwaLanczos:
      return i18n::tr("EWA Lanczos");
    case FinalScaler::EwaLanczosSharp:
      return i18n::tr("EWA Lanczos sharp");
  }
  return i18n::tr("libplacebo default");
}

std::string_view name(HdrMode mode) {
  switch (mode) {
    case HdrMode::Auto:
      return "auto";
    case HdrMode::On:
      return "on";
    case HdrMode::Off:
      return "off";
  }
  return "auto";
}

std::string_view label(HdrMode mode) {
  switch (mode) {
    case HdrMode::Auto:
      return i18n::tr("Auto (follows the system)");
    case HdrMode::On:
      return i18n::tr("On");
    case HdrMode::Off:
      return i18n::tr("Off");
  }
  return i18n::tr("Auto (follows the system)");
}

std::string_view name(AccentColor color) {
  switch (color) {
    case AccentColor::Cyan:
      return "cyan";
    case AccentColor::Blue:
      return "blue";
    case AccentColor::Violet:
      return "violet";
    case AccentColor::Sakura:
      return "sakura";
  }
  return "cyan";
}

std::string_view label(AccentColor color) {
  switch (color) {
    case AccentColor::Cyan:
      return i18n::tr("Cyan");
    case AccentColor::Blue:
      return i18n::tr("Blue");
    case AccentColor::Violet:
      return i18n::tr("Violet");
    case AccentColor::Sakura:
      return i18n::tr("Sakura pink");
  }
  return {};
}

std::string_view name(OledBlack mode) {
  switch (mode) {
    case OledBlack::Auto:
      return "auto";
    case OledBlack::On:
      return "on";
    case OledBlack::Off:
      return "off";
  }
  return "auto";
}

std::string_view label(OledBlack mode) {
  switch (mode) {
    case OledBlack::Auto:
      return i18n::tr("Auto (from the display)");
    case OledBlack::On:
      return i18n::tr("On");
    case OledBlack::Off:
      return i18n::tr("Off");
  }
  return i18n::tr("Auto (from the display)");
}

std::string_view name(Downscale filter) {
  return kDownscales[static_cast<std::size_t>(filter)].key;
}

std::string_view label(Downscale filter) {
  return kDownscales[static_cast<std::size_t>(filter)].label;
}

std::string_view badge_text(Badge badge) {
  switch (badge) {
    case Badge::Recommended:
      return i18n::tr("Recommended");
    case Badge::Fastest:
      return i18n::tr("Fastest");
    case Badge::Finest:
      return i18n::tr("Finest");
    case Badge::Experimental:
      return i18n::tr("Experimental");
  }
  return {};
}

std::optional<InterpLevel> interp_level(MotionEngine engine, std::string_view rife_model) {
  for (const InterpChoice& choice : kInterpLevels) {
    if (choice.engine != engine) continue;
    if (engine == MotionEngine::Rife && choice.rife_model != rife_model) continue;
    return choice.level;
  }
  return std::nullopt;
}

std::optional<Badge> badge_of(Downscale filter) {
  switch (filter) {
    case Downscale::Hermite:
      return Badge::Recommended;
    case Downscale::Bilinear:
      return Badge::Fastest;
    case Downscale::Spline36:
      return Badge::Finest;
    default:
      return std::nullopt;
  }
}

std::string resolution_text(int height) {
  return std::format("{}p", height);
}

// --- Validation ---

namespace {

// Les langues : nombre de préréglages et étiquettes de langue.
std::expected<void, Refusal> check_language_settings(const PlaySettings& s) {
  if (s.language_presets.size() > limits::kLanguagePresets)
    return refuse_key(
        RefusalCode::FieldOutOfRange, "languages.presets",
        std::format(" : {} préréglages, {} au plus", s.language_presets.size(), limits::kLanguagePresets));
  // Une langue fautive écarte la liste des préférences seule (lecture tolérante) : la langue et la version
  // restent.
  if (auto ok = check_languages("languages.own", {s.own_language}); !ok) return std::unexpected(ok.error());
  for (std::size_t i = 0; i < s.language_presets.size(); ++i) {
    const media::LanguagePreset& preset = s.language_presets[i];
    const auto tags = [](const std::string& tag) {
      return tag.empty() ? std::vector<std::string>{} : std::vector{tag};
    };
    if (auto ok = check_languages("languages.presets", tags(preset.audio)); !ok)
      return std::unexpected(ok.error());
    if (auto ok = check_languages("languages.presets", tags(preset.subtitles)); !ok)
      return std::unexpected(ok.error());
  }
  return {};
}

// Le grade, la LUT et le HDR : chaque curseur dans ses bornes.
std::expected<void, Refusal> check_color_settings(const PlaySettings& s) {
  if (s.true_hdr_peak != 0) {
    if (auto peak = check("hdr.peak", s.true_hdr_peak, limits::kTrueHdrPeak); !peak)
      return std::unexpected(peak.error());
  }
  if (auto grade = render::check_grade_settings(s.grade_values); !grade)
    return std::unexpected(grade.error());
  if (auto steps = check("video.true_black_threshold", s.oled_black_steps, render::grade_limits::kBlackSteps);
      !steps)
    return std::unexpected(steps.error());
  constexpr core::Range<int> kLookSlider{-100, 100};
  for (const auto& [field, value, range] : {std::tuple{"colors.lut_contrast", s.look_contrast, kLookSlider},
                                            {"colors.lut_highlights", s.look_highlight, kLookSlider},
                                            {"hdr.surface_level", surface_checked(s), kSurfaceWhite}}) {
    if (auto in = check(field, value, range); !in) return std::unexpected(in.error());
  }
  for (const auto& [field, value] : {std::pair{"colors.contrast", s.grade_values.anime_contrast},
                                     std::pair{"colors.saturation", s.grade_values.anime_saturation},
                                     std::pair{"colors.highlights", s.grade_values.anime_highlights}}) {
    if (auto in = check(field, value, render::grade_limits::kAnimePercent); !in)
      return std::unexpected(in.error());
  }
  return {};
}

}  // namespace

std::expected<PlaySettings, Refusal> validate(const PlaySettings& s) {
  if (!valid_factor(factor_of(s))) {
    return refuse_key(RefusalCode::FieldOutOfRange, "interpolation.rife_model",
                      std::format(" : {}/{} hors de 0 à {} (entier ou moitié)", s.rife_factor,
                                  s.rife_factor_den, limits::kRifeFactor.hi));
  }
  const std::array<std::expected<void, Refusal>, 9> checks{
      check("upscaling.work_height", s.work_height, limits::kWorkHeight),
      check("audio.delay_ms", s.audio_delay_ms, limits::kAudioDelayMs),
      check("audio.display_latency_ms", s.video_latency_ms, limits::kVideoLatencyMs),
      check("audio.volume", s.volume, limits::kVolume),
      check("languages.subtitle_size", s.subtitle_scale, limits::kSubtitleScale),
      check("upscaling.sharpness", s.sharpness, limits::kSharpness),
      check("upscaling.film_grain", s.grain, limits::kGrain),
      check_ui_scale(s.ui_scale),
      check("general.auto_skip_delay", s.auto_skip_delay_s, limits::kAutoSkipDelayS),
  };
  for (const auto& checked : checks) {
    if (!checked) return std::unexpected(checked.error());
  }
  if (s.auto_cap != 0 && (s.auto_cap < kAutoCapMin || s.auto_cap > kAutoCapMax))
    return refuse_key(
        RefusalCode::FieldOutOfRange, "interpolation.fps_limit",
        std::format(" : {} hors de {} à {} (0 : l'écran)", s.auto_cap, kAutoCapMin, kAutoCapMax));
  if (auto ok = check_language_settings(s); !ok) return std::unexpected(ok.error());
  if (auto ok = check_color_settings(s); !ok) return std::unexpected(ok.error());
  // Un dossier sans retour à la ligne ni octet nul, d'une longueur de chemin (A22-09).
  if (s.screenshot_dir.size() > kMaxFolderBytes ||
      s.screenshot_dir.find_first_of(std::string_view("\0\n\r", 3)) != std::string::npos)
    return refuse_key(RefusalCode::FieldOutOfRange, "general.screenshot_folder",
                      " : pas un chemin de dossier");
  if (s.model.find('/') != std::string::npos || s.model.find('\\') != std::string::npos)
    return refuse_key(RefusalCode::FieldOutOfRange, "upscaling.model",
                      std::format(" : « {} » n'est pas un nom de fichier", s.model));
  return s;
}

std::string ignored_values_note(const std::vector<std::string>& ignored) {
  constexpr std::size_t kShown = 3;
  std::string keys;
  for (std::size_t i = 0; i < ignored.size() && i < kShown; ++i) {
    // « section.clé (raison) » ou « [section] (raison) » : la clé seule.
    const std::string& entry = ignored[i];
    const std::string key = entry.substr(0, entry.find(" ("));
    keys += keys.empty() ? key : ", " + key;
  }
  if (keys.empty()) return {};
  if (ignored.size() > kShown) keys += ", …";
  return i18n::tr_format("Invalid settings in play.toml went back to their default: {}", keys);
}

// --- Réglages en direct ---

PlaySettings idle_part(const PlaySettings& running, const PlaySettings& wanted) {
  PlaySettings s = wanted;
  s.gpu = running.gpu;  // les champs de restart_reasons, et eux seuls
  s.fast_precision = running.fast_precision;
  return s;
}

PlaySettings live_part(const PlaySettings& running, const PlaySettings& wanted, bool rife_loaded,
                       const OpenedChain* opened) {
  PlaySettings s = running;
  s.preset = wanted.preset;
  s.downscale = wanted.downscale;
  s.rife_auto = wanted.rife_auto;
  s.auto_cap = wanted.auto_cap;
  s.auto_off = wanted.auto_off;
  if (!wanted.upscale) s.span_precision = wanted.span_precision;  // sans SPAN, rien à recharger
  if (!running.upscale && !wanted.upscale) {  // idem pour le modèle et les traits (C22-05)
    s.model = wanted.model;
    s.restore_lines = wanted.restore_lines;
    s.natural_lines = wanted.natural_lines;
  }
  // Stabilisation éteinte des deux côtés : sa taille attend qu'on l'allume (settle n'annonce rien).
  if (running.temporal_fix == TemporalFix::Off && wanted.temporal_fix == TemporalFix::Off)
    s.temporal_fix_full = wanted.temporal_fix_full;
  // Sans moteur chargé (accueil, préparation, source sans interpolation), un multiplicateur qui passe d'une
  // valeur ≥ 2 à une autre n'a rien à recharger : l'ouverture suivante le lira. De < 2 à ≥ 2, change_between
  // annonce le chargement.
  if (rife_loaded || wanted.rife_factor < 2 || running.rife_factor >= 2) {
    s.rife_factor = wanted.rife_factor;
    s.rife_factor_den = wanted.rife_factor_den;
  }
  if (wanted.rife_factor < 2) {  // sans interpolation, rien à recharger
    s.motion_engine = wanted.motion_engine;
    s.rife_model = wanted.rife_model;
    s.span_order = wanted.span_order;
    s.rife_fused =
        wanted.rife_fused;  // sans interpolation, rien à recharger : le réglage s'enregistre (A22-01)
    s.drba_fused = wanted.drba_fused;
    s.smooth_drawings = wanted.smooth_drawings;
    s.cubic_warp = wanted.cubic_warp;
    s.motion_720p = wanted.motion_720p;
    s.pan_lock = wanted.pan_lock;
    s.pair_scale = wanted.pair_scale;
  }
  // Le modèle RIFE ne sert pas à un autre moteur du mouvement : le changer ne recharge rien.
  if (running.motion_engine == wanted.motion_engine && wanted.motion_engine != MotionEngine::Rife)
    s.rife_model = wanted.rife_model;
  // De même, DistilDRBA fusionné ne sert qu'à DistilDRBA.
  if (running.motion_engine == wanted.motion_engine && wanted.motion_engine != MotionEngine::DistilDrba)
    s.drba_fused = wanted.drba_fused;
  s.true_hdr_peak = wanted.true_hdr_peak;  // hdr_native reste celui de la sortie (il suit le système)
  s.hdr_mode = wanted.hdr_mode;            // la boucle du lecteur en tire hdr_native (display_follow.cpp)
  s.final_scaler = wanted.final_scaler;
  s.deband = wanted.deband;
  s.sharpness = wanted.sharpness;
  s.grain = wanted.grain;
  s.autoplay_next = wanted.autoplay_next;
  s.remaining_time = wanted.remaining_time;
  s.skip_button = wanted.skip_button;
  s.auto_skip = wanted.auto_skip;
  s.auto_skip_delay_s = wanted.auto_skip_delay_s;
  s.online_themes = wanted.online_themes;
  s.animethemes = wanted.animethemes;
  s.screenshot_dir = wanted.screenshot_dir;
  s.discord = wanted.discord;
  s.anilist_list = wanted.anilist_list;
  s.mal_list = wanted.mal_list;
  s.seek_previews = wanted.seek_previews;
  s.update_mode = wanted.update_mode;
  s.update_frequency = wanted.update_frequency;
  s.language = wanted.language;
  s.ui_scale = wanted.ui_scale;
  s.accent = wanted.accent;
  s.reduce_motion = wanted.reduce_motion;
  s.system_hdr = wanted.system_hdr;
  // Le délai d'un autre appareil ne vaut qu'à la réouverture : en direct, le son de l'appareil en cours ne
  // se décale pas, et ce délai ne s'enregistre pas pour lui (C23-01).
  if (wanted.audio_device == running.audio_device) s.audio_delay_ms = wanted.audio_delay_ms;
  s.display_sync = wanted.display_sync;
  s.video_latency_ms = wanted.video_latency_ms;
  s.volume = wanted.volume;
  s.subtitle_scale = wanted.subtitle_scale;
  s.subtitle_delay_ms = wanted.subtitle_delay_ms;
  s.language_presets = wanted.language_presets;  // au prochain fichier
  s.own_language = wanted.own_language;
  s.language_version = wanted.language_version;
  s.grade = wanted.grade;
  s.grade_values = wanted.grade_values;
  s.look_contrast = wanted.look_contrast;
  s.look_highlight = wanted.look_highlight;
  s.surface_white = wanted.surface_white;
  s.flash_guard = wanted.flash_guard;
  s.oled_black = wanted.oled_black;
  s.oled_black_steps = wanted.oled_black_steps;
  s.keep_poses = wanted.keep_poses;
  s.steady_pacing = wanted.steady_pacing;
  s.strong_middle = wanted.strong_middle;
  s.oled_care = wanted.oled_care;
  s.steady_cadence = wanted.steady_cadence;
  s.stats = wanted.stats;
  // La carte, le dossier et la précision des moteurs : posés au lancement, ils attendent
  // « Appliquer », qui relance le lecteur (change_between : Restart). La peau des visages relance l'analyse
  // des plans : elle attend la réouverture.
  // Ce qui demande un autre anneau ou un autre ordre du warp attend la réouverture, d'un bloc : la cadence
  // en cours reste celle pour laquelle la chaîne a été ouverte.
  if (opened != nullptr && !fits(*opened, s)) {
    s.rife_auto = running.rife_auto;
    s.auto_cap = running.auto_cap;
    s.rife_factor = running.rife_factor;
    s.rife_factor_den = running.rife_factor_den;
  }
  return s;
}

PlaySettings follow_running(const PlaySettings& draft, const PlaySettings& seen, const PlaySettings& running,
                            bool rife_loaded) {
  PlaySettings s = live_part(draft, running, rife_loaded);
  s.experimental = running.experimental;
  // Les réglages que live_part ne prend que selon l'état de running (interpolation coupée, SPAN éteint).
  const auto keep = [&](auto member) {
    if (running.*member == seen.*member) s.*member = draft.*member;
  };
  keep(&PlaySettings::rife_factor);
  keep(&PlaySettings::rife_factor_den);
  keep(&PlaySettings::rife_auto);
  keep(&PlaySettings::auto_cap);
  keep(&PlaySettings::motion_engine);
  keep(&PlaySettings::rife_model);
  keep(&PlaySettings::span_order);
  keep(&PlaySettings::rife_fused);
  keep(&PlaySettings::drba_fused);
  keep(&PlaySettings::smooth_drawings);
  keep(&PlaySettings::cubic_warp);
  keep(&PlaySettings::motion_720p);
  keep(&PlaySettings::pan_lock);
  keep(&PlaySettings::pair_scale);
  keep(&PlaySettings::span_precision);
  keep(&PlaySettings::experimental);
  return s;
}

// --- Coût d'un changement ---

namespace {

// La forme tirée à l'ouverture (A08-03, A22-04) : ce que wanted demande et que la chaîne ouverte n'a pas.
// L'ordre du warp n'est dit que si le réglage span_order ne le dit pas déjà. opened nullptr : aucune chaîne.
void add_shape_reasons(std::vector<std::string>& reopen, const PlaySettings& running,
                       const PlaySettings& wanted, const OpenedChain* opened) {
  if (opened == nullptr || fits(*opened, wanted)) return;
  const ChainShape shape = chain_shape(wanted, *opened);
  if (shape.ring > opened->shape.ring)
    reopen.emplace_back(i18n::tr("the frame ring grows for this interpolation"));
  if (shape.warp_after_span != opened->shape.warp_after_span && running.span_order == wanted.span_order)
    reopen.emplace_back(shape.warp_after_span ? i18n::tr("warp runs after SPAN")
                                              : i18n::tr("warp runs before SPAN"));
}

// Les options de l'étage RIFE changées avec RIFE : « Lisser les dessins tenus » (l'étage lit cinq images en
// avance, ou plus), le warp de Catmull-Rom et l'échelle par paire (un second moteur).
void add_rife_option_reasons(std::vector<std::string>& reopen, const PlaySettings& base,
                             const PlaySettings& wanted) {
  if (wanted.rife_factor < 2) return;
  const bool motion_warp =
      wanted.motion_engine == MotionEngine::Rife || wanted.motion_engine == MotionEngine::DistilDrba;
  if (motion_warp && base.pan_lock != wanted.pan_lock) {
    reopen.emplace_back(wanted.pan_lock ? i18n::tr("slow pans follow the motion of the whole picture")
                                        : i18n::tr("slow pans follow the interpolation motion alone"));
  }
  if (motion_warp && base.motion_720p != wanted.motion_720p) {
    reopen.emplace_back(wanted.motion_720p ? i18n::tr("motion is estimated at 720p")
                                           : i18n::tr("motion is estimated at the working size"));
  }
  if (wanted.motion_engine != MotionEngine::Rife) return;
  if (base.smooth_drawings != wanted.smooth_drawings) {
    reopen.emplace_back(wanted.smooth_drawings ? i18n::tr("held drawings are smoothed (frames read ahead)")
                                               : i18n::tr("held drawings keep their rhythm"));
  }
  if (base.cubic_warp != wanted.cubic_warp) {
    reopen.emplace_back(wanted.cubic_warp ? i18n::tr("the interpolation warp turns Catmull-Rom")
                                          : i18n::tr("the interpolation warp turns bilinear"));
  }
  if (base.pair_scale != wanted.pair_scale) {
    reopen.emplace_back(wanted.pair_scale ? i18n::tr("fast motion is estimated at half size (second engine)")
                                          : i18n::tr("fast motion is estimated at full size"));
  }
}

void add_warp_order_reason(std::vector<std::string>& reopen, const PlaySettings& base,
                           const PlaySettings& wanted) {
  if (wanted.rife_factor >= 2 && base.span_order != wanted.span_order)
    reopen.emplace_back(wanted.span_order == SpanOrder::Before  ? i18n::tr("warp runs before SPAN")
                        : wanted.span_order == SpanOrder::After ? i18n::tr("warp runs after SPAN")
                                                                : i18n::tr("warp order follows the output"));
}

// Ce que recharge un agrandissement changé : SPAN, ou Anime4K, qui n'a rien à construire.
std::string upscale_reason(const PlaySettings& wanted) {
  if (wanted.upscale && anime4k_size(wanted.model)) return i18n::tr("the upscaler changes to Anime4K");
  return i18n::tr("SPAN reloads (prepared the first time for this size)");
}

// La réouverture et ses raisons, jointes pour l'encadré du panneau.
Change reopen_for(const std::vector<std::string>& reasons) {
  std::string reason;
  for (const std::string& part : reasons) reason += std::format("{}{}", reason.empty() ? "" : " ; ", part);
  return Change{.cost = ChangeCost::Reopen,
                .reason = reason + i18n::tr(" ; playback resumes at the same spot")};
}

// Le fusionné allumé ou éteint pour l'interpolation demandée : RIFE (six moteurs) ou DistilDRBA (quatre).
void add_fused_reasons(std::vector<std::string>& reopen, const PlaySettings& base,
                       const PlaySettings& wanted) {
  if (wanted.rife_factor < 2) return;
  const bool rife = wanted.motion_engine == MotionEngine::Rife || wanted.motion_engine == MotionEngine::Gmfss;
  if (rife && base.rife_fused != wanted.rife_fused)
    reopen.emplace_back(wanted.rife_fused ? i18n::tr("fused RIFE (prepared the first time for this size)")
                                          : i18n::tr("whole RIFE instead of fused RIFE"));
  if (wanted.motion_engine == MotionEngine::DistilDrba && base.drba_fused != wanted.drba_fused)
    reopen.emplace_back(wanted.drba_fused
                            ? i18n::tr("fused DistilDRBA (prepared the first time for this size)")
                            : i18n::tr("whole DistilDRBA instead of fused DistilDRBA"));
}

// Ce que seul un nouveau lancement prend (ChangeCost::Restart).
std::vector<std::string> restart_reasons(const PlaySettings& running, const PlaySettings& wanted) {
  std::vector<std::string> out;
  if (running.gpu != wanted.gpu) out.emplace_back(i18n::tr("the graphics card changes"));
  if (running.fast_precision != wanted.fast_precision)
    out.emplace_back(i18n::tr("Vulkan engines are built again with the new precision"));
  return out;
}

}  // namespace

// Le moteur d'interpolation chargé : celui de l'ouverture, pas le réglage en cours. Interpolation coupée, un
// choix de moteur, de modèle, de précision, de fusion ou d'ordre passe en direct (live_part) sans rien
// recharger : à son retour, c'est la chaîne chargée qu'il faut comparer au choix (B22-01).
static PlaySettings loaded_base(const PlaySettings& running, bool rife_loaded, const OpenedChain* opened) {
  PlaySettings base = running;
  if (!rife_loaded || opened == nullptr || !opened->loaded) return base;
  base.motion_engine = opened->loaded->motion_engine;
  base.rife_model = opened->loaded->rife_model;
  base.span_order = opened->loaded->span_order;
  base.rife_fused = opened->loaded->rife_fused;
  base.drba_fused = opened->loaded->drba_fused;
  base.smooth_drawings = opened->loaded->smooth_drawings;
  base.cubic_warp = opened->loaded->cubic_warp;
  base.motion_720p = opened->loaded->motion_720p;
  base.pan_lock = opened->loaded->pan_lock;
  base.pair_scale = opened->loaded->pair_scale;
  return base;
}

namespace {

// La fin de change_between : la stabilisation, les visages, puis relancer, recharger, en direct ou rien.
Change settle(const PlaySettings& running, const PlaySettings& wanted, std::vector<std::string> reopen) {
  if (running.temporal_fix != wanted.temporal_fix) {
    reopen.emplace_back(
        wanted.temporal_fix == TemporalFix::Off
            ? i18n::tr("temporal stabilization turns off")
            : i18n::tr("temporal stabilization loads (prepared the first time for this size)"));
  } else if (wanted.temporal_fix != TemporalFix::Off &&
             running.temporal_fix_full != wanted.temporal_fix_full) {
    reopen.emplace_back(
        i18n::tr("temporal stabilization changes size (prepared the first time for this size)"));
  }
  if (running.face_skin != wanted.face_skin)
    reopen.emplace_back(i18n::tr("the video is analysed again for faces"));
  if (running.kernel_check != wanted.kernel_check)
    reopen.emplace_back(wanted.kernel_check ? i18n::tr("the CUDA kernels are checked against Vulkan")
                                            : i18n::tr("the CUDA kernels serve without their check"));
  if (running.experimental != wanted.experimental)
    reopen.emplace_back(i18n::tr("experimental settings change"));
  std::vector<std::string> all = restart_reasons(running, wanted);
  if (!all.empty()) {
    all.insert(all.end(), reopen.begin(), reopen.end());
    std::string reason;
    for (const std::string& part : all) reason += std::format("{}{}", reason.empty() ? "" : " ; ", part);
    return Change{.cost = ChangeCost::Restart,
                  .reason = reason + i18n::tr(" ; the player restarts on this video, at the same spot")};
  }
  if (!reopen.empty()) return reopen_for(reopen);
  if (running == wanted) return {};
  return Change{.cost = ChangeCost::Live};
}

}  // namespace

Change change_between(const PlaySettings& running, const PlaySettings& wanted, bool rife_loaded,
                      const OpenedChain* opened) {
  std::vector<std::string> reopen;
  const PlaySettings base = loaded_base(running, rife_loaded, opened);
  // Agrandissement éteint des deux côtés : le modèle et les traits ne rechargent rien (live_part les prend) ;
  // la hauteur de travail réduit encore l'image, sans SPAN à recharger (C22-05).
  const bool upscaling = running.upscale || wanted.upscale;
  if (running.upscale != wanted.upscale ||
      (upscaling &&
       (running.model != wanted.model || running.restore_lines != wanted.restore_lines ||
        running.natural_lines != wanted.natural_lines || running.work_height != wanted.work_height)))
    reopen.emplace_back(upscale_reason(wanted));
  else if (running.work_height != wanted.work_height)
    reopen.emplace_back(i18n::tr("the working resolution changes"));
  if (running.audio_device != wanted.audio_device) reopen.emplace_back(i18n::tr("the output device changes"));
  if (running.audio_night != wanted.audio_night) reopen.emplace_back(i18n::tr("night mode changes"));
  if (running.subtitle_box != wanted.subtitle_box)
    reopen.emplace_back(i18n::tr("the subtitle style changes"));
  if (wanted.rife_factor >= 2 && running.rife_factor < 2 && !rife_loaded)
    reopen.emplace_back(i18n::tr("the interpolation engine loads (prepared the first time for this size)"));
  if (wanted.rife_factor >= 2 && base.motion_engine != wanted.motion_engine)
    reopen.emplace_back(i18n::tr("the interpolation engine changes"));
  add_fused_reasons(reopen, base, wanted);
  add_rife_option_reasons(reopen, base, wanted);
  if (wanted.rife_factor >= 2 && wanted.motion_engine == MotionEngine::Rife &&
      base.rife_model != wanted.rife_model)
    reopen.emplace_back(i18n::tr("the RIFE model loads (prepared the first time for this size)"));
  add_warp_order_reason(reopen, base, wanted);
  if (wanted.upscale && running.span_precision != wanted.span_precision)
    reopen.emplace_back(i18n::tr_format("SPAN switches to {} (prepared the first time for this size)",
                                        precision_text(wanted.span_precision)));
  add_shape_reasons(reopen, base, wanted, opened);
  return settle(running, wanted, std::move(reopen));
}

// --- Délai audio de repli ---

std::optional<std::int64_t> audio_fallback_delay_us(const PlaySettings& settings) {
  if (settings.audio_device.empty()) return std::nullopt;
  const auto known = settings.audio_device_delays_ms.find("");
  return std::int64_t{known != settings.audio_device_delays_ms.end() ? known->second : 0} * 1000;
}

}  // namespace kirari::app::play
