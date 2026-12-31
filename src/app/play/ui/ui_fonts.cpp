// The interface fonts (ui_fonts.h): search for fallback fonts (fontconfig, or the Windows table), then
// ImGui's atlas, embedded font first.
#include "app/play/ui/ui_fonts.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>
#if KIRARI_WITH_FONTCONFIG
#include <fontconfig/fontconfig.h>
#endif
#ifdef _WIN32
#include <windows.h>
#endif

#include "app/play/session/subtitle_fonts.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/font_loader.h"
#include "app/play/ui/theme_fonts.h"
#include "core/log.h"
#include "core/text.h"
#include "core/utf8_path.h"
#ifdef KIRARI_WITH_FREETYPE
#include "imgui_freetype.h"
#endif

namespace kirari::app::play {
namespace {

// --- System font search ---

constexpr int kMaxFontBytes = 256 << 20;  // ImGui takes the size as an int

// The font file fontconfig picks for pattern ("sans-serif", "sans-serif:lang=ja"); only TrueType or OpenType,
// which ImGui reads. need_cjk: the font must be able to write Japanese (あ and 日); otherwise fontconfig
// returns the closest one, sometimes a Latin font without a single ideogram. need_hangul_hanzi: it must also
// have a hangul (한) and a simplified character (汉), which Japanese-only fonts (IPAexGothic, TakaoGothic)
// lack.
std::optional<FontFile> system_font(const char* pattern, bool need_cjk = false,
                                    bool need_hangul_hanzi = false) {
#if KIRARI_WITH_FONTCONFIG
  if (FcInit() == FcFalse) return std::nullopt;
  FcPattern* wanted = FcNameParse(reinterpret_cast<const FcChar8*>(pattern));
  if (wanted == nullptr) return std::nullopt;
  FcConfigSubstitute(nullptr, wanted, FcMatchPattern);
  FcDefaultSubstitute(wanted);
  FcResult result = FcResultNoMatch;
  FcPattern* match = FcFontMatch(nullptr, wanted, &result);
  std::optional<FontFile> found;
  FcChar8* file = nullptr;
  int index = 0;
  if (match != nullptr && FcPatternGetString(match, FC_FILE, 0, &file) == FcResultMatch) {
    FcPatternGetInteger(match, FC_INDEX, 0, &index);
    FcCharSet* charset = nullptr;
    const bool covers = !need_cjk || (FcPatternGetCharSet(match, FC_CHARSET, 0, &charset) == FcResultMatch &&
                                      FcCharSetHasChar(charset, 0x3042) != FcFalse &&
                                      FcCharSetHasChar(charset, 0x65E5) != FcFalse &&
                                      (!need_hangul_hanzi || (FcCharSetHasChar(charset, 0xD55C) != FcFalse &&
                                                              FcCharSetHasChar(charset, 0x6C49) != FcFalse)));
    std::string path(reinterpret_cast<const char*>(file));
    std::string ext = std::filesystem::path(path).extension().string();
    ext = core::ascii_lower(ext);
    if (covers && (ext == ".ttf" || ext == ".otf" || ext == ".ttc" || ext == ".otc"))
      found = FontFile{.path = std::move(path), .index = index};
  }
  if (match != nullptr) FcPatternDestroy(match);
  FcPatternDestroy(wanted);
  return found;
#else
  static_cast<void>(pattern);
  static_cast<void>(need_cjk);
  static_cast<void>(need_hangul_hanzi);
  return std::nullopt;
#endif
}

// The file mapped into font.data; false if it does not open.
bool read_font(const std::filesystem::path& path, FontFile& font) {
  font.data = MappedFile::open(path, static_cast<std::size_t>(kMaxFontBytes));
  return font.data != nullptr;
}

#ifdef _WIN32
// The Windows fonts folder (%WINDIR%\Fonts).
std::filesystem::path windows_fonts() {
  std::array<wchar_t, MAX_PATH> dir{};
  const UINT length = GetWindowsDirectoryW(dir.data(), static_cast<UINT>(dir.size()));
  const std::filesystem::path root = length > 0 && length < dir.size()
                                         ? std::filesystem::path(dir.data())
                                         : std::filesystem::path(L"C:\\Windows");
  return root / L"Fonts";
}

// The first font of this group that can be read from the Windows folder.
std::optional<FontFile> first_font(const std::filesystem::path& dir, const WindowsFontGroup& group) {
  for (const wchar_t* name : group.files) {
    if (name == nullptr) break;
    const std::filesystem::path path = dir / name;
    FontFile font{.path = core::to_utf8(path), .index = 0};
    if (read_font(path, font)) return font;
  }
  return std::nullopt;
}

// Without fontconfig, the fonts that Windows 10 and 11 always install (ui_fonts.h).
std::vector<FontFile> find_fonts() {
  std::vector<FontFile> fonts;
  const std::filesystem::path dir = windows_fonts();
  for (const WindowsFontGroup& group : kWindowsFonts) {
    std::optional<FontFile> font = first_font(dir, group);
    if (font) {
      fonts.push_back(std::move(*font));
    } else if (group.required) {
      return fonts;
    } else {
      log_channel("app")->warn("interface: no font for {} in the Windows fonts", group.role);
    }
  }
  return fonts;
}
#else
// A Japanese-only font has neither hangul nor simplified characters: if the one just chosen (found by
// `found_with`, nullptr: the desktop font) lacks both, a second fallback font that has them is added, for
// Korean and Chinese tracks.
void add_hangul_hanzi_fallback(std::vector<FontFile>& fonts, const char* found_with) {
  if (found_with != nullptr) {
    const auto again = system_font(found_with, true, true);
    if (again && again->path == fonts.back().path) return;
  } else if (const auto desktop = system_font("sans-serif", true, true);
             desktop && !fonts.empty() && desktop->path == fonts.front().path) {
    return;
  }
  for (const char* pattern : {"sans-serif:lang=ko", "sans-serif:lang=zh-cn", "Noto Sans CJK KR",
                              "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Droid Sans Fallback"}) {
    std::optional<FontFile> extra = system_font(pattern, true, true);
    if (!extra) continue;
    const bool known = std::ranges::any_of(fonts, [&](const FontFile& f) { return f.path == extra->path; });
    if (known || !read_font(std::filesystem::path(extra->path), *extra)) continue;
    log_channel("app")->info("interface: second CJK font for hangul and simplified characters {} ({})",
                             extra->path, pattern);
    fonts.push_back(std::move(*extra));
    return;
  }
  log_channel("app")->warn("interface: no font with hangul and simplified characters, tracks may show boxes");
}

// Desktop font (sans-serif), completed by a Japanese font for track titles.
std::vector<FontFile> find_fonts() {
  std::vector<FontFile> fonts;
  // The desktop font first: whatever Inter lacks (other scripts) comes from it.
  if (std::optional<FontFile> main = system_font("sans-serif");
      main && read_font(std::filesystem::path(main->path), *main))
    fonts.push_back(std::move(*main));
  // Japanese (and Chinese, Korean) titles: the CJK font fontconfig gives for the language, otherwise the
  // common families of the distributions (Fedora: google-noto-sans-cjk-fonts; Debian: fonts-noto-cjk; Arch:
  // noto-fonts-cjk).
  bool main_covers = false;
  for (const char* pattern : {"sans-serif:lang=ja", "Noto Sans CJK JP", "Noto Sans JP", "Source Han Sans",
                              "IPAexGothic", "TakaoGothic", "VL Gothic", "WenQuanYi Zen Hei",
                              "Droid Sans Fallback", "sans-serif:lang=zh-cn", "sans-serif:lang=ko"}) {
    std::optional<FontFile> cjk = system_font(pattern, true);
    if (!cjk) continue;
    // The desktop font is already the one fontconfig gives for this language: it covers it, there is nothing
    // to add or report.
    if (!fonts.empty() && cjk->path == fonts.front().path) {
      main_covers = true;
      continue;
    }
    if (!read_font(std::filesystem::path(cjk->path), *cjk)) continue;
    log_channel("app")->info("interface: CJK font {} ({})", cjk->path, pattern);
    fonts.push_back(std::move(*cjk));
    add_hangul_hanzi_fallback(fonts, pattern);
    return fonts;
  }
  if (main_covers) {
    log_channel("app")->info("interface: the desktop font covers Japanese, no fallback font");
    add_hangul_hanzi_fallback(fonts, nullptr);
    return fonts;
  }
  // None in the system: the one the Linux package ships (fonts/ next to the player, subtitle_fonts.h).
  if (const std::filesystem::path bundled = bundled_cjk_font(); !bundled.empty()) {
    FontFile cjk{.path = core::to_utf8(bundled), .index = 0};
    if (read_font(bundled, cjk)) {
      log_channel("app")->info("interface: no CJK font in the system, the package's {}", cjk.path);
      fonts.push_back(std::move(cjk));
      return fonts;
    }
  }
  log_channel("app")->warn(
      "interface: no CJK font found, Japanese titles will show as boxes (Noto Sans CJK)");
  return fonts;
}
#endif

// --- Loading into the atlas ---

// A fallback font, merged behind the embedded font.
bool add_fallback(ImFontAtlas& atlas, FontFile& file) {
  ImFontConfig config;
  config.MergeMode = true;
  config.PixelSnapH = true;
  // fontconfig stores the named instance number in a variable font's index (bits 16 and up): only the face
  // counts.
  config.FontNo = static_cast<ImU32>(std::max(file.index, 0)) & 0xFFFFU;
  config.FontDataOwnedByAtlas = false;  // file.data lives in PlayerUi
  return atlas.AddFontFromMemoryTTF(file.data->data(), static_cast<int>(file.data->size()), kUiFontSize,
                                    &config) != nullptr;
}

// A font read from memory that outlives the atlas. face: its number in a collection, a variable font's named
// instance in the high half; flags: the FreeType loader's; merge: behind the font before it.
ImFont* add_memory(ImFontAtlas& atlas, std::string_view bytes, unsigned face, unsigned flags, bool merge) {
  ImFontConfig config;
  config.MergeMode = merge;
  config.PixelSnapH = true;  // a letter that starts between two pixels is blurred by the texture's filter
  config.FontNo = face;
  config.FontDataOwnedByAtlas = false;
  config.FontLoaderFlags = flags;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): ImGui takes a void*, without writing into it
  void* data = const_cast<char*>(bytes.data());
  return atlas.AddFontFromMemoryTTF(data, static_cast<int>(bytes.size()), kUiFontSize, &config);
}

std::string_view bytes_of(const FamilyFile& file) {
  return {reinterpret_cast<const char*>(file.bytes.data()), file.bytes.size()};
}

// The face of the settings' font; as add_fallback, without its named instance.
unsigned face_of(const FamilyFile& file) {
  return static_cast<unsigned>(std::max(file.index, 0)) & 0xFFFFU;
}

// FreeType's face index of a variable font's named instance.
constexpr unsigned instance(unsigned number) {
  return number << 16U;
}

}  // namespace

ThemeFont theme_font(UiTheme theme) {
  // The instances of theme-fonts: 1 Regular, 2 Medium, 3 SemiBold, 4 Bold.
  constexpr unsigned kRegular = instance(1);
  constexpr unsigned kSemiBold = instance(3);
  constexpr unsigned kBold = instance(4);
  // Those of the titles' Inter: 1 SemiBold, 2 Bold.
  constexpr unsigned kInterSemiBold = instance(1);
  constexpr unsigned kInterBold = instance(2);
  switch (theme) {
    case UiTheme::Classic:
      break;
    case UiTheme::Fluent:
#ifdef _WIN32
      return {.family = "Segoe UI",
              .ttf = kUiFontTtf,
              .size = 18.0F,
              .icons = kIconsFluent,
              .system = "Segoe UI"};
#else
      return {.family = kUiFontFamily,
              .ttf = kUiFontTtf,
              .strong_ttf = kFontInterTitles,
              .strong = kInterSemiBold,
              .size = 17.0F,
              .icons = kIconsFluent};
#endif
    case UiTheme::Material:
      return {.family = "Roboto",
              .ttf = kFontRoboto,
              .regular = kRegular,
              .strong = instance(2),
              .size = 17.0F,
              .icons = kIconsMaterial};
    case UiTheme::Minimal:
      return {.family = "Geist",
              .ttf = kFontGeist,
              .regular = kRegular,
              .strong = kSemiBold,
              .size = 18.0F,
              .icons = kIconsMinimal};
    case UiTheme::Adwaita:
      return {.family = kUiFontFamily,
              .ttf = kUiFontTtf,
              .strong_ttf = kFontInterTitles,
              .strong = kInterBold,
              .size = 17.0F,
              .icons = kIconsAdwaita};
    case UiTheme::Salon:
      return {.family = "Figtree",
              .ttf = kFontFigtree,
              .regular = instance(2),
              .strong = kBold,
              .size = 20.0F,
              .icons = kIconsSalon};
    case UiTheme::MacOS:
    case UiTheme::Glass:
      return {.family = kUiFontFamily,
              .ttf = kUiFontTtf,
              .strong_ttf = kFontInterTitles,
              .strong = kInterSemiBold,
              .size = 17.0F,
              .icons = kIconsGlass};
    case UiTheme::Breeze:
      return {.family = "Noto Sans",
              .ttf = kFontNotoSans,
              .regular = kRegular,
              .strong = kSemiBold,
              .size = 18.0F,
              .icons = kIconsBreeze};
  }
  return {.family = kUiFontFamily,
          .ttf = kUiFontTtf,
          .strong_ttf = kFontInterTitles,
          .strong = kInterSemiBold,
          .size = kUiFontSize,
          .icons = {}};
}

std::vector<FontFile> search_fonts() {
  return find_fonts();
}

// The theme's font, then FontSearch's fallback fonts. ImGui rasterizes at the requested size.
LoadedFonts load_fonts(ImFontAtlas& atlas, std::vector<FontFile>& fallbacks, const ThemeFont& theme,
                       const FamilyFile* chosen) {
  LoadedFonts fonts;
  const auto log = log_channel("app");
  // One byte per pixel instead of four: the atlas only holds coverage, the drawing (placebo_imgui.cpp) reads
  // an r8 texture as the alpha of a white, and every new glyph sends the atlas again.
  atlas.TexDesiredFormat = ImTextureFormat_Alpha8;
#ifdef KIRARI_WITH_FREETYPE
  // FreeType reads the fonts stb_truetype cannot: OpenType CFF2 and variable fonts (Fedora's Noto Sans CJK).
  atlas.SetFontLoader(font_loader());
  constexpr unsigned kIconFlags = ImGuiFreeTypeLoaderFlags_NoHinting;
  const unsigned regular = theme.regular;
#else
  constexpr unsigned kIconFlags = 0;
  constexpr unsigned regular = 0;  // stb_truetype reads the file's default instance, its Regular
#endif
  fonts.chosen =
      chosen != nullptr && add_memory(atlas, bytes_of(*chosen), face_of(*chosen), 0, false) != nullptr;
  if (add_memory(atlas, theme.ttf, regular, 0, fonts.chosen) == nullptr) {
    if (!fonts.chosen) atlas.AddFontDefaultVector();
    log->error("interface: embedded font unreadable, ImGui vector font");
    return fonts;
  }
  log->info("interface: embedded font {}", theme.family);
  // Inter completes the other themes' fonts: arrows, mathematical signs.
  if (theme.ttf.data() != kUiFontTtf.data()) add_memory(atlas, kUiFontTtf, 0, 0, true);
  for (FontFile& file : fallbacks) {
    if (add_fallback(atlas, file)) {
      log->info("interface: fallback font {} loaded", file.path);
    } else {
      log->warn("interface: fallback font {} refused by the font loader (format not read)", file.path);
    }
  }
#ifdef KIRARI_WITH_FREETYPE
  // The titles: the theme's own weight, or the same font emboldened by FreeType.
  if (fonts.chosen)
    fonts.bold = add_memory(atlas, bytes_of(*chosen), face_of(*chosen), ImGuiFreeTypeLoaderFlags_Bold, false);
  const bool own_weight = theme.strong != 0;
  ImFont* strong = add_memory(
      atlas, theme.strong_ttf.empty() ? theme.ttf : theme.strong_ttf, own_weight ? theme.strong : regular,
      own_weight ? 0U : unsigned{ImGuiFreeTypeLoaderFlags_Bold}, fonts.bold != nullptr);
  if (fonts.bold == nullptr) fonts.bold = strong;
#endif
  if (!theme.icons.empty()) {
    fonts.icons = add_memory(atlas, theme.icons, 0, kIconFlags, false);
    if (fonts.icons == nullptr) log->error("interface: icon font of the theme unreadable");
  }
  return fonts;
}

}  // namespace kirari::app::play
