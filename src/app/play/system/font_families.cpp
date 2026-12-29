// The fonts installed on this computer (font_families.h).
#include "app/play/system/font_families.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <utility>

#if KIRARI_WITH_FONTCONFIG
#include <fontconfig/fontconfig.h>
#endif
#ifdef _WIN32
#include <windows.h>
#endif

#include "app/play/player/mapped_file.h"
#include "app/play/player/pumped_task.h"
#include "core/log.h"
#include "core/text.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

[[maybe_unused]] constexpr std::size_t kMaxFontBytes = std::size_t{256} << 20U;

#if KIRARI_WITH_FONTCONFIG
// The value of a pattern's string property, empty when it has none.
std::string text_of(const FcPattern* pattern, const char* property) {
  FcChar8* text = nullptr;
  if (FcPatternGetString(pattern, property, 0, &text) != FcResultMatch) return {};
  return reinterpret_cast<const char*>(text);
}

bool writes_latin(const FcPattern* pattern) {
  FcCharSet* charset = nullptr;
  return FcPatternGetCharSet(pattern, FC_CHARSET, 0, &charset) == FcResultMatch &&
         FcCharSetHasChar(charset, U'a') != FcFalse && FcCharSetHasChar(charset, U'Z') != FcFalse;
}

// The formats FreeType draws at any size: neither bitmap fonts nor Type 1, which libass does not take from
// the system either.
bool scalable_file(const std::string& path) {
  const std::string ext = core::ascii_lower(core::to_utf8(core::path_from_utf8(path).extension()));
  return ext == ".ttf" || ext == ".otf" || ext == ".ttc" || ext == ".otc";
}

std::vector<std::string> system_families() {
  std::vector<std::string> names;
  if (FcInit() == FcFalse) return names;
  FcPattern* every = FcPatternCreate();
  FcObjectSet* wanted = FcObjectSetBuild(FC_FAMILY, FC_CHARSET, FC_FILE, static_cast<char*>(nullptr));
  FcFontSet* fonts = every != nullptr && wanted != nullptr ? FcFontList(nullptr, every, wanted) : nullptr;
  if (fonts != nullptr) {
    for (const FcPattern* font : std::span(fonts->fonts, static_cast<std::size_t>(fonts->nfont))) {
      std::string family = text_of(font, FC_FAMILY);
      if (!family.empty() && family.front() != '.' && scalable_file(text_of(font, FC_FILE)) &&
          writes_latin(font))
        names.push_back(std::move(family));
    }
    FcFontSetDestroy(fonts);
  }
  if (wanted != nullptr) FcObjectSetDestroy(wanted);
  if (every != nullptr) FcPatternDestroy(every);
  return names;
}

// Among all its names: "Noto Sans CJK JP" has its Japanese one too.
bool has_family(const FcPattern* font, const std::string& family) {
  FcChar8* name = nullptr;
  for (int i = 0; FcPatternGetString(font, FC_FAMILY, i, &name) == FcResultMatch; ++i)
    if (core::iequal(reinterpret_cast<const char*>(name), family)) return true;
  return false;
}

std::optional<FamilyFile> system_file(const std::string& family) {
  if (FcInit() == FcFalse) return std::nullopt;
  FcPattern* wanted = FcPatternCreate();
  if (wanted == nullptr) return std::nullopt;
  FcPatternAddString(wanted, FC_FAMILY, reinterpret_cast<const FcChar8*>(family.c_str()));
  FcConfigSubstitute(nullptr, wanted, FcMatchPattern);
  FcDefaultSubstitute(wanted);
  FcResult result = FcResultNoMatch;
  FcPattern* match = FcFontMatch(nullptr, wanted, &result);
  std::optional<FamilyFile> found;
  // fontconfig always answers with a font, its closest one when the family is not there.
  if (match != nullptr && has_family(match, family)) {
    const std::string path = text_of(match, FC_FILE);
    int index = 0;
    FcPatternGetInteger(match, FC_INDEX, 0, &index);
    if (auto file =
            scalable_file(path) ? MappedFile::open(core::path_from_utf8(path), kMaxFontBytes) : nullptr)
      found = FamilyFile{.bytes = {file->data(), file->size()}, .index = index, .owner = file};
  }
  if (match != nullptr) FcPatternDestroy(match);
  FcPatternDestroy(wanted);
  return found;
}
#elif defined(_WIN32)
std::string to_utf8(const wchar_t* wide) {
  const int size = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
  if (size <= 1) return {};
  std::string text(static_cast<std::size_t>(size), '\0');
  WideCharToMultiByte(CP_UTF8, 0, wide, -1, text.data(), size, nullptr, nullptr);
  text.pop_back();  // the terminating zero
  return text;
}

// A device context of memory, for the life of a question.
class MemoryDc {
 public:
  MemoryDc() : dc_(CreateCompatibleDC(nullptr)) {}
  ~MemoryDc() {
    if (dc_ != nullptr) DeleteDC(dc_);
  }
  MemoryDc(const MemoryDc&) = delete;
  MemoryDc& operator=(const MemoryDc&) = delete;
  HDC get() const { return dc_; }

 private:
  HDC dc_;
};

int CALLBACK take_family(const LOGFONTW* font, const TEXTMETRICW* metrics, DWORD type, LPARAM out) {
  const auto& text = reinterpret_cast<const NEWTEXTMETRICEXW*>(metrics)->ntmTm;
  const bool outlines =
      type == TRUETYPE_FONTTYPE || (text.ntmFlags & (NTM_PS_OPENTYPE | NTM_TT_OPENTYPE)) != 0;
  // "@": the same family turned for vertical writing.
  if (outlines && font->lfFaceName[0] != L'@')
    reinterpret_cast<std::vector<std::string>*>(out)->push_back(to_utf8(font->lfFaceName));
  return 1;
}

std::vector<std::string> system_families() {
  std::vector<std::string> names;
  const MemoryDc dc;
  if (dc.get() == nullptr) return names;
  LOGFONTW every{};
  every.lfCharSet = ANSI_CHARSET;  // the fonts that write Latin letters, each once
  EnumFontFamiliesExW(dc.get(), &every, take_family, reinterpret_cast<LPARAM>(&names), 0);
  return names;
}

// The tags of GetFontData, written in the order of the file's bytes: a whole collection (.ttc), a table.
constexpr DWORD kCollection = 0x66637474;  // "ttcf"
constexpr DWORD kNames = 0x656D616E;       // "name"

using Bytes = std::span<const unsigned char>;

// A 16 or 32-bit big-endian number of a font file; 0 past its end.
std::uint32_t number_at(Bytes bytes, std::size_t at, std::size_t size) {
  if (at + size > bytes.size()) return 0;
  std::uint32_t value = 0;
  for (const unsigned char byte : bytes.subspan(at, size)) value = (value << 8U) | byte;
  return value;
}

// The name table of the face whose table directory starts at directory.
Bytes names_of(Bytes file, std::size_t directory) {
  const std::uint32_t tables = number_at(file, directory + 4, 2);
  for (std::size_t i = 0; i < tables; ++i) {
    const std::size_t entry = directory + 12 + i * 16;
    if (number_at(file, entry, 4) != 0x6E616D65) continue;  // "name"
    const std::size_t offset = number_at(file, entry + 8, 4);
    const std::size_t length = number_at(file, entry + 12, 4);
    if (offset <= file.size() && length <= file.size() - offset) return file.subspan(offset, length);
  }
  return {};
}

// The number in a collection of the face GDI selected, which it does not say: the one that has its name
// table.
int selected_face(HDC dc, Bytes collection) {
  const DWORD size = GetFontData(dc, kNames, 0, nullptr, 0);
  if (size == GDI_ERROR || size == 0 || size > collection.size()) return 0;
  std::vector<unsigned char> names(size);
  if (GetFontData(dc, kNames, 0, names.data(), size) != size) return 0;
  constexpr std::uint32_t kMostFaces = 256;  // a damaged file does not hold the caller
  const std::uint32_t count = std::min(number_at(collection, 8, 4), kMostFaces);
  for (std::uint32_t i = 0; i < count; ++i)
    if (std::ranges::equal(names_of(collection, number_at(collection, 12 + std::size_t{i} * 4, 4)), names))
      return static_cast<int>(i);
  return 0;
}

std::optional<FamilyFile> selected_file(HDC dc, const std::wstring& family) {
  std::array<wchar_t, LF_FACESIZE> given{};
  GetTextFaceW(dc, static_cast<int>(given.size()), given.data());
  // GDI always selects a font, its closest one when the family is not there.
  if (CompareStringOrdinal(given.data(), -1, family.c_str(), -1, TRUE) != CSTR_EQUAL) return std::nullopt;
  const DWORD whole = GetFontData(dc, kCollection, 0, nullptr, 0);
  const DWORD tag = whole != GDI_ERROR && whole != 0 ? kCollection : 0;
  const DWORD size = tag == kCollection ? whole : GetFontData(dc, 0, 0, nullptr, 0);
  if (size == GDI_ERROR || size == 0 || size > kMaxFontBytes) return std::nullopt;
  auto bytes = std::make_shared<std::vector<unsigned char>>(size);
  if (GetFontData(dc, tag, 0, bytes->data(), size) != size) return std::nullopt;
  const int index = tag == kCollection ? selected_face(dc, *bytes) : 0;
  return FamilyFile{.bytes = *bytes, .index = index, .owner = bytes};
}

std::optional<FamilyFile> system_file(const std::string& family) {
  const std::wstring wide = core::path_from_utf8(family).wstring();
  LOGFONTW wanted{};
  if (wide.empty() || wide.size() >= std::size(wanted.lfFaceName)) return std::nullopt;
  std::ranges::copy(wide, wanted.lfFaceName);
  wanted.lfCharSet = DEFAULT_CHARSET;
  wanted.lfWeight = FW_NORMAL;
  wanted.lfOutPrecision = OUT_TT_PRECIS;
  const MemoryDc dc;
  HFONT font = dc.get() != nullptr ? CreateFontIndirectW(&wanted) : nullptr;
  if (font == nullptr) return std::nullopt;
  const HGDIOBJ before = SelectObject(dc.get(), font);
  auto found = selected_file(dc.get(), wide);
  SelectObject(dc.get(), before);
  DeleteObject(font);
  return found;
}
#else
std::vector<std::string> system_families() {
  return {};
}
std::optional<FamilyFile> system_file(const std::string& /*family*/) {
  return std::nullopt;
}
#endif

}  // namespace

std::vector<std::string> installed_families() {
  std::vector<std::string> names = system_families();
  std::ranges::sort(names, [](const std::string& a, const std::string& b) {
    const std::string low_a = core::ascii_lower(a);
    const std::string low_b = core::ascii_lower(b);
    return low_a != low_b ? low_a < low_b : a < b;
  });
  const auto same = std::ranges::unique(
      names, [](const std::string& a, const std::string& b) { return core::iequal(a, b); });
  names.erase(same.begin(), same.end());
  return names;
}

std::optional<FamilyFile> family_file(const std::string& family) {
  return family.empty() ? std::nullopt : system_file(family);
}

const std::vector<std::string>* FontFamilies::request() {
  if (read_) return &families_;
  if (!future_)
    future_ =
        start_abandonable_task<std::vector<std::string>>("font list", [] { return installed_families(); });
  if (future_->wait_for(std::chrono::seconds(0)) != std::future_status::ready) return nullptr;
  read_ = true;
  if (auto found = future_->get()) {
    families_ = std::move(*found);
  } else {
    log_channel("app")->warn("font list: {}", found.error().detail);
  }
  return &families_;
}

}  // namespace kirari::app::play
