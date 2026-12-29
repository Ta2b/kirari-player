// The FreeType loader of Dear ImGui 1.93 remembers, by its address, the size (ImFontBaked) it last gave to
// FreeType. When the atlas drops sizes that no longer serve, ImGui moves the others down in their pool: one
// can land at the remembered address, and its next new glyph is drawn at the size FreeType kept, too large or
// too small. The themes use enough sizes for it to show. Here FreeType is asked itself which size it holds.
#include "app/play/ui/font_loader.h"

#ifdef KIRARI_WITH_FREETYPE

#include <ft2build.h>
#include FT_FREETYPE_H
#include FT_SIZES_H

#include <imgui.h>
#include <imgui_internal.h>

#include "imgui_freetype.h"

namespace kirari::app::play {
namespace {

bool load_glyph(ImFontAtlas* atlas, ImFontConfig* source, ImFontBaked* baked, void* data, int glyph,
                ImFontGlyph* out, float* advance) {
  // The loader's data for a source at a size (ImGui_ImplFreeType_FontSrcBakedData): the FT_Size alone.
  if (const FT_Size size = *static_cast<FT_Size*>(data); size != nullptr && size->face->size != size)
    FT_Activate_Size(size);
  return ImGuiFreeType::GetFontLoader()->FontBakedLoadGlyph(atlas, source, baked, data, glyph, out, advance);
}

}  // namespace

const ImFontLoader* font_loader() {
  static const ImFontLoader kLoader = [] {
    ImFontLoader loader = *ImGuiFreeType::GetFontLoader();
    if (loader.FontBakedSrcLoaderDataSize == sizeof(FT_Size)) loader.FontBakedLoadGlyph = load_glyph;
    return loader;
  }();
  return &kLoader;
}

}  // namespace kirari::app::play

#endif
