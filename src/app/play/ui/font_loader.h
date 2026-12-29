// ImGui's FreeType font loader, with the size set again before each glyph (font_loader.cpp).
#pragma once

#ifdef KIRARI_WITH_FREETYPE

struct ImFontLoader;

namespace kirari::app::play {

const ImFontLoader* font_loader();

}  // namespace kirari::app::play

#endif
