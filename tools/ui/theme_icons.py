#!/usr/bin/env python3
"""The icon fonts of the interface themes, from third_party/theme-icons/icons.json.

    tools/ui/theme_icons.py [folder]

One TrueType font per theme, one glyph per icon, at the code points of `Icon` in src/app/play/ui/theme_icons.h
(the order of NAMES). The square an icon was drawn in is the em square, so that a glyph set at N pixels fills
N x N pixels. Needs fontTools, skia-pathops and svgelements; the output does not depend on the clock.
"""
import json
import pathlib
import sys

import pathops
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from svgelements import Arc, Close, CubicBezier, Line, Move, Path, QuadraticBezier

EM = 2048
FIRST = 0xE000
NAMES = (
    "play pause prev next back fwd speaker mute cc lang full unfull gear close right left down up updown check "
    "warning folder undo redo preset upscale motion image apps screen globe export translate "
    "enhance stabilize hdr palette moon list menu"
).split()


def outline(path):
    """The icon's filled outline: overlaps merged, contours turned the way TrueType fills them."""
    shape = pathops.Path()
    for piece in Path(path):
        if isinstance(piece, Move):
            shape.moveTo(*piece.end)
        elif isinstance(piece, Close):
            shape.close()
        elif isinstance(piece, Line):
            shape.lineTo(*piece.end)
        elif isinstance(piece, CubicBezier):
            shape.cubicTo(*piece.control1, *piece.control2, *piece.end)
        elif isinstance(piece, QuadraticBezier):
            shape.quadTo(*piece.control, *piece.end)
        elif isinstance(piece, Arc):
            for cubic in piece.as_cubic_curves():
                shape.cubicTo(*cubic.control1, *cubic.control2, *cubic.end)
    shape.simplify(fix_winding=True, keep_starting_points=False)
    return shape


def build(theme, entry, target):
    x0, y0, side = entry["box"]
    scale = EM / side
    glyphs = {".notdef": TTGlyphPen(None).glyph()}
    codes = {}
    for index, name in enumerate(NAMES):
        icon = entry["icons"].get(name)
        if icon is None:
            continue
        pen = TTGlyphPen(None)
        # SVG's y goes down, a font's goes up; the reversal also turns the contours, hence reverse_direction.
        flip = TransformPen(Cu2QuPen(pen, max_err=1.0, reverse_direction=True),
                            (scale, 0, 0, -scale, -x0 * scale, (y0 + side) * scale))
        outline(icon["path"]).draw(flip)
        glyphs[name] = pen.glyph()
        codes[FIRST + index] = name
    order = list(glyphs)
    font = FontBuilder(EM, isTTF=True)
    font.setupGlyphOrder(order)
    font.setupCharacterMap(codes)
    font.setupGlyf(glyphs)
    font.setupHorizontalMetrics({name: (EM, font.font["glyf"][name].xMin if name in codes.values() else 0)
                                 for name in order})
    font.setupHorizontalHeader(ascent=EM, descent=0)
    font.setupOS2(sTypoAscender=EM, sTypoDescender=0, usWinAscent=EM, usWinDescent=0)
    font.setupNameTable({"familyName": f"Kirari {theme.capitalize()} Icons", "styleName": "Regular"})
    font.setupPost(keepGlyphNames=False)
    font.font["head"].created = font.font["head"].modified = 0
    font.font.recalcTimestamp = False
    font.save(target)


def main():
    root = pathlib.Path(__file__).resolve().parents[2] / "third_party" / "theme-icons"
    folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else root
    for theme, entry in json.loads((root / "icons.json").read_text()).items():
        build(theme, entry, folder / f"{theme}.ttf")
        print(theme, len(entry["icons"]), "icons")


if __name__ == "__main__":
    main()
