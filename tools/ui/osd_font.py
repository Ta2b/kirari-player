#!/usr/bin/env python3
"""The bold of the on-screen statistics: a static font, made from the Inter of the titles (theme_fonts.py).

    tools/ui/osd_font.py

libass takes a font embedded in memory at its default weight: it cannot reach the bold of a variable font, and
emboldens the regular one by too little to be seen. Its size comes from the "win" metrics, taken here from the
Regular (third_party/inter): with the source's, the bold letters would be 15 % smaller than the others.
Needs fontTools; the output does not depend on the clock.
"""
import pathlib

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer


def main():
    third_party = pathlib.Path(__file__).resolve().parents[2] / "third_party"
    regular = TTFont(third_party / "inter" / "Inter-Regular.ttf")
    font = TTFont(third_party / "theme-fonts" / "Inter.ttf", recalcTimestamp=False)
    font = instancer.instantiateVariableFont(font, {"wght": 700})
    if "STAT" in font:
        del font["STAT"]
    names = font["name"]
    names.names = [record for record in names.names if record.nameID in (0, 5, 13, 14)]
    for number, text in ((1, "Inter"), (2, "Bold"), (3, "Inter-Bold-kirari"), (4, "Inter Bold"), (6, "Inter-Bold")):
        names.setName(text, number, 3, 1, 0x409)
    font["OS/2"].usWeightClass = 700
    font["OS/2"].usWinAscent = regular["OS/2"].usWinAscent
    font["OS/2"].usWinDescent = regular["OS/2"].usWinDescent
    font["OS/2"].fsSelection = (font["OS/2"].fsSelection & ~0x40) | 0x20
    font["head"].macStyle |= 1
    font["post"].underlinePosition = regular["post"].underlinePosition
    font["post"].underlineThickness = regular["post"].underlineThickness
    out = third_party / "theme-fonts" / "InterBold.ttf"
    font.save(out)
    print(out.name, out.stat().st_size)


if __name__ == "__main__":
    main()
