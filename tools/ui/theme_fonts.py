#!/usr/bin/env python3
"""The text fonts of the interface themes, reduced from their variable sources (third_party/theme-fonts).

    tools/ui/theme_fonts.py [folder]

Each source is taken at a pinned commit of github.com/google/fonts and checked by its SHA-256, then reduced to
the Latin, Greek and Cyrillic letters and the signs of the interface, on the weight axis alone (400 to 700):
Noto Sans weighs 2 MB with everything. Of Inter, whose Regular comes from its own release (third_party/inter),
only the weights of the titles stay, drawn for their size. The rest (Japanese, symbols) comes from the system's fonts, as for
Inter. Needs fontTools; the output does not depend on the clock.
"""
import hashlib
import io
import pathlib
import sys
import urllib.request

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._f_v_a_r import NamedInstance
from fontTools.varLib import instancer

COMMIT = "d50d12f162efc7bde4ce60f64b03949c56c9f317"
SOURCES = {
    "Inter": ("ofl/inter/Inter%5Bopsz,wght%5D.ttf", "29160a80ff49ddcab2c97711247e08b1fab27a484a329ce8b813d820dc559031"),
    "Geist": ("ofl/geist/Geist%5Bwght%5D.ttf", "73894e0448cae90a92b6c2f8732b7bb9acb7b94c418bff559dad4a18e1de9659"),
    "Figtree": ("ofl/figtree/Figtree%5Bwght%5D.ttf", "26ad3db9b31ff7dde67a91ff515d022d2f495cd506590699cf264f0bfe6fb714"),
    "Roboto": ("ofl/roboto/Roboto%5Bwdth,wght%5D.ttf", "d7598e12c5dbef095ff8272cfc55da0250bd07fbdecbac8a530b9b277872a134"),
    "NotoSans": ("ofl/notosans/NotoSans%5Bwdth,wght%5D.ttf", "bfb7bb691513f12e734dc346c03a03f784912432d7e3fa8e56efcf906fe86b3d"),
}
LETTERS = [
    *range(0x20, 0x7F), *range(0xA0, 0x250), *range(0x2B0, 0x300), *range(0x370, 0x400), *range(0x400, 0x530),
    *range(0x1E00, 0x1F00), *range(0x2000, 0x2070), *range(0x20A0, 0x20C0), *range(0x2100, 0x2150),
    *range(0x2190, 0x2194), 0x2212, 0x2248, 0x2260, 0x2264, 0x2265, 0x2202, 0x2211, 0x221A, 0x221E, 0x222B,
]


# The weights kept, and the other axes set elsewhere than at their default.
WEIGHTS = {"Inter": (600, 600, 700)}
FIXED = {"Inter": {"opsz": 20}}


def reduced(name, data):
    font = TTFont(io.BytesIO(data), recalcTimestamp=False)
    options = subset.Options(layout_features=["kern", "mark", "mkmk", "ccmp", "locl"], hinting=False,
                             name_IDs=["*"], notdef_outline=True, drop_tables=["DSIG", "MVAR", "meta"])
    options.recalc_timestamp = False
    cut = subset.Subsetter(options)
    cut.populate(unicodes=LETTERS)
    cut.subset(font)
    limits = {axis.axisTag: None for axis in font["fvar"].axes if axis.axisTag != "wght"}
    font = instancer.instantiateVariableFont(font, {**limits, **FIXED.get(name, {}), "wght": WEIGHTS.get(name, (400, 400, 700))})
    if not font["fvar"].instances:  # Inter names none at this drawing size: the player asks for them by number
        for weight in sorted(set(WEIGHTS[name])):
            instance = NamedInstance()
            instance.subfamilyNameID = 2
            instance.coordinates = {"wght": weight}
            font["fvar"].instances.append(instance)
    out = io.BytesIO()
    font.save(out)
    return out.getvalue()


def main():
    root = pathlib.Path(__file__).resolve().parents[2] / "third_party" / "theme-fonts"
    folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else root
    for name, (path, sha) in SOURCES.items():
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/google/fonts/{COMMIT}/{path}") as answer:
            data = answer.read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            sys.exit(f"{name}: SHA-256 {got}, expected {sha}")
        (folder / f"{name}.ttf").write_bytes(reduced(name, data))
        print(name, len(data), "->", (folder / f"{name}.ttf").stat().st_size)


if __name__ == "__main__":
    main()
