#!/usr/bin/env python3
"""Preset tables of the Vulkan engine from the autotuner cache of a reference PC.

The autotuner (src/gpu/vulkan/backend/tune/autotune.cpp) writes, at each build,
"<cache>/vulkan/autotune.tsv": one line per decided layer, "key \\t variant \\t settings \\t driver version", the key
being "card|scope|signature|candidates version". A measured layer (TuneMode::Full) carries two more
columns: the lowering version under which it was measured, and its ranks, "variant/settings/relative time"
separated by ";", the choice first then the others by increasing time, at most three. A line without these columns
(older cache, choice taken from a table or rechecked without measurement) is not a measurement: ignored.

This script reads one or more of these caches, keeps the lines of the current candidates and lowering versions
(read in tune/autotune.cpp and net/lower.h), and writes src/gpu/vulkan/backend/tune/presets.cpp: per family, driver
and candidates version, the three best ranks of each layer signature (tune/presets.h). A signature decided
differently depending on the model or the resolution takes first, among its lines' choices, the one with the least
mean relative time over all its lines, a variant missing from a line counting there as the last of its ranks (lower
bound of its time); a reduced-precision variant only goes ahead of float sums by more than kPrecisionTie, as in the
autotuner. The other ranks follow by that same mean time; the signature is flagged. Putting the most frequent
choice first made RIFE 4.22 lite's choice win at 5.2 times the time of RIFE 4.25's, on a layer they share (RTX 4070
Ti, block 0 from 38 to 106 µs). The lines of the strict gate ("|strict", RIFE among others) count like the others:
their ranks are at float sums, and the table serves under the gate reduced to these candidates (ranked_choices,
tune/presets.h).

On a device of the family, a choice from the table is not measured again: its output is checked once against the
direct kernel. The player ignores a table of another candidates or lowering version: measure again and regenerate
after each change of either.

A cache is collected by "kirari --vk-autotune" (TuneMode::Full: each layer measured, tables set aside, networks
rebuilt) on a card of the family, one playback per network and work size, with a clean XDG_CACHE_HOME; the file is
<XDG_CACHE_HOME>/kirari/engines/vulkan/autotune.tsv. Each table keeps the driver and the card of the collection
(.driver_build, .cards), which the log states at startup; the player takes a table only on the cards of
.cards (PCI vendor and device), another card of the family keeps its deduced choices.

The collected caches are filed in tools/vk/presets, named "<Family>-<card>-<n>.tsv": without --family, the script
reads them all, and a new family is added without losing the others. Without any source, it stops with an error
rather than write an empty table over the table in place; --allow-empty asks for that empty table. A name
"<Family>-<driver>-<card>-<n>.tsv" (driver: radv, amd, nvidia) reserves the table for that driver: RADV and the AMD
driver rank the matrix variants differently.

  cp autotune.tsv tools/vk/presets/AmdRdna4-radv-rx9070xt-1.tsv
  python3 tools/vk/presets_from_cache.py
  python3 tools/vk/presets_from_cache.py --family NvidiaAda a.tsv --family AmdRdna4 b.tsv
  clang-format-20 -i src/gpu/vulkan/backend/tune/presets.cpp
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BACKEND = ROOT / "src" / "gpu" / "vulkan" / "backend"
OUT = BACKEND / "tune" / "presets.cpp"
KEPT = ROOT / "tools" / "vk" / "presets"
RANKS = 3  # kPresetRanks, tune/presets.h

# The layers whose shape changed since the caches were collected, and which keep their ranks: signature collected,
# signature played. DistilDRBA's encoder, collected on a batch of three images, now takes one (kDrbaFusedDerivation,
# onnx/drba_split.h): the same convolutions at the same height and width, on a third of the pixels.
RESHAPED = {
    0xD75F1C5EC810BC13: 0x2F95545B0DE3E0D3,  # 3 -> 16, stride 2
    0xFA9F67EA1B71133C: 0x7C707577E07DAB7C,  # 16 -> 16
    0xFD0B012669058811: 0x7D4FF94F695F16D1,  # the ConvTranspose, by phase
    0xD8C36794F4508851: 0x59085FBDF4AA1711,
    0xA27F42050C880411: 0x22C43A2E0CE192D1,
    0x546883C995D30011: 0xD4AD7BF2962C8ED1,
}

# The variants that a newer kernel replaces, one that the cards of the caches have never timed: a layer with one of them
# among its ranks has no row, and takes the deduced choice, the newer kernel (net/conv_depthwise.h).
REPLACED = {"depthwise"}

Choice = tuple[str, str]  # variant, settings


def candidate_set(backend: pathlib.Path = BACKEND) -> str:
    text = (backend / "tune" / "autotune.cpp").read_text(encoding="utf-8")
    found = re.search(r'kCandidateSet = "([^"]+)"', text)
    if not found:
        sys.exit("kCandidateSet not found in tune/autotune.cpp")
    return found.group(1)


def lowering_version(backend: pathlib.Path = BACKEND) -> int:
    text = (backend / "net" / "lower.h").read_text(encoding="utf-8")
    found = re.search(r"kLoweringVersion = (\d+);", text)
    if not found:
        sys.exit("kLoweringVersion not found in net/lower.h")
    return int(found.group(1))


def precision_tie(backend: pathlib.Path = BACKEND) -> float:
    text = (backend / "tune" / "autotune.cpp").read_text(encoding="utf-8")
    found = re.search(r"kPrecisionTie = ([0-9.]+);", text)
    if not found:
        sys.exit("kPrecisionTie not found in tune/autotune.cpp")
    return float(found.group(1))


def low_precision(variant: str) -> bool:
    """tune/autotune.h, low_precision: sums in float16 or dynamic INT8."""
    return (variant == "coopmat_acc16" or variant.endswith("_f16p")
            or (variant.startswith("c") and variant.endswith("_wino"))
            or variant == "window_i8_f16")


def families(backend: pathlib.Path = BACKEND) -> set[str]:
    text = (backend / "device" / "family.h").read_text(encoding="utf-8")
    body = re.search(r"enum class GpuFamily[^{]*\{(.*?)\};", text, re.S)
    if not body:
        sys.exit("GpuFamily not found in family.h")
    return set(re.findall(r"^\s*(\w+)\s*,", body.group(1), re.M))


def parse_ranking(text: str) -> list[tuple[Choice, float]] | None:
    """The ranks "variant/settings/relative time; …" of a line; nothing if they are unreadable."""
    out = []
    for item in text.split(";"):
        parts = item.split("/")
        if len(parts) != 3 or not re.fullmatch(r"[\w-]+", parts[0]) or not re.fullmatch(r"(\d+(,\d+)*)?", parts[1]):
            return None
        try:
            relative = float(parts[2])
        except ValueError:
            return None
        out.append(((parts[0], parts[1]), relative))
    return out or None


class Layer:
    """What the lines of a signature say: the choice of each, and its ranks."""

    def __init__(self) -> None:
        self.first: collections.Counter[Choice] = collections.Counter()
        self.lines: list[dict[Choice, float]] = []

    def add(self, ranking: list[tuple[Choice, float]]) -> None:
        self.first[ranking[0][0]] += 1
        self.lines.append(dict(ranking))

    def merge(self, other: Layer) -> None:
        self.first.update(other.first)
        self.lines.extend(other.lines)

    def replaced(self) -> bool:
        return any(variant in REPLACED for line in self.lines for variant, _ in line)

    def ranks(self, tie: float) -> list[tuple[Choice, float]]:
        seen = {choice for line in self.lines for choice in line}
        mean = {c: sum(line.get(c, max(line.values())) for line in self.lines) / len(self.lines) for c in seen}
        # The head among the lines' choices: the autotuner has already weighed precision against time there.
        chosen = sorted(self.first, key=lambda c: (mean[c], c))
        best = chosen[0]
        floats = [c for c in chosen if not low_precision(c[0])]
        if low_precision(best[0]) and floats and mean[floats[0]] <= tie * mean[best]:
            best = floats[0]
        others = sorted((c for c in seen if c != best), key=lambda c: (mean[c], c))
        return [(c, mean[c]) for c in [best, *others][:RANKS]]


def read_cache(path: pathlib.Path, wanted_set: str, lowering: int) -> tuple[dict, set[str], set[str], dict[str, int]]:
    """The layers by (candidates version, signature), the cards and drivers seen, and the lines set aside by
    reason."""
    layers: dict[tuple[str, int], Layer] = collections.defaultdict(Layer)
    cards: set[str] = set()
    drivers: set[str] = set()
    skipped: dict[str, int] = collections.Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split("\t")
        if len(fields) < 3:
            print(f"{path}:{number}: damaged line, ignored", file=sys.stderr)
            continue
        key = fields[0]
        key = key.removesuffix("|strict")
        parts = key.rsplit("|", 2)
        if len(parts) != 3 or "|" not in parts[0]:
            print(f"{path}:{number}: unreadable key, ignored", file=sys.stderr)
            continue
        prefix, signature, cset = parts
        # "q12": the same version on a device without matrices, tiles of 12 quads included (candidate_set,
        # tune/autotune.cpp).
        if cset not in (wanted_set, wanted_set + "q12"):
            skipped["other candidate version"] += 1
            continue
        if len(fields) < 6:
            skipped["without measurement (old cache, table, re-checked)"] += 1
            continue
        if fields[4] != str(lowering):
            skipped["other lowering version"] += 1
            continue
        ranking = parse_ranking(fields[5])
        if not re.fullmatch(r"[0-9a-f]{16}", signature) or ranking is None:
            print(f"{path}:{number}: signature or ranks unreadable, ignored", file=sys.stderr)
            continue
        cards.add(prefix.split("|", 1)[0])
        drivers.add(fields[3])
        collected = int(signature, 16)
        layers[(cset, RESHAPED.get(collected, collected))].add(ranking)
    return layers, cards, drivers, skipped


DRIVERS = {"radv": "Radv", "amd": "AmdProprietary", "nvidia": "NvidiaProprietary"}


def split_name(name: str) -> tuple[str, str | None]:
    """The family and driver (or nothing) of a name "<Family>[-<driver>]-<card>-<n>.tsv"."""
    parts = name.split("-")
    return parts[0], DRIVERS.get(parts[1]) if len(parts) > 1 else None


def entry_text(label: str, signature: int, layer: Layer, tie: float) -> str:
    if len(layer.first) > 1:
        others = ", ".join(f"{v} {t} ×{n}" for (v, t), n in sorted(layer.first.items()))
        print(f"{label} {signature:016x}: different choices ({others})", file=sys.stderr)
    ranks = ", ".join(f'{{"{v}", "{t}", {r:.3f}}}' for (v, t), r in layer.ranks(tie))
    return f"    {{.signature = 0x{signature:016x}, .ranked = {{{{{ranks}}}}}}},"


def render(merged: dict, sources: dict, drivers: dict, wanted_set: str, lowering: int, tie: float) -> str:
    """The text of presets.cpp; merged: (family, driver, candidates) → signature → Layer."""
    keys = sorted(merged, key=str)
    name = {k: f"k{k[0]}{k[1] or ''}{k[2]}" for k in keys}
    out = [
        "// Preset tables of the Vulkan engine (tune/presets.h), generated by tools/vk/presets_from_cache.py",
        "// from the autotuner cache of a reference PC: do not edit by hand. Candidates version:",
        f"// {wanted_set}; lowering: {lowering}.",
    ]
    for key in keys:
        family, driver, cset = key
        label = family + (f" ({driver})" if driver else "") + f", {cset}"
        out.append(f"// {label}: {', '.join(sorted(sources[key]))}, {len(merged[key])} layers.")
    out += ["#include <array>", "#include <span>", "", '#include "gpu/vulkan/backend/tune/presets.h"', "",
            "namespace kirari::gpu::vk::net {", ""]
    if keys:
        out += ["namespace {", ""]
        for key in keys:
            out.append(f"constexpr std::array<PresetEntry, {len(merged[key])}> {name[key]}{{{{")
            out += [entry_text(name[key], s, merged[key][s], tie) for s in sorted(merged[key])]
            out += ["}};", ""]
        out += ["}  // namespace", ""]
    out.append("std::span<const PresetTable> preset_tables() {")
    if keys:
        out.append(f"  static constexpr std::array<PresetTable, {len(keys)}> kTables{{{{")
        for key in keys:
            family, driver, cset = key
            pinned = f".driver = DriverKind::{driver}, " if driver else ""
            out.append(f'      {{.family = GpuFamily::{family}, {pinned}.candidates = "{cset}", '
                       f".lowering = {lowering}, .entries = {name[key]}, "
                       f'.driver_build = "{" ".join(sorted(drivers[key]))}", .cards = "{" ".join(sorted(sources[key]))}"}},')
        out.append("  }};")
    else:
        out.append("  static constexpr std::array<PresetTable, 0> kTables{};")
    out += ["  return kTables;", "}", "", "}  // namespace kirari::gpu::vk::net", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", nargs=2, action="append", default=[], metavar=("FAMILY", "CACHE"),
                        help="a GpuFamily family and the autotune.tsv of a device of that family "
                             "(without: tools/vk/presets/<Family>-*.tsv)")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--allow-empty", action="store_true", help="write an empty table when there is no source")
    args = parser.parse_args(argv)

    wanted_set = candidate_set()
    lowering = lowering_version()
    known = families()
    merged: dict[tuple, dict[int, Layer]] = {}
    sources: dict[tuple, set[str]] = collections.defaultdict(set)
    drivers: dict[tuple, set[str]] = collections.defaultdict(set)
    sources_given = args.family or [(p.name, str(p)) for p in sorted(KEPT.glob("*.tsv"))]
    if not sources_given and not args.allow_empty:
        sys.exit(f"no source: no {KEPT}/*.tsv and no --family; the table in place is not touched "
                 "(--allow-empty to write an empty table)")
    for given, cache in sources_given:
        family, driver = split_name(given)
        if family not in known or family in ("Unknown", "Software"):
            sys.exit(f"{family}: unknown family (family.h: {', '.join(sorted(known))})")
        layers, cards, seen, skipped = read_cache(pathlib.Path(cache), wanted_set, lowering)
        for why, count in sorted(skipped.items()):
            print(f"{cache}: {count} lines ignored ({why})", file=sys.stderr)
        for (cset, signature), layer in layers.items():
            table = merged.setdefault((family, driver, cset), {})
            table.setdefault(signature, Layer()).merge(layer)
            sources[(family, driver, cset)] |= cards
            drivers[(family, driver, cset)] |= seen
    for key, table in merged.items():
        kept = {signature: layer for signature, layer in table.items() if not layer.replaced()}
        print(f"{'-'.join(filter(None, key))}: {len(table) - len(kept)} layers left to a newer kernel", file=sys.stderr)
        merged[key] = kept
    args.out.write_text(render(merged, sources, drivers, wanted_set, lowering, precision_tie()), encoding="utf-8")
    print(f"{args.out}: {sum(len(t) for t in merged.values())} layers, {len(merged)} tables")
    return 0


if __name__ == "__main__":
    sys.exit(main())
