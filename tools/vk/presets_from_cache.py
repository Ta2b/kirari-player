#!/usr/bin/env python3
"""Tables pré-réglées du moteur Vulkan depuis le cache de l'autotuner d'un PC de référence.

L'autotuner (src/gpu/vulkan/backend/tune/autotune.cpp) écrit, à chaque construction,
« <cache>/vulkan/autotune.tsv » : une ligne par couche tranchée, « clé \\t variante \\t réglages
\\t version du pilote », la clé valant « carte|portée|signature|version des candidats ». Une couche mesurée
(TuneMode::Full, ou la liste courte) porte deux colonnes de plus : la version de l'abaissement sous laquelle
elle a été mesurée, et ses rangs, « variante/réglages/temps relatif » séparés par « ; », le choix d'abord
puis les autres par temps croissant, au plus trois. Une ligne sans ces colonnes (cache plus ancien, choix
repris d'une table ou revérifié sans mesure) n'est pas une mesure : ignorée.

Ce script relit un ou plusieurs de ces caches, garde les lignes de la version des candidats et de
l'abaissement en cours (lues dans tune/autotune.cpp et net/lower.h), et écrit
src/gpu/vulkan/backend/tune/presets.cpp : par famille, pilote et version des candidats, les trois meilleurs
rangs de chaque signature de couche (tune/presets.h). Une signature tranchée différemment selon le modèle ou
la résolution garde en tête le choix le plus fréquent (le premier dans l'ordre, à égalité), puis les autres
par temps relatif moyen ; elle est signalée. Les lignes de la porte stricte (« |strict », RIFE entre autres)
comptent comme les autres : leurs rangs sont aux sommes en float, et la table sert sous la porte réduite à ces
candidats (ranked_choices, tune/presets.h).

Sur un appareil de la famille, un choix de la table n'est pas remesuré : sa sortie est vérifiée une
fois contre le noyau direct. Une table d'une autre version des candidats ou de l'abaissement est ignorée par
le lecteur : remesurer et régénérer après chaque changement de l'une ou de l'autre.

Un cache se relève par « kirari --vk-autotune » (TuneMode::Full : chaque couche mesurée, tables écartées, réseaux
reconstruits) sur une carte de la famille, une lecture par réseau et taille de travail, avec un XDG_CACHE_HOME
propre ; le fichier est <XDG_CACHE_HOME>/kirari/engines/vulkan/autotune.tsv. Chaque table garde le pilote et la carte du
relevé (.driver_build, .cards), que le journal dit au démarrage.

Les caches relevés se rangent dans tools/vk/presets, nommés « <Famille>-<carte>-<n>.tsv » : sans --family, le script les relit tous, et une
nouvelle famille s'ajoute sans faire perdre les autres. Sans aucune source, il s'arrête en erreur plutôt que
d'écrire une table vide par-dessus la table en place (C46-04) ; --allow-empty demande cette table vide.
Un nom « <Famille>-<pilote>-<carte>-<n>.tsv » (pilote : radv, amd, nvidia) réserve la table à ce
pilote : RADV et le pilote AMD classent différemment les variantes matricielles.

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

Choice = tuple[str, str]  # variante, réglages


def candidate_set(backend: pathlib.Path = BACKEND) -> str:
    text = (backend / "tune" / "autotune.cpp").read_text(encoding="utf-8")
    found = re.search(r'kCandidateSet = "([^"]+)"', text)
    if not found:
        sys.exit("kCandidateSet introuvable dans tune/autotune.cpp")
    return found.group(1)


def lowering_version(backend: pathlib.Path = BACKEND) -> int:
    text = (backend / "net" / "lower.h").read_text(encoding="utf-8")
    found = re.search(r"kLoweringVersion = (\d+);", text)
    if not found:
        sys.exit("kLoweringVersion introuvable dans net/lower.h")
    return int(found.group(1))


def families(backend: pathlib.Path = BACKEND) -> set[str]:
    text = (backend / "device" / "family.h").read_text(encoding="utf-8")
    body = re.search(r"enum class GpuFamily[^{]*\{(.*?)\};", text, re.S)
    if not body:
        sys.exit("GpuFamily introuvable dans family.h")
    return set(re.findall(r"^\s*(\w+)\s*,", body.group(1), re.M))


def parse_ranking(text: str) -> list[tuple[Choice, float]] | None:
    """Les rangs « variante/réglages/temps relatif ; … » d'une ligne ; rien s'ils sont illisibles."""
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
    """Ce que les lignes d'une signature disent : le choix de chacune, les temps relatifs de chaque variante."""

    def __init__(self) -> None:
        self.first: collections.Counter[Choice] = collections.Counter()
        self.relative: dict[Choice, list[float]] = collections.defaultdict(list)

    def add(self, ranking: list[tuple[Choice, float]]) -> None:
        self.first[ranking[0][0]] += 1
        for choice, relative in ranking:
            self.relative[choice].append(relative)

    def ranks(self) -> list[tuple[Choice, float]]:
        best = max(sorted(self.first), key=lambda choice: self.first[choice])
        mean = {c: sum(v) / len(v) for c, v in self.relative.items()}
        others = sorted((c for c in mean if c != best), key=lambda c: (mean[c], c))
        return [(c, mean[c]) for c in [best, *others][:RANKS]]


def read_cache(path: pathlib.Path, wanted_set: str, lowering: int) -> tuple[dict, set[str], set[str], dict[str, int]]:
    """Les couches par (version des candidats, signature), les cartes et les pilotes vus, et les lignes écartées
    par raison."""
    layers: dict[tuple[str, int], Layer] = collections.defaultdict(Layer)
    cards: set[str] = set()
    drivers: set[str] = set()
    skipped: dict[str, int] = collections.Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split("\t")
        if len(fields) < 3:
            print(f"{path}:{number} : ligne abîmée, ignorée", file=sys.stderr)
            continue
        key = fields[0]
        key = key.removesuffix("|strict")
        parts = key.rsplit("|", 2)
        if len(parts) != 3 or "|" not in parts[0]:
            print(f"{path}:{number} : clé illisible, ignorée", file=sys.stderr)
            continue
        prefix, signature, cset = parts
        # « m8 » : la même version sur un appareil à tuiles 8 × 16 × 16 ; « q12 » : sur un appareil sans matrices,
        # tuiles de 12 quads comprises (candidate_set, tune/autotune.cpp).
        if cset not in (wanted_set, wanted_set + "m8", wanted_set + "q12"):
            skipped["autre version des candidats"] += 1
            continue
        if len(fields) < 6:
            skipped["sans mesure (cache ancien, table, revérifiée)"] += 1
            continue
        if fields[4] != str(lowering):
            skipped["autre version de l'abaissement"] += 1
            continue
        ranking = parse_ranking(fields[5])
        if not re.fullmatch(r"[0-9a-f]{16}", signature) or ranking is None:
            print(f"{path}:{number} : signature ou rangs illisibles, ignorés", file=sys.stderr)
            continue
        cards.add(prefix.split("|", 1)[0])
        drivers.add(fields[3])
        layers[(cset, int(signature, 16))].add(ranking)
    return layers, cards, drivers, skipped


DRIVERS = {"radv": "Radv", "amd": "AmdProprietary", "nvidia": "NvidiaProprietary"}


def split_name(name: str) -> tuple[str, str | None]:
    """La famille et le pilote (ou rien) d'un nom « <Famille>[-<pilote>]-<carte>-<n>.tsv »."""
    parts = name.split("-")
    return parts[0], DRIVERS.get(parts[1]) if len(parts) > 1 else None


def entry_text(label: str, signature: int, layer: Layer) -> str:
    if len(layer.first) > 1:
        others = ", ".join(f"{v} {t} ×{n}" for (v, t), n in sorted(layer.first.items()))
        print(f"{label} {signature:016x} : choix différents ({others})", file=sys.stderr)
    ranks = ", ".join(f'{{"{v}", "{t}", {r:.3f}}}' for (v, t), r in layer.ranks())
    return f"    {{.signature = 0x{signature:016x}, .ranked = {{{{{ranks}}}}}}},"


def render(merged: dict, sources: dict, drivers: dict, wanted_set: str, lowering: int) -> str:
    """Le texte de presets.cpp ; merged : (famille, pilote, candidats) → signature → Layer."""
    keys = sorted(merged, key=str)
    name = {k: f"k{k[0]}{k[1] or ''}{k[2]}" for k in keys}
    out = [
        "// Tables pré-réglées du moteur Vulkan (tune/presets.h), générées par tools/vk/presets_from_cache.py",
        "// depuis le cache de l'autotuner d'un PC de référence : ne pas modifier à la main. Version des",
        f"// candidats : {wanted_set} ; abaissement : {lowering}.",
    ]
    for key in keys:
        family, driver, cset = key
        label = family + (f" ({driver})" if driver else "") + f", {cset}"
        out.append(f"// {label} : {', '.join(sorted(sources[key]))}, {len(merged[key])} couches.")
    out += ["#include <array>", "#include <span>", "", '#include "gpu/vulkan/backend/tune/presets.h"', "",
            "namespace kirari::gpu::vk::net {", ""]
    if keys:
        out += ["namespace {", ""]
        for key in keys:
            out.append(f"constexpr std::array<PresetEntry, {len(merged[key])}> {name[key]}{{{{")
            out += [entry_text(name[key], s, merged[key][s]) for s in sorted(merged[key])]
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
    parser.add_argument("--family", nargs=2, action="append", default=[], metavar=("FAMILLE", "CACHE"),
                        help="une famille de GpuFamily et le autotune.tsv d'un appareil de cette famille "
                             "(sans : tools/vk/presets/<Famille>-*.tsv)")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--allow-empty", action="store_true", help="écrire une table vide quand il n'y a aucune source")
    args = parser.parse_args(argv)

    wanted_set = candidate_set()
    lowering = lowering_version()
    known = families()
    merged: dict[tuple, dict[int, Layer]] = {}
    sources: dict[tuple, set[str]] = collections.defaultdict(set)
    drivers: dict[tuple, set[str]] = collections.defaultdict(set)
    sources_given = args.family or [(p.name, str(p)) for p in sorted(KEPT.glob("*.tsv"))]
    if not sources_given and not args.allow_empty:
        sys.exit(f"aucune source : pas de {KEPT}/*.tsv et pas de --family ; la table en place n'est pas touchée "
                 "(--allow-empty pour écrire une table vide)")
    for given, cache in sources_given:
        family, driver = split_name(given)
        if family not in known or family in ("Unknown", "Software"):
            sys.exit(f"{family} : famille inconnue (family.h : {', '.join(sorted(known))})")
        layers, cards, seen, skipped = read_cache(pathlib.Path(cache), wanted_set, lowering)
        for why, count in sorted(skipped.items()):
            print(f"{cache} : {count} lignes ignorées ({why})", file=sys.stderr)
        for (cset, signature), layer in layers.items():
            table = merged.setdefault((family, driver, cset), {})
            into = table.setdefault(signature, Layer())
            into.first.update(layer.first)
            for choice, values in layer.relative.items():
                into.relative[choice].extend(values)
            sources[(family, driver, cset)] |= cards
            drivers[(family, driver, cset)] |= seen
    args.out.write_text(render(merged, sources, drivers, wanted_set, lowering), encoding="utf-8")
    print(f"{args.out} : {sum(len(t) for t in merged.values())} couches, {len(merged)} tables")
    return 0


if __name__ == "__main__":
    sys.exit(main())
