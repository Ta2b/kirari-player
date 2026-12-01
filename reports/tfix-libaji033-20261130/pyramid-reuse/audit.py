"""Inventaire statique ciblé du réemploi des pyramides TemporalFix, sans GPU."""

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "build/chantier-nvidia/upgrade-11.5-20261130/src/src"
BACKEND = Path("gpu/cuda/backend")
CANDIDATE = HERE.parent / "conf-product-candidate/src" / BACKEND / "tfix_blend_kernels.cu"
PATTERNS = {
    "launch_tfix_pyramid": r"\blaunch_tfix_pyramid\s*\(",
    "pyramid_kernel<<<": r"\bpyramid_kernel\s*<<<",
    "tfix::pyramid": r"\btfix\s*::\s*pyramid\s*\(",
}
EXPECTED = {
    "launch_tfix_pyramid": {
        "tfix_fused_engine.cpp": 1, "tfix_fused_kernels.cu": 1,
        "tfix_fused_kernels.h": 1, "tfix_fused_native.cpp": 1,
    },
    "pyramid_kernel<<<": {"tfix_fused_kernels.cu": 1},
    "tfix::pyramid": {"tfix_fused_kernels.cu": 4, "tfix_blend_kernels.cu": 2},
}
LITERALS = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


class Divergence(ValueError):
    """La conclusion figée ne s'applique plus sans relire le changement."""


def code_only(text):
    return LITERALS.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def inventory(sources):
    calls = {name: {} for name in PATTERNS}
    for file, content in sorted(sources.items()):
        body = code_only(content)
        for name, pattern in PATTERNS.items():
            lines = [body.count("\n", 0, m.start()) + 1 for m in re.finditer(pattern, body)]
            if lines:
                calls[name][str(file)] = lines
    return calls


def audit(source, candidate=None, *, overrides=None):
    overrides = overrides or {}

    def load(file):
        return overrides[file] if file in overrides else file.read_text(encoding="utf-8")

    backend = source / BACKEND
    files = {p.relative_to(backend): p for p in backend.rglob("*")
             if p.suffix in {".cu", ".cuh", ".cpp", ".h"} and p.is_file()}
    blend = Path("tfix_blend_kernels.cu")
    tile = Path("tfix_conf_filter_tile.cuh")
    if candidate is not None:
        files[blend] = candidate
        files[tile] = candidate.with_name(tile.name)
    texts = {name: load(path) for name, path in files.items()}
    calls = inventory(texts)
    for symbol, expected in EXPECTED.items():
        found = {name: len(lines) for name, lines in calls[symbol].items()}
        if found != expected:
            raise Divergence(f"inventaire {symbol} : {found} (attendu {expected})")

    evidence = {}

    def require(label, name, *fragments):
        key = Path(name)
        path = files[key] if key in files else source / key
        body = code_only(texts[key] if key in texts else load(path))
        for fragment in fragments:
            words = re.split(r"\s+", fragment.strip())
            pattern = r"\s+".join(re.escape(word) for word in words)
            match = re.search(pattern, body)
            if match is None:
                raise Divergence(f"{label} : ancre absente ({path.name}: {fragment})")
            line = body.count("\n", 0, match.start()) + 1
            evidence.setdefault(label, []).append(f"{name}:{line}")

    require("dimensions et segments", "kernels/spec/tfix_fused.h",
            "return height >= 16 && width >= 16 && height % 2 == 0 && width % 2 == 0;",
            "p.pyramid[static_cast<std::size_t>(l)] = take(tfix_level(l, height, width).elements());")
    require("appel de qualification", "tfix_fused_native.cpp",
            "std::expected<TrialWindow, Refusal> trial_window(",
            "launch_tfix_pyramid(image, own, h, w, half, scratch.stream)")
    require("production FP16", "tfix_fused_kernels.cu",
            "const int s = 8 >> level;",
            "const int lh = (height + s - 1) / s; const int lw = (width + s - 1) / s;",
            "const Axis ax = tfix::resize_axis(x, width, lw); const Axis ay = tfix::resize_axis(y, height, lh);",
            "__float2half_rn(blurred_sample(src, height, width, ax, ay));",
            "const __half* source = half ? out + p.image : static_cast<const __half*>(image);",
            "s.pyramid[l] = packed.pyramid[i];")
    require("adresses", "tfix_fused.cuh",
            "return s.half ? half_ptr(s.table->packed[r], s.image) : half_ptr(s.table->rgb[r]);",
            "return half_ptr(s.table->packed[r], s.pyramid[level]);")
    require("adresses", "tfix_fused_engine.cpp",
            "table.packed[r] = fused_address(inputs[frames + r]);",
            "cudaMemcpyAsync(device_table, &table, sizeof(table), cudaMemcpyHostToDevice, stream)")
    require("X0 et glue", "tfix_fused_kernels.cu",
            "kSupportFrame[kernels::kTfixSupports] = {0, 1, 2, 4, 5, 6};",
            "tfix::pyramid(s, kernels::kTfixCenter, 0);",
            "tfix::pyramid(s, kSupportFrame[k], 0);",
            "tfix::pyramid(s, kernels::kTfixCenter, level);",
            "tfix::pyramid(s, kSupportFrame[k], level);",
            "previous_resized(p, ax, ay, prev);",
            "const __half fx = __float2half_rn(2.0F * prev[0]);",
            "__float2half_rn(tfix::zero_sample(support + c * plane, tap));")
    require("ordre de fenêtre", "tfix_fused_engine.cpp",
            "for (int level = 1; level < kernels::kTfixLevels; ++level)",
            "launch_tfix_glue(shape, level, stream)", "if (auto ok = block(level); !ok) return ok;",
            "launch_tfix_conf(shape, stream)")
    require("confiance lit L2 et son flot final", str(blend),
            "kFrame[kernels::kTfixSupports] = {0, 1, 2, 4, 5, 6};",
            "l.y = tfix::view(s, s.y[2],", "l.flow = tfix::view(s, s.x[2],",
            "tfix::pyramid(s, kernels::kTfixCenter, 2);",
            "tfix::pyramid(s, kFrame[k], 2);",
            "const float hx = warp::rounded(0.5F * warp::rounded(down[0]));",
            "const float wf = warp::rounded(tfix::zero_sample(support + from, tap));")
    require("RGB déplacé", str(blend),
            "const __half* image = tfix::net_image(s, kFrame[k]);",
            "const float fx = warp::rounded(2.0F * v[0]);",
            "warp::rounded(tfix::zero_sample(image + c * plane, tap))",
            "const float wi = warp::rounded(down[3 + c]);")
    if candidate is None:
        require("réduction stock", str(blend), "down[ch] += w * cell[ch];")
    else:
        require("réduction séparable", str(blend),
                "tfix_research::filter_horizontal(filter, tid, threads);",
                "tfix_research::filter_vertical(filter,")
        require("intermédiaire FP32", str(tile),
                "float horizontal[kChannels][kSide][kSize];",
                "tile.horizontal[ch][row][x] = sum;",
                "sum = __fmaf_rn(filter_weight(tap), tile.horizontal[ch][2 * local_y + tap][local_x], sum);")
    require("mélange sans arrondi intermédiaire RGB", str(blend),
            "num[c] += a * tfix::zero_sample(image + c * plane, tap);")
    require("clé par image", "app/play/temporal_window.cpp",
            "r.filled && r.id == frame.id && r.epoch == frame.epoch && r.reduce == reduce",
            "if (r.filled && r.epoch != frame.epoch) r.filled = false;",
            "r.epoch != middle.epoch || !(r.reduce == middle.reduce)")
    require("durée de vie", "app/play/upscale_temporal.cpp",
            "if (auto found = window.find(source, spec.reduce)) return *found;",
            "temporal_.features[chosen[slot - kFrames]]->tensor();",
            "use_lane(gpu::Lane::Upscale);",
            "for (const std::size_t index : temporal_.fresh)",
            "setup_.backend->enqueue(*setup_.temporal_encoder, encode_in, encode_out)",
            "if (ok) ok = setup_.backend->enqueue(*setup_.temporal_fix, inputs, outputs);",
            "if (!ok) { window.clear();")
    return {
        "variante": "separe" if candidate is not None else "stock",
        "pyramide": {"producteur": "encodeur par image fraîche",
                     "lecteurs": {"X0": 8, "glue": [4, 2], "confiance": 2},
                     "appel_essai": "qualification native seulement"},
        "reemploi": "déjà partagé",
        "inventaire": calls,
        "preuves": evidence,
    }


def counterexample():
    # Une impulsion à (x=6,y=6) dans un plan 16×16 ; résultat au point L2 (3,3).
    # Déplacement constant de +1 pixel réseau, donc +1/2 pixel sur L2.
    binomial = (0, 1, 4, 6, 4, 1, 0)
    weights = [Fraction(a + b, 32) for a, b in zip(binomial, binomial[1:])]

    def down(x, dx=0):
        return sum(wy * wx for ry, wy in enumerate(weights) for rx, wx in enumerate(weights)
                   if 4 + ry == 6 and 2 * x - 2 + rx + dx == 6)

    raw = down(3)
    after_warp = down(3, 1)
    warp_after = (raw + down(4)) / 2
    # Ces nombres dyadiques ont au plus 7 bits significatifs, donc sont exacts en FP16.
    return {name: int(value * 1024) for name, value in (
        ("L2_brut_sur_1024", raw), ("L2_apres_warp_sur_1024", after_warp),
        ("warp_de_L2_sur_1024", warp_after),
    )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="racine src/ de la copie 11.5")
    parser.add_argument("--candidate", type=Path, default=CANDIDATE, help="tfix_blend_kernels.cu séparé")
    args = parser.parse_args()
    try:
        result = {"variantes": [audit(args.source), audit(args.source, args.candidate)],
                  "contre_exemple": counterexample()}
    except (OSError, Divergence) as exc:
        parser.exit(1, f"Réaudit nécessaire : {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
