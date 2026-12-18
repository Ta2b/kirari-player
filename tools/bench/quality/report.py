"""Outputs of the quality bench: table, Markdown report, and thresholds (thresholds.json).

A threshold is a gate: lowest allowed fidelity PSNR, highest allowed worst fidelity difference (8-bit codes),
lowest allowed mean truth PSNR. Thresholds only hold for the configuration they name.
"""
import json
import os

# Margins write_gates takes on the day's measurement: another processor rounds differently.
MARGIN_FIDELITY_DB = 1.0
MARGIN_TRUTH_DB = 0.3
MARGIN_CODES = 1.25


def _rows(report):
    for r in report["reseaux"]:
        yield (r["modele"], r["fidelite_psnr"], r["fidelite_psnr_pire"], r["fidelite_ecart_pire"],
               r["fidelite_ecart_p999"], r["fidelite_itp_p999"], r["verite_psnr"], r["verite_psnr_fp32"],
               r["verite_ssim"], r["ms"])


HEAD = ("network", "fidelity dB", "worst dB", "worst diff", "diff p99.9", "ΔE_ITP p99.9", "truth dB",
        "truth FP32 dB", "SSIM", "ms (CPU)")


def _short(name):
    return name.replace("2x_AnimeJaNai_HD_", "").replace("_unshuffle_fp16", "").replace(".onnx", "")


def _config(report):
    c = report["config"]
    return (f"interpolation {c['taille']}, {c['scenes']} "
            f"{'windows of the video' if c['source'] == 'video' else 'synthetic scenes'}; "
            f"upscaling 960x540 to 1920x1080, {c['plans']} shots")


def table(report):
    lines = [_config(report), f"{HEAD[0]:34s}" + "".join(f"{h:>16s}" for h in HEAD[1:])]
    for name, *v in _rows(report):
        lines.append(f"{_short(name):34s}{v[0]:16.2f}{v[1]:16.2f}{v[2]:16.2f}{v[3]:16.2f}{v[4]:16.2f}{v[5]:16.2f}"
                     f"{v[6]:16.2f}{v[7]:16.4f}{v[8]:16.1f}")
    b = report.get("bicubique")
    if b:
        lines.append(f"{'bicubic ×2 (reference)':34s}{'':80s}{b['psnr']:16.2f}{'':16s}{b['ssim']:16.4f}")
    return "\n".join(lines)


def markdown(report):
    lines = ["# Quality bench", "", _config(report) + ".", "",
             "Fidelity: the shipped graph against its FP32 reference. Truth: against the real frame. Differences in "
             "8-bit codes. The times are ONNX Runtime's on the CPU: they do not stand for the player's.", "",
             "| " + " | ".join(HEAD) + " |", "|---|" + "---:|" * (len(HEAD) - 1)]
    for name, *v in _rows(report):
        lines.append(f"| {_short(name)} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} | {v[4]:.2f} | "
                     f"{v[5]:.2f} | {v[6]:.2f} | {v[7]:.4f} | {v[8]:.0f} |")
    b = report.get("bicubique")
    if b:
        lines.append(f"| bicubic ×2 (reference) | | | | | | {b['psnr']:.2f} | | {b['ssim']:.4f} | |")
    lines += ["", "## By case", "", "| network | case | fidelity dB | worst diff | truth dB | truth FP32 dB |",
              "|---|---|---:|---:|---:|---:|"]
    for r in report["reseaux"]:
        for c in r["cas"]:
            lines.append(f"| {_short(r['modele'])} | {c['cas']} | {c['fidelite']['psnr']:.2f} | "
                         f"{c['fidelite']['ecart_pire']:.2f} | {c['verite']['psnr']:.2f} | "
                         f"{c['verite_fp32']['psnr']:.2f} |")
    return "\n".join(lines) + "\n"


def write_gates(path, report):
    gates = {r["modele"]: {"fidelite_psnr_pire_min": round(r["fidelite_psnr_pire"] - MARGIN_FIDELITY_DB, 2),
                           "fidelite_ecart_pire_max": round(r["fidelite_ecart_pire"] * MARGIN_CODES + 0.5, 2),
                           "verite_psnr_min": round(r["verite_psnr"] - MARGIN_TRUTH_DB, 2)}
             for r in report["reseaux"]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"config": report["config"], "reseaux": gates}, f, ensure_ascii=False, indent=1)
        f.write("\n")


def check_gates(path, report, no_thresholds=False):
    """The thresholds not met, in plain words. If the configuration is not the thresholds', it is a failure (a
    bench run with --video or another size must not look green without having been judged), except with
    sans_seuils (--no-thresholds), which asks to measure without applying them."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        gates = json.load(f)
    if gates["config"] != report["config"]:
        if no_thresholds:
            print("thresholds not applied (--no-thresholds): the configuration is not the one of", path)
            return []
        return [f"thresholds not applied: the configuration is not the one of {path}; --no-thresholds measures without "
                "applying them, --write-thresholds redoes them for this configuration"]
    out = []
    for r in report["reseaux"]:
        g = gates["reseaux"].get(r["modele"])
        if g is None:
            continue
        if r["fidelite_psnr_pire"] < g["fidelite_psnr_pire_min"]:
            out.append(f"{r['modele']}: fidelity {r['fidelite_psnr_pire']:.2f} dB at worst, under the threshold "
                       f"{g['fidelite_psnr_pire_min']}")
        if r["fidelite_ecart_pire"] > g["fidelite_ecart_pire_max"]:
            out.append(f"{r['modele']}: worst difference to FP32 {r['fidelite_ecart_pire']:.2f} codes, above the "
                       f"threshold {g['fidelite_ecart_pire_max']}")
        if r["verite_psnr"] < g["verite_psnr_min"]:
            out.append(f"{r['modele']}: {r['verite_psnr']:.2f} dB against the real frame, under the threshold "
                       f"{g['verite_psnr_min']}")
    return out
