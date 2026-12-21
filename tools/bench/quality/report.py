"""Outputs of the quality bench: table, Markdown report, and thresholds (thresholds.json).

A threshold is a gate: lowest allowed fidelity PSNR, highest allowed worst fidelity difference (8-bit codes),
lowest allowed mean truth PSNR. Thresholds only hold for the configuration they name.

What the gates judge: they are relative, written from one measurement plus a margin (write_gates), on the
configuration of thresholds.json (synthetic 1280x720 scenes, not the anime clips of tools/bench/clips.toml).
They catch a regression of SPAN, ArtCNN and DistilDRBA, whose worst difference to FP32 stays within two codes.
RIFE 4.25 and 4.22 lite are NOT judged on their worst difference: their FP16 graphs already differ from FP32 by
tens of codes on these scenes, so their gate (52.29 and 32.08 codes in thresholds.json) lets through any
regression below that. Judging them needs absolute gates set on the reference clips (quality.sh on the
extracts of clips.toml), which no measurement has set yet.
"""
import json
import os

# Margins write_gates takes on the day's measurement: another processor rounds differently.
MARGIN_FIDELITY_DB = 1.0
MARGIN_TRUTH_DB = 0.3
MARGIN_CODES = 1.25


def _rows(report):
    for r in report["networks"]:
        yield (r["model"], r["fidelity_psnr"], r["fidelity_psnr_worst"], r["fidelity_gap_worst"],
               r["fidelity_gap_p999"], r["fidelity_itp_p999"], r["truth_psnr"], r["truth_psnr_fp32"],
               r["truth_ssim"], r["ms"])


HEAD = ("network", "fidelity dB", "worst dB", "worst diff", "diff p99.9", "ΔE_ITP p99.9", "truth dB",
        "truth FP32 dB", "SSIM", "ms (CPU)")


def _short(name):
    return name.replace("2x_AnimeJaNai_HD_", "").replace("_unshuffle_fp16", "").replace(".onnx", "")


def _config(report):
    c = report["config"]
    return (f"interpolation {c['size']}, {c['scenes']} "
            f"{'windows of the video' if c['source'] == 'video' else 'synthetic scenes'}; "
            f"upscaling 960x540 to 1920x1080, {c['shots']} shots")


def table(report):
    lines = [_config(report), f"{HEAD[0]:34s}" + "".join(f"{h:>16s}" for h in HEAD[1:])]
    for name, *v in _rows(report):
        lines.append(f"{_short(name):34s}{v[0]:16.2f}{v[1]:16.2f}{v[2]:16.2f}{v[3]:16.2f}{v[4]:16.2f}{v[5]:16.2f}"
                     f"{v[6]:16.2f}{v[7]:16.4f}{v[8]:16.1f}")
    b = report.get("bicubic")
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
    b = report.get("bicubic")
    if b:
        lines.append(f"| bicubic ×2 (reference) | | | | | | {b['psnr']:.2f} | | {b['ssim']:.4f} | |")
    lines += ["", "## By case", "", "| network | case | fidelity dB | worst diff | truth dB | truth FP32 dB |",
              "|---|---|---:|---:|---:|---:|"]
    for r in report["networks"]:
        for c in r["case"]:
            lines.append(f"| {_short(r['model'])} | {c['case']} | {c['fidelity']['psnr']:.2f} | "
                         f"{c['fidelity']['gap_worst']:.2f} | {c['truth']['psnr']:.2f} | "
                         f"{c['truth_fp32']['psnr']:.2f} |")
    return "\n".join(lines) + "\n"


def write_gates(path, report, loosen=False):
    """The thresholds from the measurement, with their margin. A threshold of the same configuration is never
    loosened without loosen (--loosen-thresholds): rewritten from a worse measure, the bench would validate the
    day's state instead of judging it. Returns the thresholds that the measure would loosen and that were kept
    (or loosened, with loosen), as "model: key old -> new"."""
    gates = {r["model"]: {"fidelity_psnr_worst_min": round(r["fidelity_psnr_worst"] - MARGIN_FIDELITY_DB, 2),
                           "fidelity_gap_worst_max": round(r["fidelity_gap_worst"] * MARGIN_CODES + 0.5, 2),
                           "truth_psnr_min": round(r["truth_psnr"] - MARGIN_TRUTH_DB, 2)}
             for r in report["networks"]}
    old = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            kept = json.load(f)
        if kept.get("config") == report["config"]:
            old = kept.get("networks", {})
    looser = []
    for model, values in gates.items():
        for key, value in values.items():
            before = old.get(model, {}).get(key)
            if before is None:
                continue
            worse = value > before if key.endswith("_max") else value < before
            if worse:
                looser.append(f"{model}: {key} {before} -> {value}")
                if not loosen:
                    values[key] = before
    # The networks this run did not measure (--only span) keep their thresholds when the configuration is the
    # file's: rewritten from this run alone, the file lost them, and check_gates no longer judged those
    # networks. Another configuration starts a new file: the old thresholds held for the old one only.
    merged = {**old, **gates}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"config": report["config"], "networks": merged}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return looser


def check_gates(path, report, no_thresholds=False):
    """The thresholds not met, in plain words. If the configuration is not the thresholds', it is a failure (a
    bench run with --video or another size must not look green without having been judged), except with
    no_thresholds (--no-thresholds), which asks to measure without applying them."""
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
    for r in report["networks"]:
        g = gates["networks"].get(r["model"])
        if g is None:
            out.append(f"{r['model']}: no threshold in {path}; --write-thresholds sets it from this measure")
            continue
        if r["fidelity_psnr_worst"] < g["fidelity_psnr_worst_min"]:
            out.append(f"{r['model']}: fidelity {r['fidelity_psnr_worst']:.2f} dB at worst, under the threshold "
                       f"{g['fidelity_psnr_worst_min']}")
        if r["fidelity_gap_worst"] > g["fidelity_gap_worst_max"]:
            out.append(f"{r['model']}: worst difference to FP32 {r['fidelity_gap_worst']:.2f} codes, above the "
                       f"threshold {g['fidelity_gap_worst_max']}")
        if r["truth_psnr"] < g["truth_psnr_min"]:
            out.append(f"{r['model']}: {r['truth_psnr']:.2f} dB against the real frame, under the threshold "
                       f"{g['truth_psnr_min']}")
    return out
