#!/usr/bin/env python3
"""Associe les horodatages Vulkan au signal de chaque soumission observée."""

import argparse
import json
import math
from pathlib import Path
import statistics


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def phases(count, span, native_count):
    if count == 1:
        return ["rife_warp_cache"]
    if native_count:
        require(count == 2, "le passage SPAN Slang doit avoir deux soumissions NCNN")
        return ["rife", "warp"]
    if span and count - 2 in (6, 18):
        bands = (count - 2) // 2
        return ["rife", *(f"span_a_{i + 1}" for i in range(bands)),
                *(f"span_b_{i + 1}" for i in range(bands)), "warp"]
    if span and count - 2 in (3, 9):
        return ["rife", *(f"span_update_{i + 1}" for i in range(count - 2)), "warp"]
    return [f"ncnn_{i + 1}" for i in range(count)]


def distributions(rows, key, read_value):
    values_by_name = {}
    for row in rows:
        values_by_name.setdefault(row[key], []).append(read_value(row))
    stats = {}
    for name, values in values_by_name.items():
        ordered = sorted(values)
        stats[name] = {"samples": len(values), "min_us": ordered[0], "p50_us": statistics.median(values),
                       "p95_us": ordered[math.ceil(0.95 * len(values)) - 1], "max_us": ordered[-1]}
    return stats


def blocks_for_submit(raw, blocks):
    require(len(blocks) == raw.get("planned_blocks", 0), f"blocs manquants pour le signal {raw['signal']}")
    expected_groups = 0
    expected_tick = raw["first_tick"]
    for block in blocks:
        require(block["first_groups"] == expected_groups and block["first_tick"] == expected_tick,
                f"frontières de blocs discontinues pour le signal {raw['signal']}")
        require(expected_groups < block["last_groups"] <= raw["groups"],
                f"frontière de bloc hors soumission {raw['signal']}")
        expected_groups = block["last_groups"]
        expected_tick = block["last_tick"]
    return blocks


def read(path, warp_groups, require_blocks=False):
    samples, blocks, frames, warnings = {}, {}, [], []
    clock = None
    for line in path.read_text().splitlines():
        if line.startswith("vk-phase timing_ready=1 "):
            require(clock is None, "plusieurs périphériques dans le même journal")
            row = fields(line)
            clock = int(row["bits"]), float(row["ns_per_tick"])
        elif line.startswith("vk-phase signal="):
            raw = fields(line)
            row = {key: (float(value) if key.endswith("_us") else int(value)) for key, value in raw.items()}
            signal = row["signal"]
            require(signal not in samples, f"signal non unique {signal}")
            samples[signal] = row
        elif line.startswith("vk-phase warning="):
            warnings.append(line)
        elif line.startswith("vk-phase-block signal="):
            raw = fields(line)
            row = {key: (value if key == "name" else float(value) if key == "gpu_us" else int(value))
                   for key, value in raw.items()}
            blocks.setdefault(row["signal"], []).append(row)
        elif " render_value=" in line and " explicit_submits=" in line:
            row = fields(line)
            frames.append((line.split()[0], row))
    require(clock is not None and frames and samples, "journal incomplet")
    require(not warnings, f"mesures manquantes : {warnings[0] if warnings else ''}")
    bits, period = clock
    modulus = 1 << bits
    rows, block_rows = [], []
    used = set()
    for label, frame in frames:
        end = int(frame["render_value"])
        count = int(frame["explicit_submits"])
        native = int(frame.get("span_slang_submits", 0))
        groups = [int(g) for g in frame["dispatch_groups"].split(",") if g]
        signals = [end - count - native + 1, end] if native else list(range(end - count + 1, end + 1))
        require(len(groups) == count == len(signals), f"découpage de soumissions incohérent pour {label}")
        require(all(signal in samples and signal not in used for signal in signals),
                f"horodatage absent ou en double pour {label}")
        used.update(signals)
        names = phases(count, frame.get("span_balanced") == "1", native)
        for signal, expected_groups, name in zip(signals, groups, names, strict=True):
            raw = samples[signal]
            require(raw["groups"] == expected_groups, f"groupes différents pour {label} signal {signal}")
            is_warp = name == "rife_warp_cache" and raw["last_groups"] == warp_groups and raw["tail_us"] >= 0
            row = {**raw, "frame": label, "phase": name}
            if is_warp:
                row["rife_prefix_us"] = raw["prefix_us"]
                row["warp_tail_us"] = raw["tail_us"]
            submit_blocks = blocks_for_submit(raw, blocks.pop(signal, []))
            if require_blocks and name in ("rife", "rife_warp_cache"):
                require(submit_blocks, f"plan de blocs RIFE absent pour {label}")
            block_rows.extend({**block, "frame": label, "submit_phase": name} for block in submit_blocks)
            rows.append(row)
        if native:
            previous, following = samples[signals[0]], samples[signals[1]]
            ticks = (following["first_tick"] - previous["last_tick"]) % modulus
            rows.append({"frame": label, "phase": "span_slang_envelope", "native_submits": native,
                         "envelope_us": ticks * period / 1000})
    require(used == set(samples) and not blocks, "soumissions horodatées sans reçu de rejeu")
    return {"timestamp_valid_bits": bits, "timestamp_period_ns": period, "samples": rows,
            "stats": distributions(rows, "phase", lambda row: row.get("gpu_us", row.get("envelope_us"))),
            "blocks": block_rows, "block_stats": distributions(block_rows, "name", lambda row: row["gpu_us"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--warp-groups", type=int, default=32400)
    parser.add_argument("--require-blocks", action="store_true")
    args = parser.parse_args()
    print(json.dumps(read(args.log, args.warp_groups, args.require_blocks), ensure_ascii=False,
                     indent=2, allow_nan=False))
