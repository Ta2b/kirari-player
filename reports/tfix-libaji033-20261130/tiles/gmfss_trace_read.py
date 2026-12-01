#!/usr/bin/env python3
"""Décode un stderr de la sonde KT1. N'émet aucune table de présélection."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

SHAPE = "piece kind ih iw oh ow cin cout in_ld out_ld skip_ld phases activation blocked8 skip from to in_slope band_ih band_oh".split()
CONFIG = "kc ct rows ksplit bands ahead compact_encoder resident_residual".split()
OUTCOMES = {"cache", "search", "single_unmeasured", "twin_unmeasured", "fixed_unmeasured",
            "error", "fixed_error", "reference_error", "no_reference"}
STATUSES = {"ok", "parity", "unavailable", "cuda_error", "unmeasured"}


def decode(raw):
    runs = {}
    slots = {}
    for n, row in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        if not row.startswith("KT1\t"):
            continue
        try:
            _, event, run_id, *fields = row.split("\t")
            run = int(run_id)
            if event == "identity":
                digest, sms, identity = fields
                if run in runs or hashlib.sha256(identity.encode()).hexdigest() != digest:
                    raise ValueError("identité dupliquée ou digest invalide")
                runs[run] = {"run": run, "identity": identity, "identity_sha256": digest,
                             "sms": int(sms), "shapes": []}
                continue
            if run not in runs:
                raise ValueError("événement sans identité")
            network, layer, *rest = fields
            if network not in ("FeatureNet", "MetricNet", "GridNet"):
                raise ValueError("réseau inconnu")
            local, sums, *rest = rest if event == "shape" else [None, *rest]
            key = run, network, int(layer), int(sums)
            if key[3] not in (0, 1, 2):
                raise ValueError("sommes inconnues")
            slot = slots.setdefault(key, {"network": network, "layer": int(layer), "sums": int(sums),
                                          "candidates": []})
            if event == "shape":
                outcome, count, origin, *dimensions = rest
                if outcome not in OUTCOMES or len(dimensions) != len(SHAPE) or "outcome" in slot:
                    raise ValueError("géométrie tronquée ou dupliquée")
                shape = {k: (float(v) if k == "in_slope" else int(v)) for k, v in zip(SHAPE, dimensions)}
                slot.update(local=int(local), outcome=outcome, enumerated=int(count), twin_of=int(origin),
                            geometry=shape)
            elif event == "candidate":
                source, status, reference, selected, differs, *values = rest
                if source not in ("cache", "search", "single") or status not in STATUSES or len(values) != len(CONFIG) + 4:
                    raise ValueError("candidat tronqué")
                config = dict(zip(CONFIG, map(int, values[:len(CONFIG)])))
                timed, *samples = values[len(CONFIG):]
                numeric = list(map(float, samples))
                if any(flag not in ("0", "1") for flag in (reference, selected, differs, timed)):
                    raise ValueError("indicateur invalide")
                if timed == "1" and any(not math.isfinite(x) or x < 0 for x in numeric):
                    raise ValueError("temps non fini ou négatif")
                if (timed == "1") != (status in ("ok", "parity")):
                    raise ValueError("état de chronométrage incohérent")
                samples = numeric if timed == "1" else []
                slot["candidates"].append({
                    "source": source, "status": status, "reference": reference == "1",
                    "selected_by_tuner": selected == "1", "differs": differs == "1", "config": config,
                    "post_warmup_ms_per_launch": samples, "min_ms": min(samples) if samples else None,
                    "p50_ms": statistics.median(samples) if samples else None,
                })
            else:
                raise ValueError("événement inconnu")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"ligne {n} : {exc}") from exc
    if not slots:
        raise ValueError("aucune forme instrumentée (route directe, ouverture non 1080p ou identité absente ?)")
    for (run, *_), slot in sorted(slots.items()):
        if "outcome" not in slot:
            raise ValueError(f"forme incomplète : {run}/{slot['network']}/{slot['layer']}/{slot['sums']}")
        candidates = slot["candidates"]
        if slot["outcome"] == "search" and sum(c["source"] == "search" for c in candidates) != slot["enumerated"]:
            raise ValueError("recherche déclarée complète mais candidats manquants")
        selected = sum(c["selected_by_tuner"] for c in candidates)
        if selected != int(slot["outcome"] in ("search", "cache", "single_unmeasured")):
            raise ValueError("nombre de candidats retenus incompatible avec le résultat")
        runs[run]["shapes"].append(slot)
    return {"format": "kirari-gmfss-ordinary-opening-diagnostic/v1", "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "timing": "CUDA graph: 3 launches per replay; 1 warmup + 3 measured replays; ms divided by 3",
            "selection_statistic": "min", "p50_scope": "median of 3 per-replay means, not individual launches",
            "runs": list(runs.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stderr", type=Path)
    args = parser.parse_args()
    try:
        with args.stderr.open("rb") as source:
            raw = source.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("journal > 8 Mio ; utiliser une seule ouverture")
        json.dump(decode(raw), sys.stdout, ensure_ascii=False, allow_nan=False, indent=2)
        sys.stdout.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
