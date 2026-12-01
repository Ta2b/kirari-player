"""Décode uniquement le diagnostic privé KR425, jamais une table de présélection."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct


SHAPE_FIELDS = (
    "piece", "layer", "kind", "sums", "cin_raw", "cout_raw", "cin_padded", "cout_padded",
    "ih", "iw", "oh", "ow", "in_ld", "out_ld", "phases", "residual", "activation",
)
CONFIG_FIELDS = (
    "kc", "ct", "rows", "ksplit", "ahead", "bands", "compact_encoder", "resident_residual",
)
HEX = re.compile("[0-9a-f]+")


def integers(value, fields):
    parts = value.split(",")
    if len(parts) != len(fields):
        raise ValueError("nombre de champs de forme invalide")
    return dict(zip(fields, map(int, parts), strict=True))


def decode(raw):
    runs = []
    run = layer = pick = None
    for line_no, raw_line in enumerate(raw.split(b"\n"), 1):
        if not raw_line.startswith(b"KR425\t"):
            continue
        try:
            tag, *fields = raw_line.rstrip(b"\r").decode("ascii").split("\t")[1:]
            if tag == "begin" and run is None:
                encoded, sms, cuda, trt, build, width, height, shards = fields
                if not HEX.fullmatch(encoded):
                    raise ValueError("identité non hexadécimale")
                identity = bytes.fromhex(encoded)
                digests = [] if shards == "-" else shards.split(",")
                if any(len(h) != 64 or not HEX.fullmatch(h) for h in digests) or len(digests) > 6:
                    raise ValueError("empreintes des morceaux invalides")
                run = {
                    "verdict_identity": identity.decode("utf-8"),
                    "verdict_identity_sha256": hashlib.sha256(identity).hexdigest(),
                    "sm_count": int(sms), "cuda_runtime": int(cuda), "tensorrt_runtime": int(trt),
                    "tensorrt_headers_build": int(build), "model_width": int(width), "model_height": int(height),
                    "piece_sha256": digests, "layers": [],
                }
            elif tag == "layer" and run is not None and layer is None:
                (values,) = fields
                layer = {"shape": integers(values, SHAPE_FIELDS), "candidates": [], "winner": None}
            elif tag == "cand" and layer is not None and pick is None:
                values, status, score, differs = fields
                if len(score) != 8 or not HEX.fullmatch(score):
                    raise ValueError("score FP32 invalide")
                if status in ("eligible", "parity_refused"):
                    ms = struct.unpack(">f", bytes.fromhex(score))[0]
                    if not math.isfinite(ms) or ms < 0 or differs not in ("0", "1"):
                        raise ValueError("chronomètre ou parité invalide")
                    if status == "parity_refused" and differs != "1":
                        raise ValueError("refus de parité sans écart")
                    raw_differs = differs == "1"
                elif status in ("unavailable", "timing_error") and score == "00000000" and differs == "-1":
                    ms, raw_differs = None, None
                else:
                    raise ValueError("candidat sans statut valide")
                layer["candidates"].append({
                    "config": integers(values, CONFIG_FIELDS), "status": status, "score_ms": ms,
                    "differs": raw_differs,
                })
            elif tag == "pick" and layer is not None and pick is None:
                (values,) = fields
                pick = integers(values, CONFIG_FIELDS)
            elif tag == "end-layer" and layer is not None:
                (status,) = fields
                if status in ("selected", "upload_error"):
                    eligible = [(i, c) for i, c in enumerate(layer["candidates"]) if c["status"] == "eligible"]
                    best = min(eligible, key=lambda item: item[1]["score_ms"], default=None)
                    if best is None or best[1]["config"] != pick:
                        raise ValueError("forme retenue sans score gagnant admissible pour cette configuration")
                    layer["winner"] = best[0]
                elif status != "overflow" and not (status == "aborted" and pick is None):
                    raise ValueError("statut de couche invalide")
                layer["status"] = status
                run["layers"].append(layer)
                layer = pick = None
            elif tag == "end" and run is not None and layer is None:
                (status,) = fields
                if status not in ("trial_ok", "trial_error"):
                    raise ValueError("statut d'essai invalide")
                run["status"] = status
                runs.append(run)
                run = None
            else:
                raise ValueError("enregistrement inattendu")
        except ValueError as error:
            raise ValueError(f"ligne {line_no}: {error}") from error
    if run is not None or not runs:
        raise ValueError("trace KR425 absente ou incomplète")
    return {
        "schema": "kirari-rife425-tile-diagnostic/v1",
        "journal_sha256": hashlib.sha256(raw).hexdigest(),
        "score": "min_des_3_moyennes_de_3_lancements_apres_chauffe_ms",
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(decode(args.log.read_bytes()), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
