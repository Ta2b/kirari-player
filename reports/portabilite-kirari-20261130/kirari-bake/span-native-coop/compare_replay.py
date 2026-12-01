#!/usr/bin/env python3
"""Compare deux sorties SPAN NCHW FP16 du même profil."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "span-native-graph"))
from check_gpu import compare, read, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["small", "captured"])
    parser.add_argument("variant", type=Path)
    parser.add_argument("scalar", type=Path)
    parser.add_argument("--require-exact", action="store_true")
    args = parser.parse_args()
    words = 3 * 2160 * 3840 if args.profile == "captured" else 3 * 4 * 9 * 4 * 257
    variant = read(args.variant, "<f2", words)
    scalar = read(args.scalar, "<f2", words)
    result = compare(variant, scalar)
    result["different_fp16_words"] = int(np.count_nonzero(variant.view("<u2") != scalar.view("<u2")))
    result["variant_sha256"] = sha(args.variant)
    result["reference_sha256"] = sha(args.scalar)
    print(json.dumps(result, indent=2))
    if args.require_exact and result["different_fp16_words"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
