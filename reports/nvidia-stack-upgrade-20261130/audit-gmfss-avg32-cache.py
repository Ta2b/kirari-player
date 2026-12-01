#!/usr/bin/env python3
"""Constate une permutation b63 des octets archivés, sans lire/écrire le cache comme une API."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unittest


# Découpage empirique du cas GMFSS b63, pas une spécification TensorRT.
PREFIX = 116
RECORD = 104
COUNT = 2040


def audit_bytes(a, b, prefix, record, count):
    end = prefix + record * count
    if min(len(a), len(b)) < end:
        raise ValueError("Données trop courtes pour le périmètre d'observation")
    left, right = ([s[i:i+record] for i in range(prefix, end, record)] for s in (a, b))
    la, lb = Counter(left), Counter(right)
    header_equal = a[:prefix] == b[:prefix]
    tail_equal = a[end:] == b[end:]
    bytes_equal = a == b
    return {"header_bytes": prefix, "record_bytes": record, "record_count": count,
            "tail_bytes_before": len(a) - end, "tail_bytes_after": len(b) - end,
            "header_equal": header_equal, "tail_equal": tail_equal, "file_bytes_equal": bytes_equal,
            "records_matching_including_multiplicity": sum((la & lb).values()),
            "records_in_same_position": sum(x == y for x, y in zip(left, right, strict=True)),
            "changed_bytes_at_same_offsets": sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b)),
            "only_record_permutation": not bytes_equal and header_equal and tail_equal and la == lb}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit_run(directory):
    sha_proof = (directory / "caches.sha256").read_text().splitlines()
    files = [directory / "timing-before-final.cache", directory / "timing.cache"]
    sha_by_name = {Path(path).name: hexdigest for hexdigest, path in (line.split(maxsplit=1) for line in sha_proof)}
    a, b = (p.read_bytes() for p in files)
    for p, data in zip(files, (a, b), strict=True):
        if sha_by_name.get(p.name) != digest(data):
            raise ValueError(f"SHA différent de la preuve enregistrée : {p}")
    counts = []
    for stage in ("prewarm", "final"):
        log = (directory / f"{stage}.log").read_text(errors="replace")
        numbers = re.findall(r"Serialized (\d+) timing cache entries", log)
        if numbers != [str(COUNT)] or "TensorRT v110500] [b63]" not in log or "avgTiming: 32" not in log:
            raise ValueError(f"Périmètre b63/count/avgTiming non reconnu : {stage}")
        if stage == "final" and "errorOnTimingCacheMiss: Enabled" not in log:
            raise ValueError("Le second passage n'était pas strict")
        counts.append(int(numbers[0]))
    initial_inspector, replay_inspector = ((directory / f"{x}.layers.json").read_bytes() for x in ("prewarm", "final"))
    return {**audit_bytes(a, b, PREFIX, RECORD, COUNT), "trt_reported_entries": counts,
            "cache_before_sha256": digest(a), "cache_after_sha256": digest(b),
            "inspector_bytes_equal": initial_inspector == replay_inspector,
            "inspector_before_sha256": digest(initial_inspector), "inspector_after_sha256": digest(replay_inspector)}


class TestAudit(unittest.TestCase):
    def test_permutation_and_duplicates(self):
        a, b = b"habbbabT", b"hababbbT"
        r = audit_bytes(a, b, 1, 2, 3)
        self.assertTrue(r["only_record_permutation"])
        self.assertEqual(r["records_matching_including_multiplicity"], 3)
        self.assertFalse(audit_bytes(a, a, 1, 2, 3)["only_record_permutation"])

    def test_reject_mutation_and_truncation(self):
        a = b"habbbabT"
        for b in (b"hababbbZ", b"zababbbT", b"hbbabbbT", b"haaabbbT"):
            self.assertFalse(audit_bytes(a, b, 1, 2, 3)["only_record_permutation"])
        with self.assertRaises(ValueError):
            audit_bytes(a, b"hab", 1, 2, 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        unittest.main(argv=[__file__])
    elif args.directory:
        print(json.dumps(audit_run(args.directory), indent=2))
    else:
        parser.error("indiquer le dossier de preuve")
