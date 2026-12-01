"""Contrôle du tuilage C1/C2 coopératif et rejeu CPU sur les témoins archivés."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "span-native-coop"))
from check_cpu import verify_tensor_coverage


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_slots(groups):
    # Une adresse pleine de A est lue, au plus, par quatre sous-groupes sur
    # chacune des trois prises. Chaque lecture repère le même x, le même ci
    # et la même composante Winograd qu'avant le partage.
    span_a, slot = 18 * 64, 4 * 16 * 16
    touched_a = set()
    for point in range(4):
        for dx in range(3):
            for chunk in range(4):
                first = point * span_a + dx * 64 + chunk * 16
                for m in range(16):
                    for k in range(16):
                        address = first + m * 64 + k
                        xyz = ((address % span_a) // 64 - 1, address % 64, address // span_a)
                        require(xyz == (m + dx - 1, chunk * 16 + k, point), "fragment A mal adressé")
                        touched_a.add(address)
    require(touched_a == set(range(4 * span_a)), "A incomplet ou hors limites")
    slots_b = set()
    slots_c = set()
    for subgroup in range(groups):
        for point in range(4):
            first = subgroup * slot + point * 256
            for n in range(16):
                for i in range(16):
                    index_b = first + n * 16 + i
                    require(((index_b % slot) // 256, index_b % 16, (index_b // slot) * 16 +
                             (index_b % 256) // 16) == (point, i, subgroup * 16 + n), "fragment B mal adressé")
                    slots_b.add(index_b)
                    slots_c.add(first + i * 16 + n)
    require(slots_b == slots_c == set(range(groups * slot)), "B ou C incomplet ou hors limites")
    return {"a_half_words": len(touched_a), "b_half_words": len(slots_b), "c_half_words": len(slots_c)}


def verify_cases(build, fixtures, baseline, groups):
    results = []
    with tempfile.TemporaryDirectory(dir=build) as temp:
        actual = Path(temp) / "actual.f16"
        for item in baseline["cases"]:
            folder = fixtures / item["case"]
            ref = item["tiles"]["n16"]["sha256"]
            require(sha(folder / "expected.f16") == ref and sha(folder / "n16.f16") == ref,
                    f"Oracle ou témoin N16 modifié pour {item['case']}")
            require(sha(folder / "weights.u32") == item["weight_pack_sha256"], "poids modifiés")
            params = struct.unpack("<5I", (folder / "params.bin").read_bytes())
            mask = np.fromfile(folder / "mask.u32", dtype="<u4")
            coverage = verify_tensor_coverage(params, mask, groups * 16)
            subprocess.run([build / f"sg{groups}/replay_cpu", folder, actual], check=True)
            require(actual.read_bytes() == (folder / "expected.f16").read_bytes(),
                    f"Résultat différent pour {item['case']}/sg{groups}")
            results.append({"case": item["case"], "words": item["compared"], "different_words": 0,
                            "sha256": sha(actual), **coverage})
    return results


def profile_cost(plan, groups, halo):
    _, shape, *operations = plan.read_text().splitlines()
    w, h, _, _ = map(int, shape.split())
    x_groups = (w + 15) // 16
    z_groups = 4 // groups
    local = 32 * groups
    transforms = groups_shifts = stem_reads = 0
    dispatches = 0
    for operation in operations:
        _, kind, _, begin, end, *_ = operation.split()
        if kind not in {"c1_relu", "c2_relu"}:
            continue
        dispatches += 1
        for y in range(int(begin) & ~1, int(end), 2):
            groups_shifts += x_groups * z_groups
            for x0 in range(0, w, 16):
                xs = ([x0 + pixel - 1 for pixel in range(18)] if halo else
                      [x0 + pixel + dx - 1 for dx in range(3) for pixel in range(16)])
                transforms += len(xs) * z_groups * 64
                stem_reads += (sum(0 <= x < w for x in xs) * sum(0 <= yy < h for yy in range(y - 1, y + 3))
                               * z_groups * 64)
    require(dispatches == 80, "recette C1/C2 différente")
    return {"c1_c2_dispatches": dispatches, "workgroups": groups_shifts, "local_invocations": local,
            "stem_transforms": transforms, "valid_stem_f16_loads": stem_reads,
            "mma_fragments": groups_shifts * groups * 48}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "fixtures", "baseline", "captured_plan"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    baseline = json.loads(p.baseline.read_text())
    scalar_cost = profile_cost(p.captured_plan, 1, False)
    result = {"source_receipt_sha256": sha(p.baseline), "plan_sha256": sha(p.captured_plan),
              "n16_baseline_profile_cost": scalar_cost, "variants": {}}
    for groups in (2, 4):
        cost = profile_cost(p.captured_plan, groups, True)
        require(cost["mma_fragments"] == scalar_cost["mma_fragments"], "MMA K16 manquantes")
        cases = verify_cases(p.build, p.fixtures, baseline, groups)
        variant = p.build / f"sg{groups}"
        result["variants"][f"sg{groups}"] = {
            "shader_sha256": sha(variant / "vertical-relu.spv"),
            "index_slots": verify_slots(groups), "case_count": len(cases), "words": sum(c["words"] for c in cases),
            "different_words": 0, "cases": cases, "captured_profile_cost": cost}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
