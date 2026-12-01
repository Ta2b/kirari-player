"""Contrôle CPU du plan strict précis déjà qualifié et de ses preuves ; aucun appel CUDA."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import seeded as s

PLAN = "17d405f5e76b44230be004cf35e8d0a61c11d4f3ed356d849ec391fe6ef4104d"
PROOFS = {
    "seed-exact-proof.json": "78874e6cb51d4c495a1ec51aab6081ad7cd69d39efd467fa6d48f5d530fd17ab",
    "build-proof.json": "0f9ca3990e128b4fc9befc8509c118d66929d82dd7bcd738937ea2ae64b6461d",
    "numerical-proof.json": "a2b56fd43c28e3f1da3ffff7ef24d8f47a6933e094ba4dae572cde0b20579170",
}
ABBA = "984c441f6b292e885fab9fe6055da21298ee5d4b42000e9f15f18d7c97d7f2d2"
C = "d8745ca96ea1575c1dec5d500aae577cbbbbbfe79cc8346dfa8fb1d84d8732b0"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "model", "work", "abba", "negative"):
        p.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    args = p.parse_args()
    q = s.q
    s.verify_reference(SimpleNamespace(trtexec=args.runtime / "trtexec",
                                       runtime_dir=args.runtime, builder_sha=s.BUILDER_SHA,
                                       model=args.model))
    for filename, digest in PROOFS.items():
        q.verify(args.work / filename, digest)
    build = q.read_json(args.work / "build-proof.json")
    numerical = q.read_json(args.work / "numerical-proof.json")
    exact = q.read_json(args.work / "seed-exact-proof.json")
    plan = args.work / "candidate.engine"
    q.verify(plan, PLAN)
    q.require(0 < plan.stat().st_size <= 24_000_000 and build["plan_bytes"] == plan.stat().st_size,
              "taille du plan incompatible")
    q.require(build["plan_sha256"] == numerical["plan_sha256"] == exact["plan_sha256"] == PLAN and
              exact["seed_sha256"] == s.SEED_SHA and exact["all_eligible"] and exact["exact_B_outputs"] and
              exact["runtime_inspector"] == s.RUNTIME_REPORT and exact["outputs"] == s.OUTPUTS and
              numerical["all_eligible"] and {case["name"]: case["output_sha256"] for case in numerical["cases"]
                                             if case["eligible"]} == s.OUTPUTS, "preuves incompatibles")
    q.verify(args.work / "timing.cache", build["timing_sha256"])
    q.verify(args.work / "runtime-inspector.log", s.RUNTIME_REPORT)
    for label in ("prewarm", "serialize"):
        q.verify(args.work / f"{label}.layers.json", s.BUILDER_REPORT)
        q.require("errorOnTimingCacheMiss: Enabled" in (args.work / f"{label}.log").read_text(),
                  f"cache non strict : {label}")
    q.verify(args.abba, ABBA)
    q.require(q.read_json(args.abba)["passed"], "ABBA non valide")
    q.verify(args.negative, C)
    print(f"STRICT_B={PLAN}\nBYTES={plan.stat().st_size}\nNEGATIVE_C={C}\nABBA={ABBA}\nCPU_PROOF=OK")


if __name__ == "__main__":
    main()
