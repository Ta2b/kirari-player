"""Génère la copie de banc ; le fichier du lecteur n'est jamais modifié."""
import argparse
import hashlib
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True)
    args = p.parse_args()
    sha = subprocess.check_output(["git", "-C", str(args.tree), "rev-parse", "HEAD"], text=True).strip()
    base = "45865593"
    # La suite GMFSS peut avancer pendant ce banc ; refuser tout écart du backend CUDA.
    if subprocess.check_output(["git", "-C", str(args.tree), "diff", base, "--", "src/gpu/cuda/backend"]):
        raise SystemExit(f"Backend CUDA divergent de {base}: {sha}")
    source = args.tree / "src/gpu/cuda/backend/rife_native_glue.cu"
    original = source.read_bytes()
    committed = subprocess.check_output(["git", "-C", str(args.tree), "show", f"{base}:src/gpu/cuda/backend/rife_native_glue.cu"])
    if original != committed:
        raise RuntimeError("Source CUDA modifiée dans l'arbre")
    old = b"static_assert(!CrdRelay || FixedD1);"
    new = b"static_assert(!CrdRelay || D == 1);  // bench: CRD relay with dynamic shape"
    if original.count(old) != 1:
        raise RuntimeError("Contrat du gabarit changé")
    changed = original.replace(old, new)
    assert changed.replace(new, old) == original
    dest = Path(__file__).resolve().with_name("rife_native_glue_crd.cu")
    dest.write_bytes(changed)
    for label, data in (("source", original), ("copie", changed)):
        print(f"{label} sha256 {hashlib.sha256(data).hexdigest()}")
    print(f"backend base {base}, tree HEAD {sha}")


if __name__ == "__main__":
    main()
