"""Évalue un instantané documenté, sans interroger ni autoriser le GPU."""

import argparse
import json
from pathlib import Path


def assess(snapshot, full):
    margin = 1536 if full else 1024  # Mio libres : gardes de lancement, pas des mesures de gain.
    reasons = []
    if snapshot.get("sm") != "8.9":
        reasons.append("carte Ada SM89 unique non confirmée")
    if snapshot.get("compute_query_ok") is not True:
        reasons.append("liste compute du pilote absente ou incomplète")
    if snapshot.get("operator_no_video") is not True:
        reasons.append("absence de vidéo ou d'autre charge non attestée par l'opérateur")

    contexts = snapshot.get("contexts")
    if not isinstance(contexts, list):
        reasons.append("inventaire des contextes compute absent")
        contexts = []
    seen = set()
    for row in contexts:
        if not isinstance(row, dict):
            reasons.append("ligne de contexte invalide")
            continue
        pid = row.get("pid")
        if type(pid) is not int or pid <= 0 or pid in seen:
            reasons.append("PID invalide ou dupliqué dans l'inventaire")
            continue
        seen.add(pid)
        path = row.get("expected_exe")
        if (row.get("pmon_type") != "C+G" or not isinstance(path, str) or not Path(path).is_absolute()
                or row.get("observed_exe") != path):
            reasons.append(f"PID {pid} : type mixte et identité bureau exacte non confirmés")
        matches = row.get("maps_matches")
        if type(matches) is not int or matches != 0:
            reasons.append(f"PID {pid} : maps illisibles ou bibliothèques CUDA/vidéo mappées")

    samples = snapshot.get("samples")
    if not isinstance(samples, list) or len(samples) < 3 or not all(isinstance(x, dict) for x in samples):
        reasons.append("au moins trois échantillons vidéo/VRAM chiffrés sont requis")
    else:
        for index, sample in enumerate(samples, 1):
            for engine in ("nvenc", "nvdec"):
                value = sample.get(engine)
                if type(value) is not int or value != 0:
                    reasons.append(f"échantillon {index} : {engine} actif ou non chiffré")
            value = sample.get("free_mib")
            if type(value) is not int or value < margin:
                reasons.append(f"échantillon {index} : VRAM libre inconnue ou sous {margin} Mio")

    return {"eligible_snapshot": not reasons, "authorizes_gpu": False,
            "required_free_mib": margin, "reasons": reasons}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("--full", action="store_true", help="vérifier la marge du 1080p")
    args = cli.parse_args()
    try:
        snapshot = json.loads(args.snapshot.read_text())
        if not isinstance(snapshot, dict):
            raise ValueError("l'instantané n'est pas un objet JSON")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
    result = assess(snapshot, args.full)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["eligible_snapshot"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
