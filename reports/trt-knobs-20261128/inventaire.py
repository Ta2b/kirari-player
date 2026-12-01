#!/usr/bin/env python3
"""Inventaire CPU reproductible des routes GPT du chantier. Aucun appel TRT.

Exécuter depuis la racine du dépôt : python reports/trt-knobs-20261128/inventaire.py.
Les trois niveaux de pertinence sont des hypothèses, non des faits d'activation.
"""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/chantier-nvidia"
OUT = Path(__file__).resolve().parent
HELP = BUILD / "trt-11.5-candidat/oss-tuner-help.log"
HELP113 = BUILD / "lot0-span-720p-20261128/tuner-help-enabled.log"

# Les numéros suivent l'ordre du JSON officiel de 2.23.51 (pas un tri ajouté).
# A: tester si le motif est observé; B: conditionnel/ablation; C: hors périmètre
# FP16 Ada de ce type; Q: risque qualité / contrat, expérience séparée.
# La colonne « autre » précise un motif admissible, et ne garantit pas de gain.
GROUPS = [
    ("1,40,98", "B", "B", "graphes avec identité/pow", "canonisation; valeur par défaut favorable"),
    ("2,6-8,29", "A", "A", "conv/tuilage suivant SM", "CASK6: chemin actif inconnu sans Inspector"),
    ("3", "B", "A", "conv1x1", "peu ou pas de 1x1 dans les blocs RIFE"),
    ("4", "A", "B", "deconv", "déconvolutions RIFE; CGA selon architecture"),
    ("5", "B", "A", "GEMM", "scénario CASK6 GEMM; dépend du backend"),
    ("9", "B", "B", "études électricité", "modèle de prédiction; énergie ≠ latence"),
    ("10,12,14,18,19,24,34,84,120,178,179,206,207", "A", "A", "conv/pointwise/résiduel", "fusion, frontière et choix de tactiques; vérifier couches et qualité"),
    ("11,16,48", "Q", "Q", "variantes de précision", "accumulation distincte de dtype; oracle obligatoire"),
    ("13", "C", "C", "Hopper", "backbone Hopper; application à Ada non démontrée"),
    ("15", "C", "B", "FC plusieurs sorties", "nécessite backbone FC à multi-sortie"),
    ("17,26,38,43,56,82,187,195-201,223-225,227,228", "C", "C", "Q/DQ, INT8/FP8/dynq", "hors FP16 actuel; variante de précision distincte"),
    ("20-23,53,57-59,61,64,67,108,177,181,193,202,204,213,214,219,235,237-241", "A", "A", "concat/reshape/slices/padding", "ne tester que si copies/strides ou barrières potentiels observés"),
    ("25,42,95", "B", "B", "ablation compilateur", "désactiver un lowering peut empêcher la fonctionnalité; pas une matrice initiale"),
    ("27,28", "B", "B", "conv asymétrique Xx1", "pas de preuve de ce motif dans les blocs 3x3"),
    ("30,31,33,35,36,41,52,54,63,65,76,77,83,85,91,92,99,100,102-106,109-113,116-119,121,217,218", "B", "A", "propagation, réduction et copies", "chercher KGEN/reduction/transpose identifiés dans Inspector"),
    ("32,107,123,208,210-212", "Q", "Q", "activation ou arithmétique changée", "potentiel ordre arrondi/approximation; comparer à oracle"),
    ("37,80,87,97", "C", "C", "test / select / random / gradient", "pas de chemin constaté sur inférence vidéo dense"),
    ("39,44,60,93,94,124,186,191,194,205", "B", "A", "FC/GEMM, GELU, reshape lot", "transformer de GMFlow; vérifier fusion et sorties"),
    ("45-47,222,226,229-232,234,236", "A", "A", "backend tactiques/layout", "alternative de tactiques; observer formats et latence intégrée"),
    ("49,122", "B", "B", "deconv groupée", "preuve groups >1 requise"),
    ("50,55,66,127", "C", "B", "formes dynamiques ou sequence", "formes Kirari fixes actuellement; séparer profil dynamique"),
    ("51", "Q", "Q", "entrée réellement zero-pad", "ne pas supposer que lanes externes sont zéro"),
    ("62", "B", "A", "GridSample", "surtout warp/GMFlow, pas blocs conv seuls"),
    ("68-73,182,189", "C", "B", "GroupNorm", "GMFlow documente InstanceNorm et LayerNorm; confirmer motif"),
    ("74,75,183-185", "B", "A", "InstanceNorm/LayerNorm", "GMFlow backbone et transformer documentés"),
    ("78,81", "B", "A", "KGEN/LPDDR auto", "vérifier kernel actif; -1 peut être spécifique LPDDR"),
    ("79", "C", "C", "SM110", "ciblage matériel explicite hors Ada"),
    ("86,88-90,101", "B", "A", "iota/pointwise/reduction/scatter", "motifs surtout warp/attention; inspecter"),
    ("96", "B", "A", "GELU erf", "MLP GMFlow exact via erf; ne pas désactiver sans garde"),
    ("114,115,180", "C", "B", "TopK ou argmax", "GMFlow utilise softmax pondérée et non TopK documenté"),
    ("125,138,139,159,160,188", "C", "B", "MHA ragged/GEMV/GQA/MQA", "GMFlow une tête; ne présumer ni GQA ni ragged"),
    ("126,140-142,145-147,154-157,162,165-167,174-176", "C", "A", "attention FP16", "faisabilité seulement après reconnaissance MHA et SM; masque conservé"),
    ("128,130,144,150,151,172,209", "Q", "Q", "accumulation attention", "qualité GMFlow critique; ne pas mélanger tactiques avec calcul"),
    ("131-137,143,161", "C", "C", "MHA FP8/entier", "GMFlow FP16; non qualifié FP8"),
    ("148,149,152,163,168", "C", "Q", "masque attention", "causal/inexact interdit en présélection vidéo; masque Swin non causal"),
    ("129,153,158,164,169-171,173", "C", "B", "HGMMA/warp specialized", "activation Ada non prouvée; HGMMA hors Ada"),
    ("190", "B", "B", "SiLU", "activer seulement si motif reconnu"),
    ("192", "B", "B", "contrôle global peephole", "ablation large et peu attribuable"),
    ("203", "B", "B", "suppression reset", "requiert un reset matérialisé"),
    ("215", "Q", "Q", "Slice non I/O établi", "ne jamais ignorer le contrôle I/O sans preuve du contrat"),
    ("216", "B", "A", "slice vs fusion", "évite de perdre une fusion KGEN rentable"),
    ("220", "A", "A", "multi-stream", "si dépendances inter-stream observées; pas un gain garanti"),
    ("221", "B", "A", "conv1x1/GEMM", "backbone GMFlow comporte projections conv1x1"),
    ("233", "B", "B", "coût sparse", "heuristique de construction, pas preuve de sparsité"),
]


def ids(spec):
    for e in spec.split(","):
        lo, *hi = map(int, e.split("-"))
        yield from range(lo, (hi[0] if hi else lo) + 1)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def decode_help(p):
    s = p.read_text()
    return json.JSONDecoder().raw_decode(s[s.index("{"):])[0]


def opts(s):
    return dict(re.findall(r"(-[^ =]+)=([^ ]+)", s))


def records(p):
    raw = p.read_text().lstrip()
    d = json.JSONDecoder()
    while raw:
        try:
            item, n = d.raw_decode(raw)
        except json.JSONDecodeError:
            # Un tuner en cours peut être en train d'écrire sa dernière ligne.
            if "batch2-fusion" not in str(p):
                raise
            break
        yield item
        raw = raw[n:].lstrip()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), extrasaction="raise")
        w.writeheader()
        w.writerows(rows)


def main():
    new = decode_help(HELP)
    old = decode_help(HELP113)
    assert new["tuner_version"] == "2.23.51" and len(new["tuner_options"]) == 241
    assert old["tuner_version"] == "2.21.55" and len(old["tuner_options"]) == 215
    old_opts = {r["option"]: r for r in old["tuner_options"]}
    latest = {r["option"]: r for r in new["tuner_options"]}
    assert len(latest) == 241 and not old_opts.keys() - latest.keys()
    classes = {}
    for g, conv, gm, other, reason in GROUPS:
        for n in ids(g):
            assert n not in classes, n
            classes[n] = conv, gm, other, reason
    assert set(classes) == set(range(1, 242)), (set(range(1, 242)) - set(classes))

    # Instantané de campagne : les futures expériences ne doivent pas changer
    # silencieusement les 56 lignes et le verdict de ce rapport daté.
    tags = ("lot3-drba-bloc2-tuner-20261128", "lot3-rife425-bloc1-batch2-fusion-tuner-20261128",
            "lot3-rife425-bloc3-trt115-tuner-20261128", "lot3-rife425-bloc4-trt115-tuner-20261128",
            "lot3-rife425-bloc4-tuner-20261128", "lot3-rife425-encoder-tuner-20261128",
            "lot3-tfix-bloc2-tuner-20261128", "lot0-span-tactics")
    paths = [BUILD / tag / "tuning.json" for tag in tags]
    requested, employed, varied, measured = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
    route_rows, manifests = [], []
    for p in paths:
        manifest = list(records(p))
        first, *runs = manifest
        tag = p.parent.name
        cmd = p.with_name("tuner.command.json")
        if cmd.exists():
            route = next(x.split("=", 1)[1] for x in json.loads(cmd.read_text()) if x.startswith("--tuneBuildRoutes="))
            assert route == first["tuning_expr"], tag
        manifests.append({"lot": tag, "version": first["tuner_version"], "mode": first["searching_algorithm"],
                          "routes_lues": len(runs), "expr": first["tuning_expr"], "sha256_tuning": sha(p),
                          "sha256_command": sha(cmd) if cmd.exists() else "absent"})
        for k, values in opts(first["tuning_expr"]).items():
            for v in values.strip("[]").split("|"):
                requested[k].add(f"{tag}:{v}")
        base = opts(runs[0]["build_route"]) if runs else {}
        for run in runs:
            values = opts(run["build_route"])
            changed = {k: v for k, v in values.items() if base.get(k) != v}
            for k, v in values.items():
                employed[k].add(f"{tag}:{v}")
            for k, v in changed.items():
                varied[k].add(f"{tag}:{v}")
                if run.get("gpu_time") is not None and not run.get("crash"):
                    measured[k].add(f"{tag}:{v}")
            route_rows.append({"lot": tag, "version": first["tuner_version"], "iteration": run["iter"],
                               "route": run["build_route"], "variations_sur_base": " ".join(f"{k}={v}" for k,v in changed.items()),
                               "crash": run.get("crash"), "gpu_time_tuner_ms": run.get("gpu_time"),
                               "accuracy_loss_tuner": json.dumps(run.get("accuracy_loss"), ensure_ascii=False),
                               "plan_enregistre": bool(run.get("engine_path"))})
        # Variantes tentées par l'expression, qui peuvent n'avoir aucune ligne
        # terminée (timeout): ne pas ajouter à varied/measured.

    rows = []
    for n, r in enumerate(new["tuner_options"], 1):
        k = r["option"]
        conv, gm, other, why = classes[n]
        old_default = old_opts.get(k, {}).get("default_value", "")
        rows.append({"n": n, "knob": k, "valeurs": r["allowed_values"], "defaut_11_5": r["default_value"],
                     "defaut_11_3": old_default, "nouveau_11_5": k not in old_opts,
                     "aide_versionnee": r["help"], "conv_ada_fp16": conv, "gmflow_fp16": gm,
                     "autres_motifs": other, "raison_classement": why,
                     "valeurs_demandees": ";".join(sorted(requested.get(k, set()))),
                     "affectations_lues": ";".join(sorted(employed.get(k, set()))),
                     "variantes_lues_vs_base": ";".join(sorted(varied.get(k, set()))),
                     "variantes_chronometrees_tuner": ";".join(sorted(measured.get(k, set())))})
    write_csv(OUT / "knobs.csv", rows)
    write_csv(OUT / "routes.csv", route_rows)
    write_csv(OUT / "manifestes_routes.csv", manifests)
    print("SHA 11.5:", sha(HELP), "SHA 11.3:", sha(HELP113))
    print("Knobs", len(rows), "nouveaux", len(latest.keys()-old_opts.keys()), "defauts changes",
          [(k, old_opts[k]["default_value"], latest[k]["default_value"]) for k in old_opts if old_opts[k]["default_value"] != latest[k]["default_value"]])
    print("Classes conv", Counter(r["conv_ada_fp16"] for r in rows), "GMFlow", Counter(r["gmflow_fp16"] for r in rows))
    print("Knobs explicitement affectes", len(employed), "varies", len(varied), "chronometres par tuner", len(measured))
    print("Lignes routes", len(route_rows), "lots", len(manifests))


if __name__ == "__main__":
    main()
