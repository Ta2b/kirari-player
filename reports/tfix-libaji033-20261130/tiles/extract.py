"""Export hors ligne de candidats de tuiles; ne les active ni ne les qualifie sur le matériel."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


SCHEMA = "kirari-tile-candidates/v1"
TRACE = "kirari-tile-samples/v1"
SHA = re.compile(r"[0-9a-f]{64}\Z")
CONFIG_FIELDS = ("kc", "ct", "rows", "ksplit", "bands", "ahead", "compact_encoder", "resident_residual")
SUMS = ("f16", "mixtes", "f32")
NOTE = re.compile(
    r"GMFSS natif, (?P<role>paire|fusion), réglage : convolution (?P<layer>\d+) "
    r"\((?P<kind>[^()]+?) (?P<cin>\d+)→(?P<cout>\d+) sur (?P<ow>\d+)×(?P<oh>\d+)\), "
    r"sommes (?P<sums>f16|mixtes|f32) : en flux au mieux (?P<stream>\d+) µs "
    r"\((?P<bands>\d+) bandes par bloc, tuile (?P<ct>\d+)\), en tuile au mieux "
    r"(?P<tile>\d+) µs : (?P<winner>flux retenu|tuile gardée)$"
)
SUMMARY = re.compile(
    r"GMFSS natif, fusion : (\d+) convolutions réglées au banc .*?"
    r"\((\d+) formes mesurées, (\d+) écartées ; (\d+) sans choix ; "
    r"(\d+) convolutions reprises d'une jumelle ; (\d+) formes reprises du cache\)"
)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config(values):
    require(len(values) == len(CONFIG_FIELDS) and all(type(x) is int for x in values), "configuration invalide")
    kc, ct, rows, split, bands, ahead, compact, resident = values
    require(kc in (16, 32, 64) and ct in (16, 32, 64) and rows in (1, 2) and
            1 <= split <= 4096 and 0 <= bands <= 4096 and
            all(flag in (0, 1) for flag in (ahead, compact, resident)), "configuration hors contrat")
    return dict(zip(CONFIG_FIELDS, values))


def integers(line, count):
    fields = line.split(" ")
    require(len(fields) == count and all(re.fullmatch(r"[0-9]+", x) for x in fields), "ligne entière invalide")
    return [int(x) for x in fields]


def gmfss_forms(text):
    require(text.startswith("kirari-gmfss-conv 1\n") and text.endswith("\n"), "format GMFSS inconnu")
    rows = {}
    previous = (-1, -1)
    for line in text.splitlines()[1:]:
        layer, sums, *values = integers(line, 10)
        key = (layer, sums)
        require(0 <= layer < 512 and 0 <= sums < 3 and key > previous, "ligne GMFSS dupliquée/non ordonnée")
        rows[key] = config(values)
        previous = key
    require(bool(rows), "cache de formes vide")
    return rows


def rife_verdict(text):
    lines = text.splitlines()
    require(text.endswith("\n") and len(lines) >= 7 and lines[0] == "kirari-rife-natif-verdict 3",
            "format RIFE inconnu")
    prefixes = ("options ", "fused_end ", "trt_db ", "apart ", "staged ", "tuned ")
    require(all(line.startswith(prefix) for line, prefix in zip(lines[1:7], prefixes)), "entête RIFE invalide")
    pieces = len(lines[1].removeprefix("options ").split(" "))
    count, = integers(lines[6].removeprefix("tuned "), 1)
    require(count <= 4096 and len(lines) == 7 + count, "nombre de formes RIFE invalide")
    rows = {}
    for line in lines[7:]:
        piece, layer, sums, kc, ct, rows_per_warp, split, ahead, bands, compact, resident = integers(line, 11)
        key = (piece, layer, sums)
        require(0 <= piece < pieces and 0 <= layer < 256 and 0 <= sums < 3 and key not in rows,
                "ligne RIFE dupliquée/hors contrat")
        rows[key] = config([kc, ct, rows_per_warp, split, bands, ahead, compact, resident])
    return rows


def one_summary(log):
    matches = SUMMARY.findall(log)
    require(len(matches) == 1, "résumé cold/warm GMFSS fusion ambigu")
    return tuple(map(int, matches[0]))


def legacy_entries(forms, cold, warm, cold_result, warm_result, scope, forms_name):
    """Jointure volontairement limitée aux comparatifs complets de la fusion ordinaire."""
    cold_counts = one_summary(cold)
    warm_counts = one_summary(warm)
    require(cold_counts[0] == warm_counts[0] and cold_counts[2:4] == warm_counts[2:4] == (0, 0) and
            cold_counts[-1] == 0 and warm_counts[-1] == len(forms) and
            cold_result["reused"] == [0, 0] and warm_result["reused"][-1] == len(forms) and
            forms_name in cold_result["forms"] and cold_result["forms"] == warm_result["forms"],
            "froid/chaud ne prouvent pas la reprise du même jeu de formes")
    device_marker = f"TensorRT {scope['runtime']['trt_integer']} sur {scope['device']['name']} (sm {scope['device']['sm'][0]}.{scope['device']['sm'][1]})"
    require(device_marker in cold and device_marker in warm, "GPU/runtime divergent")
    require("GMFSS natif retenu pour la fusion (" in cold and
            "GMFSS natif retenu pour la fusion : mélange repris du verdict" in warm, "garde mélange absente")
    require(scope["artifact"] in cold and scope["artifact"] in warm, "artefact fusion divergent")
    observations = {}
    for line_number, line in enumerate(cold.splitlines(), 1):
        note = NOTE.search(line)
        if not note or note["role"] != "fusion":
            continue
        key = (int(note["layer"]), SUMS.index(note["sums"]))
        observations.setdefault(key, []).append((line_number, note))
    output = []
    excluded = 0
    for key, notes in sorted(observations.items()):
        if len(notes) != 1 or key not in forms:
            excluded += 1
            continue
        line_number, note = notes[0]
        cfg = forms[key]
        stream, tile = int(note["stream"]), int(note["tile"])
        flow = note["winner"] == "flux retenu"
        if not (stream > 0 and tile > 0 and stream != tile and flow == (stream < tile)
                and flow == (cfg["bands"] > 0)
                and (not flow or (cfg["bands"], cfg["ct"]) == (int(note["bands"]), int(note["ct"])))):
            excluded += 1
            continue
        # Les anciennes notes ne couvrent pas la disposition/stride/épilogue, ni le nombre de lignes
        # de la bande chronométrée. Ne jamais transformer cette clé partielle en clé de déploiement.
        shape = {field: int(note[field]) for field in ("cin", "cout", "ow", "oh")}
        shape.update(kind=note["kind"], ih=None, iw=None, batch=None, phases=None, in_ld=None, out_ld=None,
                     layout=None, epilogue=None, stride=None, padding=None,
                     input_dtype="fp16", output_dtype="fp16", weight_dtype="fp16")
        identity = {"device": scope["device"], "runtime": scope["runtime"], "abi": scope["abi"],
                    "model_sha256": scope["model_sha256"], "route": scope["artifact"],
                    "layer": key[0], "shape": shape, "sums": note["sums"]}
        output.append({"key": identity, "config": cfg, "status": "historical_context_only",
                       "measurement": {"method": "cuda_graph_band_or_full_rounded_us",
                                       "selected_us": stream if flow else tile,
                                       "best_stream_us": stream, "best_tile_us": tile,
                                       "band_rows": None, "scope": "ordinary_before_special_fusions",
                                       "reference": "same_layer_local_tuner_parity",
                                       "independent_per_layer_oracle": False},
                       "proof": {"cold_log_line": line_number, "warm_revalidated": True}})
    return output, {"forms": len(forms), "unique_comparative_rows": len(observations),
                    "rows_without_usable_comparison": len(forms) - len(output), "ambiguous_or_inconsistent": excluded}


def export_legacy(evidence_path):
    evidence = read_json(evidence_path)
    require(evidence["schema"] == "kirari-gmfss-source-evidence/v1", "manifeste de preuve inconnu")
    paths = {}
    for label, record in evidence["files"].items():
        path = (evidence_path.parent / record["path"]).resolve(strict=True)
        require(SHA.fullmatch(record["sha256"]) and digest(path) == record["sha256"], f"preuve différente : {label}")
        paths[label] = path
    scope = evidence["scope"]
    require(scope["device"]["sm"] == [8, 9] and paths["forms"].name == scope["abi"]["historical_cache_id"],
            "seule la classe mesurée Ada et son identité historique sont admises")
    require(evidence["files"]["model"]["sha256"] == scope["model_sha256"], "modèle hors preuve")
    require(paths["manifest"].name == scope["artifact"] and
            paths["sass_plan"].read_text().split()[0] == scope["abi"]["archived_sass_sha256"]["gmfss_conv_plan"] and
            paths["sass_tune"].read_text().split()[0] == scope["abi"]["archived_sass_sha256"]["gmfss_conv_tune"],
            "manifest/SASS hors preuve")
    entries, coverage = legacy_entries(gmfss_forms(paths["forms"].read_text()),
                                       paths["cold"].read_text(), paths["warm"].read_text(),
                                       read_json(paths["cold_result"]), read_json(paths["warm_result"]),
                                       scope, paths["forms"].name)
    require(bool(entries), "aucune entrée mesurée exploitable")
    coverage["rife_verdict_rows_no_shape_or_latency"] = {
        name: len(rife_verdict(paths[name].read_text())) for name in paths if name.startswith("rife_")}
    return {"schema": SCHEMA, "entries": entries, "coverage": coverage,
            "policy": "no_auto_promotion; historical rows diagnostic; local autotune on missing/mismatch",
            "provenance": evidence}


def structured_sample(sample):
    """Contrat minimal pour une future trace complète de mesure (aucune trace synthétique promue)."""
    key, cfg, measure = sample["key"], sample["config"], sample["measurement"]
    require(all(x in key for x in ("device", "runtime", "abi", "model_sha256", "route", "layer", "shape", "sums")),
            "clé incomplète")
    device, runtime, abi, shape = [key[x] for x in ("device", "runtime", "abi", "shape")]
    require(all(x in device for x in ("platform", "name", "sm", "sms", "uuid")) and
            len(device["sm"]) == 2 and all(type(n) is int for n in device["sm"]) and
            device["sm"][0] > 0 and device["sm"][1] >= 0 and type(device["sms"]) is int and
            device["sms"] > 0 and re.fullmatch(r"[0-9a-f]{32}", device["uuid"]) and
            device["platform"] and device["name"], "identité GPU incomplète")
    require(all(runtime.get(x) for x in ("driver", "cuda", "trt", "compiler")), "versions runtime incomplètes")
    require(abi.get("layout_schema") and SHA.fullmatch(abi.get("source_build_sha256", "")), "ABI non prouvée")
    require(SHA.fullmatch(key["model_sha256"]) and bool(key["route"]) and key["sums"] in SUMS and
            type(key["layer"]) is int and key["layer"] >= 0, "modèle/sommes invalides")
    require(all(type(shape.get(x)) is int and shape[x] > 0
                for x in ("cin", "cout", "ih", "iw", "oh", "ow", "batch", "phases", "in_ld", "out_ld"))
            and all(shape.get(x) for x in ("kind", "layout", "epilogue", "stride", "padding",
                                               "input_dtype", "output_dtype", "weight_dtype")), "forme incomplète")
    require(set(cfg) == set(CONFIG_FIELDS), "champs de configuration inconnus")
    config([cfg[x] for x in CONFIG_FIELDS])
    positive_finite = lambda x: type(x) in (int, float) and math.isfinite(x) and x > 0
    require(measure.get("method") == "cuda_graph_elapsed_us" and type(measure.get("band_rows")) is int and
            measure["band_rows"] > 0 and type(measure.get("tested")) is int and
            measure["band_rows"] <= shape["oh"] and measure.get("tested", 0) >= 2 and
            measure.get("local_parity") is True and positive_finite(measure.get("reference_us")) and
            positive_finite(measure.get("selected_us")) and measure["selected_us"] <= measure["reference_us"],
            "mesure ou parité incomplète")
    require(SHA.fullmatch(sample.get("evidence_sha256", "")), "provenance mesure absente")
    return key, cfg, measure


def export_structured(document):
    require(document["schema"] == TRACE and isinstance(document["samples"], list), "format de trace inconnu")
    groups = {}
    for sample in document["samples"]:
        key, cfg, measure = structured_sample(sample)
        group = groups.setdefault(canonical(key), [])
        group.append((key, cfg, measure, sample["evidence_sha256"]))
    entries, conflicts = [], []
    for identity, group in sorted(groups.items()):
        # Une concurrence de gagnants sur la même clé n'est pas réglée par une valeur arbitraire.
        if len({canonical(item[1]) for item in group}) != 1:
            conflicts.append(identity)
            continue
        key, cfg, _, _ = group[0]
        entries.append({"key": key, "config": cfg, "status": "requires_local_revalidation",
                        "measurements": sorted((x[2] for x in group), key=canonical),
                        "proof": sorted({x[3] for x in group})})
    return {"schema": SCHEMA, "entries": entries, "conflicts": conflicts,
            "policy": "exact-key only; local parity and autotune fallback; not a promotion"}


def lookup(table, key):
    """Exemple CPU du contrat de sélection, jamais une décision d'exécution du GPU."""
    if table.get("schema") != SCHEMA:
        return None
    matches = [row for row in table.get("entries", [])
               if row.get("status") == "requires_local_revalidation" and canonical(row.get("key")) == canonical(key)]
    return matches[0]["config"] if len(matches) == 1 else None  # inexistant/ambigu → autotune habituel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("legacy", "structured"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = export_legacy(args.input) if args.mode == "legacy" else export_structured(read_json(args.input))
    if args.mode == "structured":
        table["source_trace_sha256"] = digest(args.input)
    # Destination neuve : ne pas écraser une autre table et conserver les résultats contradictoires.
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(table, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"{len(table['entries'])} candidats, aucune activation ({args.out})")


if __name__ == "__main__":
    main()
