"""ABBA lecteur : même binaire, cache privé unique, garde D1 CRD seulement variable."""
import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/bench/zml"))
sys.path.insert(0, str(ROOT / "tools/bench"))
from lecture import player_environment, run
from serie import essai_exclusif

spec = importlib.util.spec_from_file_location("combine", ROOT / "build/chantier-nvidia/lecture-combinee.py")
combine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(combine)
FACTORS = {60: 2.5, 120: 5, 165: 7}
PLAN = re.compile(r"\[prepare\] ([^ \n]+) \d+x\d+ : moteur en cache (aji-v3-[0-9a-f]{64}\.engine)")
RTX_LOCK = ROOT / "build/chantier-nvidia/rtx.lock"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plans(cache):
    return {p.name: sha(p) for p in sorted((cache / "engines").glob("*.engine"))}


def verdicts(cache):
    return {p.name: sha(p) for p in sorted((cache / "engines").glob("rife-natif-*.verdict"))}


def telemetry():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used",
                                    "--format=csv,noheader"], text=True).strip()


@contextmanager
def physical_gpu():
    with RTX_LOCK.open("rb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def idle(grace=0.0):
    deadline = time.monotonic() + grace
    for name in ("kirari", "trtexec", "nvcc"):
        while True:
            p = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
            if p.returncode == 1:
                break
            # Nsight --kill=none peut rendre la main juste avant la fermeture finale du lecteur.
            # Ne jamais tuer un processus ; avant le banc, grace=0 garde le refus immédiat.
            if p.returncode != 0 or time.monotonic() >= deadline:
                raise RuntimeError(f"GPU ou compilation non au repos ({name}): {p.stdout}{p.stderr}")
            time.sleep(0.1)


def first_confirmed_fresh(base, launch_us, exit_us, log):
    """Premier retour Wayland d'une image média neuve, dans CLOCK_MONOTONIC."""
    with Path(f"{base}.tsv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    with Path(f"{base}.screen.tsv").open(newline="", encoding="utf-8") as f:
        feedback = list(csv.DictReader(f, delimiter="\t"))
    stamps = {int(r["seq"]): int(r["presented_us"]) for r in feedback}
    if len(stamps) != len(feedback):
        raise RuntimeError("Retours écran ambigus pour la première image")
    # Même dédoublonnage des stamps que presentation_evidence dans le banc commun.
    confirmed = {}
    for row in sorted(rows, key=lambda r: int(r["present_id"])):
        stamp = stamps.get(int(row["present_id"]), 0)
        if stamp > 0:
            confirmed[stamp] = row
    fresh = [(stamp, row) for stamp, row in confirmed.items()
             if row["fresh"] == "1" and row["level"] == "wayland"]
    submitted = [int(r["host_us"]) for r in rows if r["fresh"] == "1"]
    if not fresh or not submitted:
        raise RuntimeError("Première image média confirmée par Wayland absente")
    visible_us, row = min(fresh, key=lambda x: x[0])
    submitted_us = min(submitted)
    if not (launch_us <= submitted_us <= exit_us and launch_us <= visible_us <= exit_us and
            int(row["pts_us"]) >= 0):
        raise RuntimeError("Domaines temporels démarrage/Wayland incompatibles")
    first_log = re.match(r"\[([^\]]+)\]", log)
    return {"launch_monotonic_us": launch_us, "exit_monotonic_us": exit_us,
            "first_fresh_submitted_us": submitted_us, "first_confirmed_fresh_us": visible_us,
            "first_confirmed_fresh_pts_us": int(row["pts_us"]), "first_present_id": int(row["present_id"]),
            "launch_to_first_fresh_submit_ms": (submitted_us - launch_us) / 1000.,
            "launch_to_first_confirmed_fresh_ms": (visible_us - launch_us) / 1000.,
            "first_log_local_timestamp": first_log[1] if first_log else None}


class StartupVramSampler:
    """Télémétrie globale de la carte (et non VRAM du seul processus), diagnostic uniquement."""
    interval_s = .2

    def __init__(self, path):
        self.path = path
        self.samples = []
        self.errors = []
        self.stop_event = threading.Event()
        listing = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
                                          text=True, timeout=5)
        matches = [row[0].strip() for row in csv.reader(listing.splitlines())
                   if len(row) == 2 and row[1].strip() == "NVIDIA GeForce RTX 4070 Ti"]
        if len(matches) != 1:
            raise RuntimeError("Carte RTX 4070 Ti unique requise pour la télémétrie VRAM")
        self.uuid = matches[0]

    def sample(self, phase):
        before = time.monotonic_ns() // 1000
        out = subprocess.check_output(["nvidia-smi", "-i", self.uuid, "--query-gpu=memory.used",
                                       "--format=csv,noheader,nounits"], text=True, timeout=2).strip()
        after = time.monotonic_ns() // 1000
        if not re.fullmatch(r"\d+", out):
            raise RuntimeError(f"Lecture VRAM invalide : {out!r}")
        self.samples.append({"phase": phase, "query_before_us": before, "query_after_us": after,
                             "midpoint_us": (before + after) // 2, "used_mib": int(out)})

    def periodic(self):
        try:
            while not self.stop_event.is_set():
                self.sample("periodic")
                self.stop_event.wait(self.interval_s)
        except Exception as error:
            self.errors.append(str(error))

    def start(self):
        self.sample("baseline")
        self.thread = threading.Thread(target=self.periodic, name="vram-diagnostic", daemon=True)
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        self.thread.join(timeout=4.)
        if self.thread.is_alive():
            self.errors.append("Échantillonneur VRAM non terminé")
        try:
            self.sample("after_exit")
        except Exception as error:
            self.errors.append(str(error))
        with self.path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=("phase", "query_before_us", "query_after_us", "midpoint_us", "used_mib"),
                                    delimiter="\t")
            writer.writeheader()
            writer.writerows(self.samples)

    def summary(self, startup):
        if self.errors:
            raise RuntimeError("Télémétrie VRAM incomplète : " + "; ".join(self.errors))
        launch, visible, ended = (startup[k] for k in ("launch_monotonic_us", "first_confirmed_fresh_us", "exit_monotonic_us"))
        periodic = [s for s in self.samples if s["phase"] == "periodic"]
        during_start = [s for s in periodic if launch <= s["midpoint_us"] <= visible]
        during_run = [s for s in periodic if launch <= s["midpoint_us"] <= ended]
        if not during_start or not during_run:
            raise RuntimeError("Pas d'échantillon VRAM dans la fenêtre de démarrage/lecture")
        baseline = next(s["used_mib"] for s in self.samples if s["phase"] == "baseline")
        after = next(s["used_mib"] for s in self.samples if s["phase"] == "after_exit")
        peak_startup = max(s["used_mib"] for s in during_start)
        peak_run = max(s["used_mib"] for s in during_run)
        times = [s["midpoint_us"] for s in periodic]
        gaps_ms = [(b - a) / 1000. for a, b in zip(times, times[1:])]
        return {"gpu_uuid": self.uuid, "scope": "total GPU memory.used (includes compositor)",
                "sample_interval_target_ms": self.interval_s * 1000., "raw_tsv": str(self.path),
                "periodic_samples": len(periodic), "startup_samples": len(during_start), "run_samples": len(during_run),
                "max_sample_gap_ms": max(gaps_ms) if gaps_ms else None,
                "baseline_mib": baseline, "after_exit_mib": after, "observed_peak_startup_mib": peak_startup,
                "observed_peak_run_mib": peak_run, "observed_delta_startup_mib": peak_startup - baseline,
                "observed_delta_run_mib": peak_run - baseline}


def trace_kernels(base, arm, model):
    report = Path(f"{base}.nsys-rep")
    database = Path(f"{base}.sqlite")
    subprocess.run(["nsys", "export", "--type", "sqlite", f"--output={database}", str(report)], check=True)
    k = 4 if model == "425" else 3
    wide = re.compile(rf"glue_conv_kernelILi{k}ELi1ELi16ELNS\d+_3AccE0ELb1ELb([01])ELb0ELb0ELb([01])E")
    narrow = re.compile(rf"glue_stagedILi{k}ELb([01])ELb[01]ELi1ELNS\d+_3AccE0E")
    with sqlite3.connect(database) as con:
        # Même ancre de production que tfix_native/nsys_window_profile.py :
        # une trace de réglage natif seule, même après 12 s, ne qualifie rien.
        steady_start = con.execute("""SELECT min(n.start) FROM NVTX_EVENTS n
             LEFT JOIN StringIds s ON s.id=n.textId
             WHERE coalesce(n.text,s.value)='upscale.produce'""").fetchone()[0]
        if steady_start is None:
            raise RuntimeError("Trace sans ancre NVTX de production réelle upscale.produce")
        rows = con.execute("""SELECT m.value, d.value, COUNT(*), AVG((k.end-k.start)/1000.0)
             FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds d ON d.id=k.demangledName
             LEFT JOIN StringIds m ON m.id=k.mangledName
             WHERE k.start>=? AND k.graphNodeId>0 AND k.correlationId IS NOT NULL
               AND (d.value LIKE '%glue_conv_kernel%' OR d.value LIKE '%glue_staged%')
             GROUP BY m.value,d.value""", (steady_start,)).fetchall()
    stock, crd, narrow_hwc4, chw = 0, 0, 0, 0
    for mangled, _, count, _ in rows:
        matched = wide.search(mangled or "")
        if matched:
            if matched[1] == "1" and matched[2] == "1":
                crd += count
            elif matched[1] == "1":
                stock += count
            else:
                chw += count
        else:
            matched = narrow.search(mangled or "")
            if matched:
                if matched[1] == "1":
                    narrow_hwc4 += count
                else:
                    chw += count
    stock_total = stock + narrow_hwc4 + chw
    if (arm == "A" and (crd or stock_total < 30)) or (arm == "B" and (crd < 30 or stock_total)):
        raise RuntimeError(f"Trace de lecture : D1 non prouvée (A stock>=30, CRD=0 ; B CRD>=30, stock=0), "
                           f"large stock={stock}, étroit HWC4={narrow_hwc4}, CHW={chw}, CRD={crd}")
    return {"wide_hwc4_stock_count": stock, "wide_hwc4_crd_count": crd,
            "narrow_hwc4_stock_count": narrow_hwc4, "chw_d1_count": chw,
            "playback_nvtx_start_ns": steady_start,
            "glue_kernels": [{"mangled": m, "demangled": d, "count": n, "mean_us": us} for m,d,n,us in rows]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kirari", "models", "video", "private-cache", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", choices=("425", "422"), required=True)
    p.add_argument("--hz", type=int, choices=FACTORS, default=165)
    p.add_argument("--seconds", type=float, default=20.)
    p.add_argument("--loss-jitter-per20s", type=float, default=0.,
                   help="Tolérance de fluctuations des échéances sur 20 s, fixée avant la mesure ; frais écartés stricts")
    p.add_argument("--start", type=float, default=220.)
    p.add_argument("--grade", action="store_true")
    p.add_argument("--system-hdr", action="store_true")
    p.add_argument("--require-hdr", action="store_true")
    p.add_argument("--trace", action="store_true", help="A/B diagnostique nsys, ne produit pas de verdict chronométrique")
    p.add_argument("--trace-arm", choices=("A", "B"), help="Nouveau bras diagnostique seul ; ne jamais en déduire un ABBA")
    p.add_argument("--startup-diagnostic", action="store_true",
                   help="A/B/B/A de démarrage à verdict chaud et VRAM globale échantillonnée, distinct des chronos")
    a = p.parse_args()
    if not math.isfinite(a.loss_jitter_per20s) or a.loss_jitter_per20s < 0 or a.seconds <= 0:
        p.error("durée ou tolérance des échéances invalide")
    if a.trace_arm and not a.trace:
        p.error("--trace-arm exige --trace")
    if a.trace and a.startup_diagnostic:
        p.error("Trace Nsight et diagnostic de démarrage/VRAM doivent être distincts")
    if a.require_hdr and not a.system_hdr:
        p.error("HDR10 exige --system-hdr")
    for key in ("kirari", "models", "video", "private_cache", "out"):
        setattr(a, key, getattr(a, key).resolve())
    a.out.mkdir(parents=True)
    if a.trace and shutil.disk_usage(a.out).free < 300 * 1024**2:
        p.error("Moins de 300 Mio libres : trace non lancée")
    dst = a.private_cache
    # Cache de banc personnel déjà explicite et existant. Aucune copie de plans.
    if (dst.name != "kirari" or not dst.is_dir() or not (dst / "engines").is_dir() or
            dst in (Path.home() / ".cache/kirari", Path.home() / ".cache/ajp") or
            not (dst.is_relative_to(Path("/tmp")) or dst.is_relative_to(ROOT / "build/chantier-nvidia"))):
        p.error("--private-cache doit viser un cache de banc privé existant, pas le cache utilisateur")
    original = plans(dst)
    if not original:
        raise RuntimeError("Cache de plans vide")
    span = a.models / "onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
    rife = a.models / "rife" / ("rife_v4.25.onnx" if a.model == "425" else "rife_v4.22_lite.onnx")
    module = a.kirari.parent / "kirari_backend_tensorrt.so"
    report = {"player_sha": sha(a.kirari), "module_sha": sha(module), "model_sha": sha(rife), "span_sha": sha(span),
              "private_cache": str(dst), "gpu_lock_order": ["essai_exclusif", str(RTX_LOCK)],
              "source_sha": sha(a.video), "seed_plans": original, "loss_jitter_per20s": a.loss_jitter_per20s,
              "startup_diagnostic": a.startup_diagnostic, "runs": []}
    if a.trace:
        sequence = (a.trace_arm,) if a.trace_arm else ("A", "B")
    elif a.startup_diagnostic:
        sequence = ("A", "B", "B", "A")
    else:
        sequence = ("A", "B", "A", "B", "B", "A", "A", "B", "B", "A")
    used = None
    stock_verdicts = None
    route_signature = None
    with essai_exclusif(), physical_gpu():
        if a.trace or a.startup_diagnostic:
            stock_verdicts = verdicts(dst)
            if a.startup_diagnostic and not stock_verdicts:
                raise RuntimeError("Diagnostic de démarrage : verdict stock chaud requis")
        for idx, arm in enumerate(sequence):
            idle()
            tag = f"{idx:02}-{arm}"
            base = a.out / tag
            data = a.out / ("reglages-" + tag)
            combine.configure(data, "cuda-natif", grade=a.grade)
            with (data / "play.toml").open("a") as f:
                f.write('\n[updates]\nmode = "never"\n')
            env = player_environment(a.out)
            env["XDG_CACHE_HOME"] = str(dst.parent)
            env["SDL_VIDEODRIVER"] = "wayland"
            # La promotion 4.25 est par défaut dans le patch : A doit la refuser explicitement.
            env["KIRARI_AB_RIFE_D1_CRD"] = a.model if arm == "B" else "0"
            cmd = [str(a.kirari), "play", str(a.video), "--debug", "--mute", "--no-resume", "--present=wayland",
                   "--window=1280x720", f"--seconds={a.seconds}", f"--start={a.start}", "--work-height=1080",
                   f"--model={span}", f"--rife={FACTORS[a.hz]}", "--motion=rife", f"--rife-model={rife}",
                   f"--data-dir={data}", f"--stats={base}.tsv", f"--bench-out={base}.toml",
                   "--span-native", "--trt-cache-only", "--no-scene-map"]
            if not a.system_hdr:
                cmd.append("--sdr")
            if a.trace:
                # Trace diagnostique distincte ; le délai écarte le réglage natif du chargement.
                cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                       "--cuda-graph-trace=node", "--delay=12", "--duration=3", "--kill=none", f"--output={base}", *cmd]
            Path(f"{base}.command.json").write_text(json.dumps({"argv": cmd, "crd": env.get("KIRARI_AB_RIFE_D1_CRD", "")}, indent=2))
            before = telemetry()
            sampler = None
            if a.startup_diagnostic:
                # L'échantillonneur et le lecteur vivent sous les deux verrous. Ne jamais
                # faire de requêtes périodiques nvidia-smi pendant les ABBA de performance.
                sampler = StartupVramSampler(Path(f"{base}.vram.tsv"))
                sampler.start()
                launch_wall_ns = time.time_ns()
                launch_us = time.monotonic_ns() // 1000
                try:
                    run(cmd, Path(f"{base}.log"), 240, env)
                finally:
                    exit_us = time.monotonic_ns() // 1000
                    sampler.finish()
            else:
                run(cmd, Path(f"{base}.log"), 240, env)
            idle(grace=max(30.0, a.seconds + 15.0) if a.trace else 0.0)
            log = Path(f"{base}.log").read_text(errors="replace")
            result = tomllib.loads(Path(f"{base}.toml").read_text())
            current = dict(PLAN.findall(log))
            if not current or plans(dst) != original or "construction de aji-v3-" in log:
                raise RuntimeError("Plans cache-only non prouvés ou modifiés")
            if used is not None and current != used:
                raise RuntimeError("Plans utilisés divergent entre bras")
            used = current
            if ("RIFE D1 CRD FP16 : essai autorisé" in log) != (arm == "B"):
                raise RuntimeError("Garde d'expérimentation non prouvée")
            # Après la sélection stock du premier A, aucun bras ne peut créer ou modifier
            # un second verdict : même cache/recette par contrat de promotion.
            after_verdicts = verdicts(dst)
            if stock_verdicts is None:
                stock_verdicts = after_verdicts
            elif after_verdicts != stock_verdicts:
                raise RuntimeError("Le verdict stock a changé durant la comparaison")
            report["stock_verdicts"] = stock_verdicts
            if arm == "B" and "RIFE D1 CRD FP16 : retenu après parité exacte du flot et masque" not in log:
                raise RuntimeError("D1 CRD non activé après le verdict stock (étroit/CHW/refus) : ne pas forcer le banc")
            if (result.get("engine") != "tensorrt" or result.get("rife_model") != rife.name or
                    result.get("span_variant") != "FP16 native" or result.get("work_height") != 1080 or
                    "RIFE mouvement :" not in log or "stabilisation temporelle light fusionnée" not in log or
                    not re.search(r"RIFE natif (?:repris|retenu)", log)):
                raise RuntimeError("Recette combinée réelle non prouvée")
            if (a.trace or a.startup_diagnostic or idx >= 1) and "RIFE natif repris du verdict gardé" not in log:
                raise RuntimeError("Verdict natif de ce bras non chaud")
            # Signature de la route (pas les durées ni le dB arrondi), y compris la géométrie.
            if a.trace or a.startup_diagnostic or idx >= 1:
                routes = re.findall(r"RIFE natif repris du verdict gardé \(([^;\n]+); chaîne contre TensorRT", log)
                shapes = re.findall(r"RIFE natif : \d+ formes gardées, colle ([^\n]+)", log)
                sig = (routes, shapes)
                if len(routes) != 1 or shapes != ["32 × 4 ou à part"]:
                    raise RuntimeError("Recette large stock non prouvée")
                if route_signature is None:
                    route_signature = sig
                elif sig != route_signature:
                    raise RuntimeError("Recette réelle différente entre bras malgré le cache")
                report["route_signature"] = route_signature
            # Même parseur strict des PTS/fenêtre/rafraîchissement et retours Wayland que le banc existant.
            shown, errors = combine.exact_evidence(base, a, a.hz, result)
            if errors:
                raise RuntimeError("PTS/présentation : " + "; ".join(errors))
            stages = [x for x in result["gpu_stage"] if "moteur RIFE fusionné" in x["name"]]
            if len(stages) != 1:
                raise RuntimeError("Profil RIFE ambigu")
            row = {"tag": tag, "arm": arm, "warm": not (a.trace or a.startup_diagnostic) and idx < 2,
                   "presentation_exact": shown, "stage": stages[0], "gpu_before": before, "gpu_after": telemetry(),
                   "route_logs": re.findall(r"RIFE natif (?:repris|retenu)[^\n]*", log), "paired_pts": []}
            if a.trace:
                row["diagnostic_kernels"] = trace_kernels(base, arm, a.model)
            if a.startup_diagnostic:
                startup = first_confirmed_fresh(base, launch_us, exit_us, log)
                startup["launch_wall_ns"] = launch_wall_ns
                startup["vram"] = sampler.summary(startup)
                row["startup"] = startup
            if not row["warm"] and not a.trace:
                for prior in report["runs"]:
                    if prior["warm"]:
                        continue
                    evidence = combine.exact_pair(prior, row)
                    row["paired_pts"].append(evidence)
                    if evidence["validation"]:
                        raise RuntimeError("Appariement PTS : " + "; ".join(evidence["validation"]))
            report["runs"].append(row)
            (a.out / "resultats.json").write_text(json.dumps(report, indent=2))
    if not (a.trace or a.startup_diagnostic):
        cycles = []
        for i in (2, 6):
            group = report["runs"][i:i+4]
            summary = {arm: {metric: statistics.median(x["stage"][metric] for x in group if x["arm"] == arm)
                             for metric in ("median_ms", "p95_ms")} for arm in ("A", "B")}
            x, y = summary["A"], summary["B"]
            ok = (y["median_ms"] <= .99*x["median_ms"] and y["p95_ms"] <= x["p95_ms"]) or (
                  y["p95_ms"] <= .99*x["p95_ms"] and y["median_ms"] <= x["median_ms"])
            losses = {arm: {metric: statistics.median(x["presentation_exact"][metric] for x in group if x["arm"] == arm)
                            for metric in ("dropped", "missing", "discarded_fresh")}
                      for arm in ("A", "B")}
            tolerance = a.loss_jitter_per20s * a.seconds / 20.
            loss_gate = all(losses["B"][metric] <= losses["A"][metric] +
                            (tolerance if metric in ("dropped", "missing") else 0.)
                            for metric in losses["A"])
            cycles.append({"summary": summary, "losses": losses, "timing_gate": ok, "loss_gate": loss_gate})
        report["cycles"] = cycles
        report["warning"] = "Les portes temporelles/présentation ne dispensent pas de prouver le noyau CRD par la trace diagnostique."
        (a.out / "resultats.json").write_text(json.dumps(report, indent=2))
        if not all(c["timing_gate"] and c["loss_gate"] for c in cycles):
            raise SystemExit("Porte temporelle ou pertes chaîne non franchie")
    elif a.startup_diagnostic:
        summary = {}
        for arm in ("A", "B"):
            cases = [r["startup"] for r in report["runs"] if r["arm"] == arm]
            summary[arm] = {
                "first_confirmed_fresh_ms_median": statistics.median(c["launch_to_first_confirmed_fresh_ms"] for c in cases),
                "first_fresh_submit_ms_median": statistics.median(c["launch_to_first_fresh_submit_ms"] for c in cases),
                "observed_peak_startup_mib_max": max(c["vram"]["observed_peak_startup_mib"] for c in cases),
                "observed_peak_run_mib_max": max(c["vram"]["observed_peak_run_mib"] for c in cases),
            }
        report["startup_summary"] = summary
        report["startup_limits"] = ("Diagnostic à verdict chaud, horloge Wayland CLOCK_MONOTONIC, début avant spawn ; "
                                    "première image neuve confirmée, VRAM globale MiB échantillonnée ~200 ms, "
                                    "pics transitoires potentiellement manqués. Aucun gate chrono de cadence évalué.")
        (a.out / "resultats.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
