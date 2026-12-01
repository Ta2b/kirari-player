"""Qualification locale du lot 1 NVIDIA, avec un lecteur Release et une clé de test isolés (Linux/Ninja).

prepare ne compile qu'updater.cpp et relie une copie de libkirari_app.a. run utilise le GPU sous le verrou
commun des bancs Kirari. Aucun artefact ni clé du lecteur normal n'est modifié, aucun accès au réseau.
"""

import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
import tomllib


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/bench/zml"))
from lecture import configuration, player_environment, run as player_run  # noqa: E402
from serie import essai_exclusif  # noqa: E402

TOOL = ROOT / "tools/release/make_prebuilt_bundle.py"
PORTABLE_LINE = re.compile(r"plan portable : (kirari-prebuilt-v1-[0-9a-f]{64}\.engine) = (.+)$")
LOCAL = re.compile(r"aji-v3-[0-9a-f]{64}\.engine\Z")
KEY_HEX = re.compile(r"[0-9a-f]{64}\Z")
ED25519_DER_PREFIX = bytes.fromhex("302a300506032b6570032100")
PLAYER_TIME = re.compile(r"^\[([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:.]+)\]")
TRT_TIME = re.compile(r"^\[([0-9]{2}/[0-9]{2}/[0-9]{4}-[0-9:]+)\]")
TRT_RUNNING = re.compile(r"^&&&& RUNNING TensorRT\.trtexec \[TensorRT v([0-9]+)\] \[b([0-9]+)\] # (.+)$")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cache_values(build):
    text = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    return dict(re.findall(r"^([A-Za-z0-9_]+):[^=\r\n]+=(.*)$", text, re.M))


def command_with_output(args, output):
    args = args.copy()
    if args.count("-o") != 1:
        raise ValueError("commande sans sortie explicite unique")
    args[args.index("-o") + 1] = str(output)
    if "-MF" in args:
        args[args.index("-MF") + 1] = str(output) + ".d"
    return args


def replace_define(args, name, value):
    prefix = f"-D{name}="
    indexes = [i for i, arg in enumerate(args) if arg.startswith(prefix)]
    if len(indexes) != 1:
        raise ValueError(f"définition {name} absente ou ambiguë dans la commande")
    index = indexes[0]
    old = args[index][len(prefix):].removeprefix('"').removesuffix('"')
    args[index] = f'{prefix}"{value}"'
    return old


def isolated_work(path):
    if path.is_symlink():
        raise ValueError("le dossier de qualification ne peut être un lien")
    path = path.resolve()
    if not path.is_relative_to(Path("/tmp")) or path == Path("/tmp"):
        raise ValueError("la clé de test et le travail doivent rester dans un sous-dossier de /tmp")
    if path.exists():
        if not path.is_dir() or any(path.iterdir()):
            raise ValueError(f"dossier de qualification non vide : {path}")
        info = path.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("dossier d'essai existant non privé (attendu 0700)")
    else:
        path.mkdir(mode=0o700)
    return path


def public_key(private):
    info = private.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("clé privée de test non régulière, non privée ou non possédée par l'utilisateur")
    der = subprocess.check_output(["openssl", "pkey", "-in", str(private), "-pubout", "-outform", "DER"])
    if not der.startswith(ED25519_DER_PREFIX) or len(der) != len(ED25519_DER_PREFIX) + 32:
        raise ValueError("clé de test différente d'Ed25519")
    return der[-32:].hex()


def prepare(args):
    build = args.build.resolve(strict=True)
    config = cache_values(build)
    if config.get("CMAKE_BUILD_TYPE") != "Release" or config.get("KIRARI_DEV_BACKEND_PATHS") != "OFF":
        raise ValueError("attendu build Release sans chemins de développement des backends")
    work = isolated_work(args.work)
    key = work / "test-ed25519.pem"
    subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key)], check=True)
    key.chmod(0o600)
    pub = public_key(key)
    (work / "test-ed25519.pub").write_text(pub + "\n", encoding="ascii")

    entries = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    found = [entry for entry in entries if Path(entry["file"]).name == "updater.cpp"]
    if len(found) != 1:
        raise ValueError("commande updater.cpp absente ou ambiguë")
    compile_entry = found[0]
    args_compile = list(compile_entry.get("arguments") or shlex.split(compile_entry["command"]))
    cwd = Path(compile_entry["directory"]).resolve(strict=True)
    original_object = (cwd / args_compile[args_compile.index("-o") + 1]).resolve(strict=True)
    original_archive = build / "src/app/libkirari_app.a"
    original_player = build / "src/app/kirari"
    original_module = build / "src/gpu/cuda/backend/kirari_backend_tensorrt.so"
    original_vulkan = build / "src/gpu/vulkan/backend/kirari_backend_vulkan.so"
    original_trtexec = Path(config["KIRARI_TRTEXEC_PACKAGED"]).resolve(strict=True)
    normal_paths = [original_object, original_archive, original_player, original_module, original_vulkan,
                    original_trtexec, build / "CMakeCache.txt", build / "compile_commands.json"]
    normal_before = {str(path): sha(path) for path in normal_paths}

    local_object = work / original_object.name
    args_compile = command_with_output(args_compile, local_object)
    old_keys = [replace_define(args_compile, "KIRARI_UPDATE_PUBKEY", pub),
                replace_define(args_compile, "KIRARI_UPDATE_PUBKEY_BACKUP", "")]
    replace_define(args_compile, "KIRARI_RELEASE_REPO", "")  # seul updater.cpp utilise cette définition
    if pub in old_keys:
        raise ValueError("clé de test identique à une clé compilée du lecteur normal")
    write_json(work / "updater-compile.json", args_compile)
    with (work / "updater-build.log").open("wb") as log:
        subprocess.run(args_compile, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)

    archive = work / original_archive.name
    shutil.copy2(original_archive, archive)
    ar = config.get("CMAKE_AR") or "ar"
    members = subprocess.check_output([ar, "t", str(archive)], text=True).splitlines()
    if members.count(local_object.name) != 1:
        raise ValueError("l'archive normale ne contient pas exactement un updater.cpp.o")
    subprocess.run([ar, "rcs", str(archive), str(local_object)], check=True)
    members = subprocess.check_output([ar, "t", str(archive)], text=True).splitlines()
    replacing = subprocess.check_output([ar, "p", str(archive), local_object.name])
    if members.count(local_object.name) != 1 or hashlib.sha256(replacing).hexdigest() != sha(local_object):
        raise ValueError("l'objet de confiance de test n'a pas remplacé l'original sans doublon")

    link = subprocess.check_output(["ninja", "-C", str(build), "-t", "commands", "-s", "src/app/kirari"],
                                   text=True).splitlines()
    if len(link) != 1:
        raise ValueError("liaison Ninja de kirari non unique")
    args_link = shlex.split(link[0])
    if args_link[:2] != [":", "&&"] or args_link[-2:] != ["&&", ":"]:
        raise ValueError("forme de commande Ninja inconnue, aucune liaison tentée")
    args_link = [arg for arg in args_link[2:-2] if not arg.startswith("-Wl,--dependency-file=")]
    indexes = [i for i, arg in enumerate(args_link) if not arg.startswith("-") and
               (build / arg).resolve() == original_archive.resolve()]
    if len(indexes) != 1:
        raise ValueError("libkirari_app.a originale absente ou ambiguë dans la liaison")
    args_link[indexes[0]] = str(archive)
    bindir = work / "producer-bin"
    bindir.mkdir()
    binary = bindir / "kirari"
    args_link = command_with_output(args_link, binary)
    write_json(work / "player-link.json", args_link)
    with (work / "player-link.log").open("wb") as log:
        subprocess.run(args_link, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
    contents = binary.read_bytes()
    if pub.encode("ascii") not in contents or any(key.encode("ascii") in contents for key in old_keys if key):
        raise ValueError("les littéraux de clé du binaire de test ne sont pas exclusivement ceux attendus")

    for path in (original_module, original_vulkan):
        shutil.copy2(path, bindir / path.name)
    shutil.copy2(original_trtexec, bindir / "trtexec")
    # trtexec a un RUNPATH $ORIGIN ; ses bibliothèques SDK existantes restent en lecture seule, aucune copie
    # de ces fichiers volumineux. Le module est une vraie copie afin que dladdr désigne le dossier de test.
    for path in (build / "src/app").iterdir():
        if path.name.startswith(("libnvinfer", "libnvonnxparser")) and path.is_file():
            (bindir / path.name).symlink_to(path.resolve(strict=True))
    if not (bindir / "libnvinfer.so.11").exists() or not (bindir / "libnvonnxparser.so.11").exists():
        raise ValueError("bibliothèques TensorRT attendues absentes du build")
    symbols = subprocess.check_output(["nm", "-D", str(bindir / original_module.name)], text=True)
    if "kirari_backend_create_prebuilt_v1" not in symbols:
        raise ValueError("module TensorRT sans le point d'entrée préconstruit")
    version = subprocess.check_output([str(binary), "--version"], text=True).strip()
    version_macro = next(arg.split("=", 1)[1].strip('"') for arg in args_compile if arg.startswith("-DKIRARI_VERSION="))
    if version_macro not in version:
        raise ValueError(f"version inattendue du lecteur de test : {version}")
    if normal_before != {str(path): sha(path) for path in normal_paths}:
        raise ValueError("un artefact Release normal a changé durant la préparation")
    metadata = {"tag": f"v{version_macro}", "public_key": pub, "version_output": version,
                "build": str(build), "normal_sha256": normal_before,
                "test_player_sha256": sha(binary), "test_module_sha256": sha(bindir / original_module.name),
                "test_trtexec_sha256": sha(bindir / "trtexec")}
    write_json(work / "qualification.json", metadata)
    print(f"Lecteur de test : {binary} ({version}); clé privée dans {key}, non exportée.")


def prepared(work):
    work = work.resolve(strict=True)
    if not work.is_relative_to(Path("/tmp")) or stat.S_IMODE(work.stat().st_mode) & 0o077:
        raise ValueError("travail de qualification non privé dans /tmp")
    metadata = json.loads((work / "qualification.json").read_text(encoding="utf-8"))
    key = work / "test-ed25519.pem"
    pub = public_key(key)
    if not KEY_HEX.fullmatch(pub) or pub != metadata["public_key"]:
        raise ValueError("la clé privée ne correspond pas au lecteur de test")
    binary = work / "producer-bin/kirari"
    if sha(binary) != metadata["test_player_sha256"] or pub.encode("ascii") not in binary.read_bytes():
        raise ValueError("lecteur de test modifié depuis sa préparation")
    for filename, field in (("kirari_backend_tensorrt.so", "test_module_sha256"),
                            ("trtexec", "test_trtexec_sha256")):
        if sha(work / "producer-bin" / filename) != metadata[field]:
            raise ValueError(f"artefact de test modifié depuis sa préparation : {filename}")
    return work, metadata, key


def verified_local_plan(path):
    if path.is_symlink() or not path.is_file() or not LOCAL.fullmatch(path.name):
        raise ValueError(f"plan local non régulier ou hors contrat : {path}")
    inspector = Path(str(path) + ".layers.json")
    if inspector.is_symlink() or not inspector.is_file() or inspector.stat().st_size == 0:
        raise ValueError(f"rapport Engine Inspector absent : {inspector}")
    receipt = Path(str(path) + ".sha256")
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError(f"reçu SHA-256 local absent : {receipt}")
    fields = receipt.read_text(encoding="ascii").split()
    size = path.stat().st_size
    if (len(fields) != 3 or not KEY_HEX.fullmatch(fields[0]) or not fields[1].isdecimal() or
            not re.fullmatch(r"-?[0-9]+", fields[2]) or size <= 0 or int(fields[1]) != size or
            sha(path) != fields[0]):
        raise ValueError(f"taille ou SHA-256 du plan local ne concorde pas avec son reçu : {path}")
    return size, fields[0]


def cache_inventory(cache):
    """Inventaire de reçus et de chemins, sans hacher des gigaoctets ni autoriser de signature."""
    if cache.is_symlink() or not cache.is_dir():
        raise ValueError("cache à inventorier non régulier")
    cache = cache.resolve(strict=True)
    plans = []
    for path in sorted(cache.glob("aji-v3-*.engine")):
        if path.is_symlink() or not path.is_file() or not LOCAL.fullmatch(path.name):
            continue
        receipt = Path(str(path) + ".sha256")
        inspector = Path(str(path) + ".layers.json")
        build = Path(str(path) + ".build.log")
        size = path.stat().st_size
        fields = (receipt.read_text(encoding="ascii", errors="replace").split()
                  if receipt.is_file() and not receipt.is_symlink() else [])
        digest = fields[0] if (len(fields) == 3 and KEY_HEX.fullmatch(fields[0]) and
                               fields[1] == str(size) and re.fullmatch(r"-?[0-9]+", fields[2])) else None
        first = ""
        if build.is_file() and not build.is_symlink():
            with build.open(encoding="utf-8", errors="replace") as stream:
                first = stream.readline().rstrip()
        model = re.search(r" --onnx=(.*?) (?=--)", first)
        profile = re.search(r" --optShapes=([^ ]+)", first)
        io = re.findall(r" --(?:input|output)IOFormats=([^ ]+)", first)
        trt = TRT_RUNNING.fullmatch(first)
        plans.append({"local": path.name, "size": size, "receipt_sha256_unverified": digest,
                      "model": Path(model[1]).name if model else None,
                      "opt_shapes": profile[1] if profile else None, "io_arguments": io,
                      "trt_version": trt[1] if trt else None, "trt_build": trt[2] if trt else None,
                      "inspector": inspector.is_file() and not inspector.is_symlink() and inspector.stat().st_size > 0,
                      "build_log": bool(first), "portable_attested": False})
    return {"cache": str(cache), "plans": plans}


def portable_associations(log, cache):
    if cache.is_symlink() or not cache.is_dir():
        raise ValueError(f"cache de production non régulier : {cache}")
    cache = cache.resolve(strict=True)
    found = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        match = PORTABLE_LINE.search(line)
        if not match:
            continue
        name, logged = match[1], match[2].strip()
        # Le journal du lecteur masque les chemins par « …/nom ». N'accepter que cet encadrement exact
        # ou le chemin absolu canonique du cache explicitement fourni ; jamais interpréter le préfixe.
        leaf = Path(logged).name
        if not LOCAL.fullmatch(leaf) or logged not in (f"…/{leaf}", str(cache / leaf)):
            raise ValueError(f"association étrangère au cache de production de l'essai : {logged}")
        path = cache / leaf
        verified_local_plan(path)
        if (name in found and found[name] != path) or (name not in found and path in found.values()):
            raise ValueError(f"association portable ambiguë : {name}")
        found[name] = path
    if not found:
        raise ValueError("aucun plan portable issu d'une construction neuve dans le journal de production")
    return found


def attested_associations(log, cache):
    """Associe un journal producteur à CETTE construction, pas à un autre plan de même clé locale."""
    if log.is_symlink() or not log.is_file():
        raise ValueError("journal producteur non régulier")
    associations = portable_associations(log, cache)
    cache = cache.resolve(strict=True)
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    result = {}
    # Les timestamps trtexec ont une résolution d'une seconde. Ne pas accepter une autre construction
    # simplement voisine ; si un plan très volumineux demande un délai de publication supérieur, conserver
    # une preuve explicite du producteur au lieu de relâcher cet audit des caches déjà présents.
    start_tolerance, publish_tolerance = timedelta(seconds=3), timedelta(seconds=5)
    for portable, path in associations.items():
        build = Path(str(path) + ".build.log")
        if build.is_symlink() or not build.is_file():
            raise ValueError(f"journal constructeur absent ou non régulier : {build}")
        raw = build.read_text(encoding="utf-8", errors="replace").splitlines()
        runs = [TRT_RUNNING.fullmatch(line) for line in raw if line.startswith("&&&& RUNNING ")]
        passed = [line for line in raw if line.startswith("&&&& PASSED ")]
        if not runs or any(run is None for run in runs) or len(passed) not in (1, 2) or not raw or not re.fullmatch(
                r"\[kirari\] trtexec : code 0 après [0-9.]+ s", raw[-1]):
            raise ValueError(f"construction réussie non prouvée : {build}")
        run = runs[-1]
        if "&&&& PASSED " + run[0].removeprefix("&&&& RUNNING ") != passed[-1]:
            raise ValueError(f"commande constructeur réussie différente de celle lancée : {build}")
        command = run[3]
        saved = re.search(r" --saveEngine=(.*?) (?=--)", command)
        model = re.search(r" --onnx=(.*?) (?=--)", command)
        if not saved or not model:
            raise ValueError(f"chemins ONNX/plan absents : {build}")
        staged = Path(saved[1])
        if (not staged.is_absolute() or staged.name != "model.engine" or
                not staged.parent.name.startswith(".aji-build-") or staged.parent.parent != cache):
            raise ValueError(f"journal constructeur d'un autre cache : {build}")
        if len(passed) == 2:
            # Un préchauffage attesté ne sérialise rien et produit le même graphe, avec le même cache de
            # tactiques temporaire. La deuxième passe ajoute exclusivement la sérialisation et son rapport.
            stage = staged.parent
            layer_arg = f" --exportLayerInfo={stage / 'layers.json'}"
            timing_arg = f" --timingCacheFile={stage / 'timing.cache'}"
            save_arg = f" --saveEngine={staged}"
            prewarm_command = command.replace(save_arg, "", 1).replace(
                layer_arg, f" --exportLayerInfo={stage / 'prewarm.layers.json'}", 1)
            ordered = [line.split(" ", 2)[1] if line.startswith("&&&& ") else "code0"
                       for line in raw if line.startswith(("&&&& RUNNING ", "&&&& PASSED ")) or
                       re.fullmatch(r"\[kirari\] trtexec : code 0 après [0-9.]+ s", line)]
            if (len(runs) != 2 or command.count(save_arg) != 1 or command.count(layer_arg) != 1 or
                    command.count(timing_arg) != 1 or runs[0].group(1, 2) != run.group(1, 2) or
                    runs[0][3] != prewarm_command or " --saveEngine=" in runs[0][3] or
                    "&&&& PASSED " + runs[0][0].removeprefix("&&&& RUNNING ") != passed[0] or
                    ordered != ["RUNNING", "PASSED", "code0", "RUNNING", "PASSED", "code0"]):
                raise ValueError(f"préchauffage et sérialisation non concordants : {build}")
        times = [datetime.strptime(match[1], "%m/%d/%Y-%H:%M:%S")
                 for line in raw if (match := TRT_TIME.match(line))]
        if not times or times[-1] < times[0]:
            raise ValueError(f"horodatage constructeur absent ou incohérent : {build}")
        start, end = times[0], times[-1]
        if abs(datetime.fromtimestamp(path.stat().st_mtime) - end) > start_tolerance:
            raise ValueError(f"mtime du plan différent de la construction archivée : {path}")

        # Il faut la construction et le rapport de couches de ce nom, suivis de sa publication portable,
        # à l'heure exacte du trtexec conservé. Un même nom local peut avoir des tactiques/octets différents.
        pending, inspected, matching = None, False, set()
        for line in lines:
            timestamp = PLAYER_TIME.match(line)
            if not timestamp:
                continue
            when = datetime.fromisoformat(timestamp[1])
            if line.endswith("construction de " + path.name):
                pending, inspected = when, False
            if pending is not None and line.endswith(path.name + ".layers.json"):
                inspected = True
            match = PORTABLE_LINE.search(line)
            if match and match[1] == portable and Path(match[2].strip()).name == path.name:
                if (pending is not None and inspected and abs(start - pending) <= start_tolerance and
                        -timedelta(seconds=1) <= when - end <= publish_tolerance):
                    matching.add((pending, when))
                pending, inspected = None, False
        if len(matching) != 1:
            raise ValueError(f"journal de publication ne correspond pas à la construction de {path.name}")

        def field(marker):
            values = {line.split(marker, 1)[1].strip() for line in raw if marker in line}
            if len(values) != 1:
                raise ValueError(f"classe constructeur {marker} absente ou ambiguë : {build}")
            return next(iter(values))

        device = field("Selected Device: ")
        sm = field("Compute Capability: ")
        uuid = field("Selected Device UUID: ")
        size, digest = verified_local_plan(path)
        source = Path(model[1])
        result[portable] = {"local": str(path), "size": size, "sha256": digest,
                            "model": source.name, "trt_version": run[1], "trt_build": run[2],
                            "device": device, "sm": sm, "producer_uuid": uuid,
                            "construction": start.isoformat(), "construction_end": end.isoformat(),
                            "construction_passes": len(passed),
                            "publication": next(iter(matching))[1].isoformat(),
                            "build_log_sha256": sha(build), "inspector_sha256": sha(Path(str(path) + ".layers.json"))}
    return {"producer_log": str(log.resolve(strict=True)), "producer_log_sha256": sha(log), "plans": result}


def manufacture(work, log, cache, out, strict_provenance=False):
    work, metadata, key = prepared(work)
    out = out.resolve()
    if not out.is_relative_to(work):
        raise ValueError("le paquet de test doit rester dans son dossier privé")
    evidence = attested_associations(log, cache) if strict_provenance else None
    provenance = out.parent / (out.name + ".provenance.json")
    association_file = out.parent / (out.name + ".associations.json") if evidence else work / "associations.json"
    if evidence and any(path.exists() or path.is_symlink() for path in (provenance, association_file)):
        raise ValueError("preuves de fabrication déjà présentes pour ce paquet")
    associations = ({name: Path(row["local"]) for name, row in evidence["plans"].items()} if evidence
                    else portable_associations(log, cache))
    expected = {name: verified_local_plan(path) for name, path in associations.items()}
    if evidence and expected != {name: (row["size"], row["sha256"]) for name, row in evidence["plans"].items()}:
        raise ValueError("plan modifié entre attestation et copie, aucun manifeste signé")
    subprocess.run([sys.executable, str(TOOL), "create", "--tag", metadata["tag"], "--out", str(out),
                    *(f"{name}={path}" for name, path in sorted(associations.items()))], check=True)
    manifest = out / "plans.toml"
    with manifest.open("rb") as stream:
        entries = tomllib.load(stream)["plan"]
    if {entry["name"]: (entry["size"], entry["sha256"]) for entry in entries} != expected:
        raise ValueError("les plans copiés ne correspondent plus aux reçus locaux : aucun manifeste signé")
    signature = subprocess.check_output(["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", str(key),
                                        "-in", str(manifest)])
    if len(signature) != 64:
        raise ValueError("signature de test non Ed25519")
    (out / "plans.toml.sig").write_text(signature.hex() + "\n", encoding="ascii")
    if evidence:
        write_json(provenance, evidence)
    write_json(association_file, {name: str(path) for name, path in associations.items()})
    return associations


def consumer_bin(work, tag, metadata, bundle=None, alter=None, alter_name=None):
    bindir = work / "runs" / tag / "bin"
    bindir.mkdir()
    for name in ("kirari", "kirari_backend_tensorrt.so", "kirari_backend_vulkan.so"):
        # Liens physiques entre copies privées, jamais vers le build normal ; le module garde le chemin
        # du paquet choisi. Le constructeur n'est ni copié, ni lié, dans ces cas.
        os.link(work / "producer-bin" / name, bindir / name)
    if bundle is not None:
        dest = bindir / "prebuilt"
        subprocess.run([sys.executable, str(TOOL), "stage", "--tag", metadata["tag"], "--source",
                        str(bundle), "--out", str(dest)], check=True)
        if alter == "plan":
            plans = sorted(dest.glob("*.engine"))
            if alter_name is not None:
                plans = [path for path in plans if path.name == alter_name]
            if len(plans) != 1:
                raise ValueError("l'essai d'altération ciblé demande exactement un plan")
            with plans[0].open("r+b") as stream:
                byte = stream.read(1)
                stream.seek(0)
                stream.write(bytes([byte[0] ^ 1]))  # même taille, manifeste/signature inchangés
        elif alter == "signature":
            sig = dest / "plans.toml.sig"
            text = sig.read_text(encoding="ascii")
            sig.write_text(("0" if text[0] != "0" else "1") + text[1:], encoding="ascii")
    if (bindir / "trtexec").exists():
        raise ValueError("le constructeur ne doit pas être livré aux consommateurs")
    return bindir


def first_frame(stats, start_us, end_us):
    with stats.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    fresh = [row for row in rows if row["fresh"] == "1"]
    if len(fresh) < 2:
        raise ValueError(f"lecture de moins de deux images neuves : {stats}")
    first = min(int(row["host_us"]) for row in fresh)
    if not start_us <= first <= end_us:
        raise ValueError("horloges MONOTONIC du banc et du lecteur non comparables")
    ids = {row["present_id"] for row in fresh if row["present_id"] != "0"}
    visible = [int(row["visible_us"]) for row in rows if row["feedback_id"] in ids and
               start_us <= int(row["visible_us"]) <= end_us]
    return {"fresh": len(fresh), "first_submission_ms": (first - start_us) / 1000,
            "first_visible_ms": (min(visible) - start_us) / 1000 if visible else None,
            "confirmed_fresh_ids": len({row["feedback_id"] for row in rows if row["feedback_id"] in ids and
                                        start_us <= int(row["visible_us"]) <= end_us}),
            "process_ms": (end_us - start_us) / 1000}


def player_command(args, case, bindir, tag, allow_build, expect_trt):
    settings = case / f"settings-{tag}"
    stats, bench = case / f"{tag}.tsv", case / f"{tag}.toml"
    command = [str(bindir / "kirari"), "play", str(args.video.resolve()), "--debug", "--mute", "--no-resume",
               "--rife=0", "--sdr", "--no-scene-map", "--no-span-native", "--no-span-reuse", "--no-span-tiles",
               f"--window={args.window}", f"--present={args.present}", f"--work-height={args.height}",
               f"--start={args.start}", f"--seconds={args.seconds}", f"--data-dir={settings}",
               f"--model={args.model.resolve()}", f"--stats={stats}"]
    if expect_trt:
        command.append(f"--bench-out={bench}")
    if not allow_build:
        command.append("--trt-cache-only")
    return command


def read_trt_bench(bench, height):
    with bench.open("rb") as stream:
        reading = tomllib.load(stream)
    if reading.get("engine", "").lower() != "tensorrt" or reading.get("span_variant") != "FP16":
        raise ValueError(f"SPAN TensorRT FP16 non confirmé : {bench}")
    if reading.get("work_height") != height or not any(
            stage["name"] == "rôle agrandissement" and stage["count"] > 0 for stage in reading.get("gpu_stage", [])):
        raise ValueError(f"taille de travail ou exécution GPU SPAN non confirmée : {bench}")
    return reading


def read_tsv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def resume_producer(args, work, producer):
    """Valide un producteur terminé sans le relancer et sans modifier ses artefacts."""
    log = producer / "producer.log"
    stats = producer / "producer.tsv"
    bench = producer / "producer.toml"
    command_file = producer / "producer.command.json"
    screen = producer / "producer.screen.tsv"
    timing = producer / "producer.launch.json"
    cache = producer / "profil/.cache/kirari/engines"
    for path in (log, stats, bench, command_file):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"preuve du producteur absente ou liée : {path}")
    command = json.loads(command_file.read_text(encoding="utf-8"))
    if command != player_command(args, producer, work / "producer-bin", "producer", True, True):
        raise ValueError("les arguments de reprise diffèrent de la commande du producteur")
    reading = read_trt_bench(bench, args.height)
    text = log.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"\[app\] \[info\] fermeture : \d+ ms", text):
        raise ValueError("fermeture normale du producteur non journalisée")
    finished = re.search(r"fin : (\d+) images neuves, (\d+) présentations", text)
    if not finished or tuple(map(int, finished.groups())) != (reading["new_frames"], reading["presents"]):
        raise ValueError("fin de lecture et compteurs du banc producteur incohérents")
    associations = portable_associations(log, cache)
    if len(associations) != 1 or set(cache.glob("aji-v3-*.engine")) != set(associations.values()):
        raise ValueError("la recette SPAN isolée doit avoir exactement le plan produit dans son cache")
    for path in associations.values():
        if f"construction de {path.name}" not in text or f"moteur SPAN {path.name}" not in text:
            raise ValueError("construction ou adoption SPAN non confirmée dans le journal du producteur")
        build_log = Path(str(path) + ".build.log")
        if build_log.is_symlink() or not build_log.is_file():
            raise ValueError(f"journal de construction absent ou lié : {build_log}")
        built = build_log.read_text(encoding="utf-8", errors="replace")
        if ("PASSED TensorRT.trtexec" not in built or "[kirari] trtexec : code 0" not in built or
                f"--onnx={args.model.resolve()}" not in built):
            raise ValueError("construction réelle réussie du modèle demandé non confirmée")
        inspector = json.loads(Path(str(path) + ".layers.json").read_text(encoding="utf-8"))
        if not inspector.get("Layers"):
            raise ValueError("rapport Engine Inspector du producteur sans couches")

    rows = read_tsv(stats)
    if len(rows) != reading["presents"] or sum(row["fresh"] == "1" for row in rows) != reading["new_frames"]:
        raise ValueError("stats TSV et compteurs du banc producteur incohérents")
    screen_times = []
    if screen.is_file() and not screen.is_symlink():
        screen_times = [int(row["presented_us"]) for row in read_tsv(screen)]
    feedback = re.search(r"présentation : niveau [^,\n]+, (\d+) présentées, (\d+) revenues", text)
    if (not feedback or int(feedback[2]) != len(screen_times) or
            any(stamp <= 0 for stamp in screen_times)):
        raise ValueError("retours d'écran du producteur non concordants avec le journal")
    if timing.is_file() and not timing.is_symlink():
        stamps = json.loads(timing.read_text(encoding="utf-8"))
        if stamps.get("completed") is not True:
            raise ValueError("le lancement du producteur n'est pas terminé")
        result = first_frame(stats, stamps["start_us"], stamps["end_us"])
    else:
        # L'ancien pilote avait calculé l'instant de lancement en mémoire seulement ; ne pas le recréer
        # à partir de dates de fichiers. Les retours d'écran donnent un repère monotone distinct.
        host_times = [int(row["host_us"]) for row in rows]
        baseline = min(screen_times) if screen_times else min(host_times)
        relative = first_frame(stats, baseline, max(host_times + screen_times))
        result = {**relative, "first_submission_ms": None, "first_visible_ms": None, "process_ms": None,
                  "first_screen_to_submission_ms": relative["first_submission_ms"] if screen_times else None,
                  "first_screen_to_visible_ms": relative["first_visible_ms"] if screen_times else None}
    if args.require_feedback and (not screen_times or result["confirmed_fresh_ids"] <= 0):
        raise ValueError("aucune nouvelle image confirmée à l'écran pour le producteur")
    result.update(tag="producer", resumed=True, log=str(log), stats=str(stats), cache=str(cache),
                  gpu=reading["gpu"], engine=reading["engine"], screen_feedback_count=len(screen_times),
                  producer_evidence_sha256={path.name: sha(path) for path in (log, stats, bench, command_file, screen)
                                            if path.is_file()},
                  plans={path.name: sha(path) for path in associations.values()})
    return result, log, cache


def play_case(args, case, bindir, tag, allow_build, expect_trt, revoked_key=None):
    settings = case / f"settings-{tag}"
    configuration(settings, "tensorrt")
    with (settings / "play.toml").open("a", encoding="utf-8") as stream:
        stream.write('\n[updates]\nmode = "never"\n')
    env = player_environment(case)
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    if revoked_key is not None:
        state = Path(env["XDG_DATA_HOME"]) / "kirari/update.toml"
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(f'revoked_keys = ["{revoked_key}"]\n', encoding="ascii")
    cache = Path(env["XDG_CACHE_HOME"]) / "kirari/engines"
    log, stats, bench = (case / f"{tag}.{ext}" for ext in ("log", "tsv", "toml"))
    command = player_command(args, case, bindir, tag, allow_build, expect_trt)
    write_json(case / f"{tag}.command.json", command)
    print(f"GPU : {tag}", flush=True)
    start_us = time.monotonic_ns() // 1000
    timing = case / f"{tag}.launch.json"
    write_json(timing, {"start_us": start_us, "completed": False})
    player_run(command, log, args.timeout, env)
    end_us = time.monotonic_ns() // 1000
    write_json(timing, {"start_us": start_us, "end_us": end_us, "completed": True})
    result = first_frame(stats, start_us, end_us)
    result.update(tag=tag, log=str(log), stats=str(stats), cache=str(cache))
    text = log.read_text(encoding="utf-8", errors="replace")
    if not allow_build and ("construction de aji-v3-" in text or list(cache.glob("*.build.log"))):
        raise ValueError(f"constructeur lancé en cache seul : {log}")
    if not allow_build and "constructeur désactivé" not in text:
        raise ValueError(f"mode cache seul non confirmé : {log}")
    if expect_trt:
        reading = read_trt_bench(bench, args.height)
        result["gpu"] = reading.get("gpu")
        result["engine"] = reading.get("engine")
    elif "SPAN : refusé, lecture sans lui" not in text:
        raise ValueError(f"repli de lecture sans le plan TensorRT non confirmé : {log}")
    if args.require_feedback and result["first_visible_ms"] is None:
        raise ValueError(f"première image confirmée indisponible : {stats}")
    return result, text, log, cache


def run_matrix(args):
    work, metadata, _ = prepared(args.work)
    if not args.video.is_file() or not args.model.is_file():
        raise ValueError("vidéo ou modèle absent")
    runs = work / "runs"
    producer = runs / "producer"
    resumed = None
    if args.resume:
        if (runs.is_symlink() or producer.is_symlink() or not producer.is_dir() or
                set(path.name for path in runs.iterdir()) != {"producer"} or
                any((work / name).exists() for name in ("prebuilt-test", "resultats.json"))):
            raise ValueError("reprise autorisée seulement après un producteur terminé et avant toute fabrication/import")
        resumed = resume_producer(args, work, producer)
        if args.validate_only:
            print(json.dumps(resumed[0], indent=2, ensure_ascii=False))
            return
    else:
        runs.mkdir()  # session neuve, pas de réemploi silencieux d'un profil
    results = []

    def record(result):
        results.append(result)
        write_json(work / "resultats.json", results)

    with essai_exclusif():
        if resumed:
            result, log, cache = resumed
        else:
            producer.mkdir()
            result, _, log, cache = play_case(args, producer, work / "producer-bin", "producer", True, True)
        associations = manufacture(work, log, cache, work / "prebuilt-test")
        if len(associations) != 1:
            raise ValueError("la recette SPAN isolée doit produire exactement un plan")
        expected = {path.name: sha(path) for path in associations.values()}
        result["plans"] = expected
        record(result)
        for tag, alter, require in (("signed", None, "plan préconstruit"),
                                    ("altered-plan", "plan", "SHA-256 du plan préconstruit faux"),
                                    ("bad-signature", "signature", "signature du manifeste des plans absente ou fausse"),
                                    ("revoked", None, "signature du manifeste des plans absente ou fausse"),
                                    ("absent", None, "plan TensorRT absent ou invalide")):
            folder = runs / tag
            folder.mkdir()
            bindir = consumer_bin(work, tag, metadata, None if tag == "absent" else work / "prebuilt-test", alter)
            result, text, _, cache = play_case(args, folder, bindir, tag, False, tag == "signed",
                                               metadata["public_key"] if tag == "revoked" else None)
            if require not in text:
                raise ValueError(f"raison attendue de {tag} non journalisée : {require}")
            actual = {path.name: sha(path) for path in cache.glob("aji-v3-*.engine")}
            if tag == "signed":
                if not re.search(r"plan préconstruit kirari-prebuilt-v1-[0-9a-f]{64}\.engine validé", text) or actual != expected:
                    raise ValueError("plan signé non validé ou cache local différent du producteur")
                result["plans"] = actual
                record(result)
                result, text, _, cache = play_case(args, folder, bindir, "warm", False, True)
                if "plan préconstruit" in text or "moteur en cache aji-v3-" not in text:
                    raise ValueError("cache local chaud non prioritaire")
                if {path.name: sha(path) for path in cache.glob("aji-v3-*.engine")} != expected:
                    raise ValueError("cache local chaud modifié")
                record(result)
            else:
                if actual:
                    raise ValueError(f"un plan non autorisé est devenu local : {tag}")
                record(result)
    print(f"Résultats : {work / 'resultats.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    setup = commands.add_parser("prepare", help="compile/lien CPU isolés à partir du build normal terminé")
    setup.add_argument("--build", type=Path, required=True)
    setup.set_defaults(action=prepare)
    bundle = commands.add_parser("bundle", help="signe seulement avec la clé de test un journal de fabrication")
    bundle.add_argument("--log", type=Path, required=True)
    bundle.add_argument("--cache", type=Path, required=True)
    bundle.add_argument("--out", type=Path, required=True)
    bundle.add_argument("--strict-provenance", action="store_true",
                        help="exige le journal constructeur du même cache et la publication horodatée correspondante")
    bundle.set_defaults(action=lambda args: manufacture(args.work, args.log, args.cache, args.out,
                                                        args.strict_provenance))
    audit = commands.add_parser("audit", help="atteste en CPU des plans déjà construits, sans signer")
    audit.add_argument("--log", type=Path, required=True)
    audit.add_argument("--cache", type=Path, required=True)
    audit.set_defaults(action=lambda args: print(json.dumps(attested_associations(args.log, args.cache),
                                                           indent=2, ensure_ascii=False)))
    inventory = commands.add_parser("inventory", help="recense les reçus de cache, sans attestation ni signature")
    inventory.add_argument("--cache", type=Path, required=True)
    inventory.set_defaults(action=lambda args: print(json.dumps(cache_inventory(args.cache), indent=2,
                                                               ensure_ascii=False)))
    gpu = commands.add_parser("run", help="exécute la matrice GPU séquentielle, sur le verrou commun")
    resume = commands.add_parser("resume", help="reprend explicitement un producteur terminé, sans le relancer")
    resume.add_argument("--validate-only", action="store_true", help="vérifie les preuves CPU, sans fabriquer ni lancer le GPU")
    for command in (gpu, resume):
        command.add_argument("--video", type=Path, required=True)
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--height", type=int, default=720)
        command.add_argument("--seconds", type=float, default=3.0)
        command.add_argument("--start", type=float, default=0.0)
        command.add_argument("--window", default="1280x720")
        command.add_argument("--present", choices=("auto", "wayland", "wait", "open"), default="wayland")
        command.add_argument("--require-feedback", action="store_true")
        command.add_argument("--timeout", type=int, default=1200)
        command.set_defaults(action=run_matrix, resume=command is resume)
    for command in (setup, bundle, gpu, resume):
        command.add_argument("--work", type=Path, required=True, help="dossier privé neuf/ préparé sous /tmp")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        args.action(args)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        print(f"qualification interrompue : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
