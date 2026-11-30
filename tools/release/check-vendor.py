#!/usr/bin/env python3
"""Surveille les fichiers de NVIDIA que le lecteur tire de pypi.nvidia.com (B51-16).

Les index nvidia-vendor/*.lock donnent, pour chaque [[vendor_file]], l'adresse d'une roue, la plage d'octets
(data_offset, packed_size) d'un fichier dans cette roue, sa taille et son SHA-256 une fois décompressé. Si NVIDIA retire
ou remplace une roue, toutes les releases passées perdent l'installation de TensorRT en même temps : ce script le voit
avant les utilisateurs.

  python3 tools/release/check-vendor.py tools/release/nvidia-vendor/*.lock

Chaque adresse est interrogée (HEAD) ; et, par index, le plus petit fichier de bibliothèque est relu par plage, décompressé et comparé
à sa taille et à son SHA-256 (les plus gros pèsent des centaines de Mo : un seul par index suffit à voir qu'une roue
a changé). Le constructeur exact est toujours contrôlé séparément (ZIP Windows, archive Debian Linux).
Code de sortie 1 au premier écart. --selftest essaie la lecture sans réseau.
"""
import hashlib
from pathlib import Path
import sys
import tomllib
import urllib.request
import zlib
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor_range import MAX_RANGE, read_response


# Coordonnées observées indépendamment dans les deux archives NVIDIA épinglées.
BUILDERS = {
    "linux": dict(id="tensorrt", platform="linux", name="trtexec", data_offset=0,
                  packed_size=903518, size=2747640, method="deb-trtexec",
                  url="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/libnvinfer-bin_11.5.0.63-1+cuda13.5_amd64.deb",
                  archive_sha256="6f29eaff8bfc658dd917c31701f09991e5fed6593781c32a9c5cbeb07a5289de",
                  sha256="af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85"),
    "windows": dict(id="tensorrt", platform="windows", name="trtexec.exe", data_offset=277928189,
                    packed_size=458969, size=1005680, method="deflate",
                    url="https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/11.5.0/zip/TensorRT-Enterprise-11.5.0.63-Windows-amd64-cuda-13.5-Release-external.zip",
                    sha256="1cedc1738d4af0f3b4a5b517d019476a89a5b37ded0a725f6304395f8df4433f"),
}


def read_entries(text):
    """Les tables [[vendor_file]] d'un index : une liste de dictionnaires clé -> valeur."""
    entries = tomllib.loads(text).get("vendor_file", [])
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("tables [[vendor_file]] invalides")
    return entries


def check_builder(entries, platform):
    expected = BUILDERS[platform]
    # Les locks fusionnés peuvent aussi porter le constructeur de l'autre plateforme.
    builders = [e for e in entries if e.get("platform") == platform and
                (e.get("name", "").lower() in ("trtexec", "trtexec.exe") or e.get("method") == "deb-trtexec")]
    if len(builders) != 1 or builders[0] != expected:
        return f"constructeur {expected['name']} absent ou différent du verrou NVIDIA exact ({platform})"
    return None


def check_release_lock(text, repo):
    """Contrat de l'index complet qui sera embarqué ou signé (sans réseau)."""
    document = tomllib.loads(text)
    entries = read_entries(text)
    engines = document.get("engine", [])
    if not isinstance(engines, list) or any(not isinstance(entry, dict) for entry in engines):
        raise ValueError("tables [[engine]] invalides")
    version_pins = [line.split("=", 1)[1] for line in (Path(__file__).resolve().parent / "versions.env").read_text(encoding="utf-8").splitlines()
                    if line.startswith("TENSORRT_LIBS_VERSION=")]
    if len(version_pins) != 1 or not version_pins[0]:
        raise ValueError("version TensorRT de production absente")
    # Vulkan est livré, pas téléchargé. Les moteurs de recherche et plateformes hors cible ne sont
    # jamais présents dans un index que la release publie ou signe.
    for entry in engines:
        if entry.get("id") != "tensorrt" or entry.get("platform") not in BUILDERS:
            raise ValueError(f"moteur hors production : {entry.get('id')} ({entry.get('platform')})")
        if entry.get("version") != version_pins[0]:
            raise ValueError(f"version du paquet TensorRT différente de celle épinglée : {entry.get('version')}")
    for entry in entries:
        if entry.get("id") != "tensorrt" or entry.get("platform") not in BUILDERS:
            raise ValueError(f"fichier vendor hors production : {entry.get('id')} ({entry.get('platform')})")
    platforms = {e.get("platform") for e in engines if e.get("id") == "tensorrt"}
    for platform in platforms:
        if platform not in BUILDERS:
            raise ValueError("plateforme TensorRT inconnue")
        if not any(e.get("platform") == platform for e in entries):
            raise ValueError(f"{platform} : aucun [[vendor_file]]")
        problem = check_builder(entries, platform)
        if problem:
            raise ValueError(problem)
    # Seul le bloc constructeur EXACT permet l'exception aux roues pypi.nvidia.com.
    for entry in entries:
        url = entry.get("url", "")
        if entry.get("platform") not in platforms:
            raise ValueError("fichier NVIDIA sans moteur TensorRT de sa plateforme")
        if entry not in BUILDERS.values() and not (isinstance(url, str) and url.startswith("https://pypi.nvidia.com/")):
            raise ValueError(f"liens hors du dépôt des releases : {url}")
    prefix = f"https://github.com/{repo}/releases/download/"
    for entry in engines:
        url = entry.get("url", "")
        if not isinstance(url, str) or not url.startswith(prefix):
            raise ValueError(f"liens hors du dépôt des releases : {url}")
    for platform in platforms:
        # La liste des artefacts vendor de la version a une source : le verrou épinglé du dépôt.
        reference = Path(__file__).resolve().parent / "nvidia-vendor" / f"tensorrt-{platform}-x64.lock"
        expected = read_entries(reference.read_text(encoding="utf-8"))
        actual = [entry for entry in entries if entry.get("platform") == platform and entry.get("id") == "tensorrt"]
        if len(actual) != len(expected) or any(entry not in expected for entry in actual) or any(entry not in actual for entry in expected):
            raise ValueError(f"{platform} : inventaire NVIDIA différent du verrou de production")


def check_range(entry, read_range):
    """Lit la plage du fichier, la décompresse et la compare ; rend un message d'écart, ou None."""
    start = int(entry["data_offset"])
    packed = int(entry["packed_size"])
    data = read_range(entry["url"], start, start + packed - 1)
    if len(data) != packed:
        return f"{entry['name']} : {len(data)} octets lus au lieu de {packed}"
    if entry.get("method") == "deb-trtexec":
        # L'empreinte de l'archive exacte scelle aussi le membre déjà inspecté et épinglé.
        if hashlib.sha256(data).hexdigest() != entry["archive_sha256"]:
            return f"{entry['name']} : SHA-256 de l'archive Debian différent de l'index"
        return None
    if entry.get("method") == "deflate":
        data = zlib.decompressobj(-15).decompress(data)
    if len(data) != int(entry["size"]):
        return f"{entry['name']} : {len(data)} octets décompressés au lieu de {entry['size']}"
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        return f"{entry['name']} : SHA-256 différent de l'index"
    return None


def http_range(url, first, last):
    if first < 0 or not 0 < last - first + 1 <= MAX_RANGE:
        raise ValueError("plage HTTP hors limites")
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return read_response(answer, first, last)


def http_head(url):
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as answer:
        return answer.status


def check_index(name, entries, read_range, head):
    """Les écarts d'un index (liste de messages) : une adresse qui ne répond plus, ou la plus petite plage qui a changé."""
    problems = []
    platforms = {e.get("platform") for e in entries if e.get("id") == "tensorrt"}
    for platform in sorted(platforms & BUILDERS.keys()):
        problem = check_builder(entries, platform)
        if problem:
            problems.append(f"{name} : {problem}")
    for url in sorted({e["url"] for e in entries}):
        try:
            if head(url) != 200:
                problems.append(f"{name} : {url} ne répond pas 200")
        except OSError as error:
            problems.append(f"{name} : {url} : {error}")
    if entries and not problems:
        selected = [e for e in entries if e.get("name") in ("trtexec", "trtexec.exe")]
        libraries = [e for e in entries if e not in selected]
        if libraries:
            selected.append(min(libraries, key=lambda e: int(e["packed_size"])))
        for entry in selected:
            try:
                problem = check_range(entry, read_range)
            except (OSError, ValueError, zlib.error) as error:
                problem = f"{entry['name']} : {error}"
            if problem:
                problems.append(f"{name} : {problem}")
    return problems


def selftest():
    payload = b"contenu d'essai " * 100
    packer = zlib.compressobj(wbits=-15)
    packed = packer.compress(payload) + packer.flush()
    wheel = b"x" * 10 + packed + b"y" * 10
    entry = {
        "url": "https://example.invalid/w.whl", "name": "f", "data_offset": "10", "packed_size": str(len(packed)),
        "size": str(len(payload)), "method": "deflate", "sha256": hashlib.sha256(payload).hexdigest(),
    }

    def reader(_url, first, last):
        return wheel[first:last + 1]

    assert check_range(entry, reader) is None
    assert "SHA-256" in check_range({**entry, "sha256": "0" * 64}, reader)
    assert "octets" in check_range({**entry, "size": "5"}, reader)
    text = "# x\n\n[[vendor_file]]\nid = \"tensorrt\"\nname = \"f\"\n"
    assert read_entries(text) == [{"id": "tensorrt", "name": "f"}]
    assert check_index("i", [entry], reader, lambda _u: 200) == []
    assert check_index("i", [entry], reader, lambda _u: 404) != []
    print("check-vendor : essai passé")


def main(paths):
    if len(paths) == 3 and paths[0] == "--release-lock":
        try:
            check_release_lock(Path(paths[2]).read_text(encoding="utf-8"), paths[1])
        except (OSError, ValueError, TypeError) as error:
            print(error, file=sys.stderr)
            return 1
        return 0
    if len(paths) == 3 and paths[0] == "--lock-only" and paths[1] in BUILDERS:
        try:
            problem = check_builder(read_entries(Path(paths[2]).read_text(encoding="utf-8")), paths[1])
        except (OSError, ValueError, TypeError) as error:
            problem = str(error)
        if problem:
            print(problem, file=sys.stderr)
            return 1
        return 0
    if paths == ["--selftest"]:
        selftest()
        return 0
    if not paths:
        print(__doc__)
        return 2
    problems = []
    for path in paths:
        with open(path, encoding="utf-8") as lock:
            entries = read_entries(lock.read())
        if not entries:
            problems.append(f"{path} : aucun [[vendor_file]]")
            continue
        problems += check_index(path, entries, http_range, http_head)
        print(f"{path} : {len(entries)} fichier(s) NVIDIA examinés")
    for problem in problems:
        print(f"::error::{problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
