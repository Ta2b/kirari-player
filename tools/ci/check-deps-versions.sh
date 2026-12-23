#!/usr/bin/env bash
# Dependency versions are kept in step by hand across three lists: the Linux prefix
# (tools/deps/linux-from-source.sh), the macOS prefix (tools/deps/macos-from-source.sh) and the repository's
# vcpkg ports (ports/ and vcpkg.json, Windows). This check refuses that they drift apart for what the
# repository pins itself: a dependency shared by both scripts has the same reference and the same commit
# there, and libplacebo and libass have their port's commit. What the three platforms take elsewhere (apt,
# Homebrew, vcpkg's baseline: dav1d, lcms2, shaderc, FriBidi, FreeType, HarfBuzz) is not checked here:
# cmake/Dependencies.cmake says so.
set -euo pipefail
cd "$(dirname "$0")/../.."
bad=0
deps_of() { sed -n 's/^  "\([a-z0-9+-]* https[^"]*\)"$/\1/p' "$1"; }
while read -r name url ref commit; do
  other="$(deps_of tools/deps/macos-from-source.sh | awk -v n="$name" '$1 == n {print $3, $4}')"
  [[ -z "$other" || "$other" == "$ref $commit" ]] && continue
  # macOS is set aside (no longer built by CI or releases): a drift is reported without blocking.
  echo "::warning::$name: $ref $commit on Linux, $other on macOS (macOS set aside: not blocking)" >&2
done < <(deps_of tools/deps/linux-from-source.sh)
for port in libplacebo libass; do
  commit="$(deps_of tools/deps/linux-from-source.sh | awk -v n="$port" '$1 == n {print $4}')"
  if ! grep -q "REF $commit" "ports/$port/portfile.cmake"; then
    echo "$port: the vcpkg port (ports/$port/portfile.cmake) is not at commit $commit of the Linux prefix" >&2
    bad=1
  fi
done
# Windows: vcpkg.json pins through "overrides" each dependency DEPS pins, at the same version. Without that, a
# refreshed "builtin-baseline" would change FFmpeg, SDL3 or the Vulkan headers on Windows without Linux CI
# seeing it (Windows HDR depends on SDL, decoding on FFmpeg).
if ! python3 - "$(deps_of tools/deps/linux-from-source.sh)" <<'PY'
import json, re, sys
deps = {}
for line in sys.argv[1].splitlines():
    name, _url, ref, _commit = line.split()
    deps[name] = re.sub(r"^(release-|v|n)", "", ref)
overrides = {o["name"]: o for o in json.load(open("vcpkg.json")).get("overrides", [])}
# The dependencies of vcpkg.json that DEPS pins too, with the name vcpkg gives them.
wanted = {"ffmpeg": "ffmpeg", "sdl3": "sdl3", "spdlog": "spdlog", "tomlplusplus": "tomlplusplus",
          "imgui": "imgui", "vulkan-headers": "vulkan-headers"}
bad = False
for vcpkg_name, deps_name in wanted.items():
    expected = deps[deps_name]
    got = overrides.get(vcpkg_name, {}).get("version")
    # vcpkg writes the Vulkan headers with four fields (1.4.363.0) where the tag has three.
    if got is None or (got != expected and got != expected + ".0"):
        print(f"{vcpkg_name}: vcpkg.json overrides = {got}, tools/deps/linux-from-source.sh = {expected}", file=sys.stderr)
        bad = True
# NVIDIA's headers: the SDK version (three fields) sets the driver NVENC asks for (linux-from-source.sh); the
# fourth is the headers' own revision, and vcpkg does not carry each of them.
def sdk(version):
    return (version or "").split(".")[:3]
got = overrides.get("ffnvcodec", {}).get("version")
if sdk(got) != sdk(deps["nv-codec-headers"]):
    print(f"ffnvcodec: vcpkg.json overrides = {got}, tools/deps/linux-from-source.sh = {deps['nv-codec-headers']}",
          file=sys.stderr)
    bad = True
# A local port takes precedence over the manifest's override. Keep both spdlog references aligned.
spdlog = json.load(open("ports/spdlog/vcpkg.json"))
pin = overrides.get("spdlog", {})
if (spdlog["version-semver"], spdlog.get("port-version", 0)) != (pin.get("version"), pin.get("port-version", 0)):
    print("spdlog: ports/spdlog/vcpkg.json and the Windows override do not pin the same version", file=sys.stderr)
    bad = True
sys.exit(1 if bad else 0)
PY
then
  bad=1
fi
# libplacebo: the port's version and the minimum required at configure time follow the tag.
tag="$(deps_of tools/deps/linux-from-source.sh | awk '$1 == "libplacebo" {print $3}')"
version="${tag#v}"
grep -q "\"version\": \"$version\"" ports/libplacebo/vcpkg.json || {
  echo "libplacebo: ports/libplacebo/vcpkg.json is not at version $version" >&2
  bad=1
}
grep -q "libplacebo>=${version%.*}" cmake/Dependencies.cmake || {
  echo "libplacebo: cmake/Dependencies.cmake does not require libplacebo>=${version%.*}" >&2
  bad=1
}
# cmake/Dependencies.cmake: the find_package minimums and the ImGui version it expects follow DEPS.
dep_version() { deps_of tools/deps/linux-from-source.sh | awk -v n="$1" '$1 == n {print $3}' | sed -E 's/^(release-|v|n)//'; }
for pair in "tomlplusplus:tomlplusplus" "spdlog:spdlog" "SDL3:sdl3"; do
  package="${pair%%:*}" dep="${pair##*:}"
  have="$(dep_version "$dep")"
  want="$(sed -n -E "s/^find_package\($package ([0-9.]+) .*/\1/p" cmake/Dependencies.cmake)"
  # The minimum gives the first numbers of the pinned version, whole (3.4 or 3.4.20 for 3.4.20, not 3.4.2).
  if [[ -z "$want" || "$have." != "$want."* ]]; then
    echo "$package: cmake/Dependencies.cmake requires '$want', DEPS pins '$have'" >&2
    bad=1
  fi
done
libass="$(dep_version libass)"
grep -qF "libass>=$libass)" cmake/Dependencies.cmake || {
  echo "libass: cmake/Dependencies.cmake does not require libass>=$libass" >&2
  bad=1
}
imgui="$(sed -n 's/^set(KIRARI_IMGUI_VERSION_WANTED "\([0-9.]*\)").*/\1/p' cmake/Dependencies.cmake)"
[[ "$imgui" == "$(dep_version imgui)" ]] || {
  echo "imgui: cmake/Dependencies.cmake expects '$imgui', DEPS pins '$(dep_version imgui)'" >&2
  bad=1
}
# spdlog's two backported patches (ports/spdlog, Windows only): the files stay those of vcpkg's 1.17.0#1. The
# Linux prefix builds upstream 1.17.0 without them.
while read -r sum file; do
  echo "$sum  $file" | sha256sum -c --status - || { echo "$file: not the patch of vcpkg's spdlog 1.17.0#1" >&2; bad=1; }
done <<'SUMS'
3010a100f6f819ae2c1da79cd4da52f1d3764432d528deafb745e3cea73993d0 ports/spdlog/spdlog-backport-3541.patch
4f0be3aa4e0b877dbb020eb66083fe491063d3d6860ee57e72c8053dc752f19a ports/spdlog/spdlog-backport-3543.patch
SUMS
# meson: versions.env and the hashed requirements state the same version.
meson="$(sed -n 's/^MESON_VERSION=//p' tools/release/versions.env)"
grep -q "^meson==$meson " tools/ci/requirements/meson.txt || {
  echo "meson: tools/ci/requirements/meson.txt is not at version $meson of versions.env" >&2
  bad=1
}
((bad == 0)) && echo "dependencies: Linux, macOS and the repository's ports at the same references"
exit "$bad"
