#!/usr/bin/env bash
# Rejeu CPU uniquement. Les imports attendent un outil externe épinglé.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
python_bin="${KIRARI_PORTABLE_PYTHON:-/home/ta2b/.local/share/kirari-modelopt/venv/bin/python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

case "${2:-}" in
  synth) stem=synth; fixture=(); shape='[1,2,5,7]';;
  tfix) stem=tfix; fixture=(--fixture temporalfix-b2); shape='[1,26,270,480]';;
  span) stem=span; fixture=(--fixture span-c64-b4); shape='[1,64,540,960]';;
  rife) stem=rife; fixture=(--fixture rife425-b4); shape='[1,28,384,640]';;
  *) echo "Cas requis : synth|tfix|span|rife" >&2; exit 2;;
esac

case "${1:-}" in
  cpu-ncnn)
    runtime="${KIRARI_NCNN_RUNTIME:-$here/runtime-ncnn}"
    test -d "$runtime/ncnn"
    PYTHONPATH="$runtime" "$python_bin" -B "$here/probe.py" cpu ncnn \
      "$here/artifacts/$stem.f32.onnx" "$here/artifacts/$stem.ncnn.param" \
      --weights "$here/artifacts/$stem.ncnn.bin" "${fixture[@]}"
    ;;
  prepare-ncnn)
    # Un dossier neuf est exigé, les preuves originales ne sont jamais remplacées.
    converter="$(realpath "${3:?chemin du binaire PNNX}")"
    out="${4:?dossier neuf pour la conversion}"
    test -x "$converter"
    expected=4db234cb90a27dc15e04e0d0edf5706c7a488ab8e6235cf8c146c6ec80fd9355
    test "$(sha256sum "$converter" | cut -d' ' -f1)" = "$expected"
    mkdir "$out"
    out="$(realpath "$out")"
    if [ "$stem" = synth ]; then
      source="$out/synth.f16.onnx"
      "$python_bin" -B "$here/probe.py" synth "$source"
    else
      # Le script commun contrôle les empreintes originales avant lecture.
      "$python_bin" -B "$here/../fixture_oracle.py" >/dev/null
      case "$stem" in
        tfix) source="$root/reports/tfix-libaji033-20261130/partitions-half-derive/bloc2-batch1.onnx";;
        span) source="$root/build/chantier-nvidia/lot3-span-c64-block4-20261129/cpu/whole.onnx";;
        rife) source="$root/build/chantier-nvidia/upgrade-11.5-20261130/hardware-certified-isolated/tmp/kirari-rife-fused-test/rife_v4.25-fusion3-384x640-de0fb71ae50fe082-bloc4.onnx";;
      esac
    fi
    "$python_bin" -B "$here/probe.py" lift "$source" "$out/$stem.f32.onnx"
    cd "$out"
    "$converter" "$out/$stem.f32.onnx" "inputshape=${shape}f32" fp16=0 device=cpu \
      "pnnxparam=$stem.pnnx.param" "pnnxbin=$stem.pnnx.bin" "pnnxpy=$stem.pnnx.py" \
      "pnnxonnx=$stem.pnnx.onnx" "ncnnparam=$stem.ncnn.param" "ncnnbin=$stem.ncnn.bin" \
      "ncnnpy=$stem.ncnn.py"
    test -s "$stem.ncnn.param" && test -s "$stem.ncnn.bin"
    PYTHONPATH="${KIRARI_NCNN_RUNTIME:-$here/runtime-ncnn}" "$python_bin" -B "$here/probe.py" cpu ncnn \
      "$out/$stem.f32.onnx" "$out/$stem.ncnn.param" --weights "$out/$stem.ncnn.bin" "${fixture[@]}"
    ;;
  prepare-mnn)
    # Le runtime officiel est refusé localement par glibc : ne pas le contourner.
    # Le sous-ordre est prêt pour un paquet MNN correctement lié.
    runtime="${KIRARI_MNN_RUNTIME:-$here/runtime-mnn}"
    out="${3:?nouveau fichier .mnn}"
    test ! -e "$out"
    PYTHONPATH="$runtime" "$python_bin" -B -c 'import MNN, _tools, sys; _tools.mnnconvert(sys.argv)' \
      -f ONNX --modelFile "$here/artifacts/$stem.f32.onnx" --MNNModel "$out" --bizCode kirari-portable
    test -s "$out"
    PYTHONPATH="$runtime" "$python_bin" -B "$here/probe.py" cpu mnn \
      "$here/artifacts/$stem.f32.onnx" "$out" "${fixture[@]}"
    ;;
  source-mnn)
    scratch="$(realpath "${3:?scratch MNN source compilé}")"
    case "$scratch" in /dev/shm/kirari-mnn-source.*) ;; *) echo "scratch MNN inattendu" >&2; exit 2;; esac
    test "$(git -C "$scratch/src" rev-parse HEAD)" = 7e3c6fb5225d3ccf22807ee641332669df34650d
    build="$scratch/build"
    out="${4:?nouveau fichier .mnn}"
    hint="${5:-3}"
    case "$hint" in 0|3) ;; *) echo "Hint Winograd inconnu" >&2; exit 2;; esac
    test ! -e "$out"
    for elf in "$build/MNNConvert" "$build/libMNN.so" "$build/tools/converter/libMNNConvertDeps.so"; do
      test -f "$elf"
      test "$(readelf -W -l "$elf" | awk '/GNU_STACK/{print $7}')" = RW
    done
    while IFS= read -r -d '' elf; do
      test "$(readelf -W -l "$elf" | awk '/GNU_STACK/{print $7}')" = RW
    done < <(find "$build" -type f -name '*.so*' -print0)
    export LD_LIBRARY_PATH="$build:$build/tools/converter:$build/3rd_party/protobuf/cmake"
    export TMPDIR="$scratch/work-tmp"
    runner="$scratch/mnn_cpu"
    /usr/bin/c++ -std=c++23 -O2 -Wall -Wextra -Werror -isystem "$scratch/src/include" \
      "$here/mnn_cpu.cpp" -L"$build" -Wl,-rpath,"$build" \
      -Wl,--warn-execstack,--error-execstack -lMNN -o "$runner"
    test "$(readelf -W -l "$runner" | awk '/GNU_STACK/{print $7}')" = RW
    timeout 180 "$build/MNNConvert" -f ONNX --modelFile "$here/artifacts/$stem.f32.onnx" \
      --MNNModel "$out" --bizCode kirari-portable --optimizeLevel 1 >&2
    test -s "$out"
    timeout 180 "$python_bin" -B "$here/probe.py" mnn-cpp --runner "$runner" \
      --winograd-level "$hint" "$here/artifacts/$stem.f32.onnx" "$out" "${fixture[@]}"
    ;;
  qualify-vulkan)
    runner="$(realpath "${3:?chemin du lanceur C++ compilé}")"
    index="${4:?index confirmé du GPU}"
    vendor="${5:?vendor PCI}"
    name="${6:?nom exact du GPU}"
    precision="${7:-fp32}"
    case "$precision" in
      fp32) param="$here/artifacts/$stem.ncnn.param"; weights="$here/artifacts/$stem.ncnn.bin";;
      fp16-storage|fp16-arithmetic)
        # Le poids FP16 est qualifié hors GPU, avec preuve de conversion exacte.
        test "$stem" != synth
        "$python_bin" -B "$here/verify_fp16_weights.py" "$here/artifacts" "$stem" >/dev/null
        param="$here/artifacts/optimize_f16_trial/$stem.flag1.param"
        weights="$here/artifacts/optimize_f16_trial/$stem.flag1.bin"
        ;;
      *) echo "Précision inconnue" >&2; exit 2;;
    esac
    exec 9</run/user/1000/kirari-banc-zml-1000.lock
    flock -n -x 9 || { echo "Verrou GPU ZML occupé" >&2; exit 75; }
    exec 8<"$root/build/chantier-nvidia/rtx.lock"
    flock -n -x 8 || { echo "Verrou GPU RTX occupé" >&2; exit 75; }
    # Qualification seule : aucun chrono rapporté.
    timeout 180 "$python_bin" -B "$here/probe.py" vulkan-ncnn --require-gpu --runner "$runner" \
      --device-index "$index" --vendor "$vendor" --device-name "$name" --reps 0 --timeout 150 \
      --precision "$precision" "$here/artifacts/$stem.f32.onnx" "$param" \
      --weights "$weights" "${fixture[@]}"
    ;;
  qualify-mnn-vulkan)
    scratch="$(realpath "${3:?scratch MNN instrumenté}")"
    case "$scratch" in /dev/shm/kirari-mnn-source.*) ;; *) echo "scratch MNN inattendu" >&2; exit 2;; esac
    test "$stem" != synth
    index="${4:?index GPU confirmé}"
    vendor="${5:?vendor PCI}"
    name="${6:?nom exact GPU}"
    expected="${7:-49c4a7d56ecdabf69c61c9a5156d8a5e752580dab15e917e23a3d4eba07f659a}"
    lib="$scratch/build/libMNN.so"
    runner="$scratch/mnn_vulkan_audit"
    test "$(git -C "$scratch/src" rev-parse HEAD)" = 7e3c6fb5225d3ccf22807ee641332669df34650d
    git -C "$scratch/src" apply --reverse --check "$here/mnn-vulkan-dispatch-audit.patch"
    test "$(sha256sum "$lib" | cut -d' ' -f1)" = "$expected"
    for elf in "$lib" "$runner"; do
      test "$(readelf -W -l "$elf" | awk '/GNU_STACK/{print $7}')" = RW
    done
    exec 9</run/user/1000/kirari-banc-zml-1000.lock
    flock -n -x 9 || { echo "Verrou GPU ZML occupé" >&2; exit 75; }
    exec 8<"$root/build/chantier-nvidia/rtx.lock"
    flock -n -x 8 || { echo "Verrou GPU RTX occupé" >&2; exit 75; }
    timeout 240 "$python_bin" -B "$here/probe.py" mnn-vulkan --require-gpu \
      --runner "$runner" --audit-library "$lib" --audit-library-sha "$expected" \
      --device-index "$index" --vendor "$vendor" --device-name "$name" --timeout 180 \
      "$here/artifacts/$stem.f32.onnx" "$here/artifacts/mnn-buffer-source/$stem.mnn" "${fixture[@]}"
    ;;
  *) echo "Actions : cpu-ncnn|prepare-ncnn|prepare-mnn|source-mnn|qualify-vulkan|qualify-mnn-vulkan" >&2; exit 2;;
esac
