# Finition mouvement RIFE 4.25 en Slang

Le shader reprend la branche mouvement de `fused_finish` et de `finish::at`. À chaque pixel, il prend la parité `2*(y&1)+(x&1)` dans la sortie demi-résolution de B4, additionne les quatre incréments au flot X4, et applique la sigmoïde au cinquième canal. Il émet quatre plans de flot en unités pixel et un plan de masque, en FP16. Le warp RGB intervient en aval. [Noyau CUDA](../../../../src/gpu/cuda/backend/rife_fused_kernels.cu), [arithmétique CUDA partagée](../../../../src/gpu/cuda/backend/rife_finish.cuh).

## Liaison au runner

Le set 0 contient quatre `StorageBuffer` dans cet ordre. Les entrées sont en lecture seule et les sorties doivent être distinctes des entrées.

| Binding | Tenseur | Forme et rangement |
|---:|---|---|
| 0 | X4 | W×H. Canaux 24 à 27, ou canaux 0 à 3 pour le flot compact CUDA |
| 1 | Y4 | W/2×H/2. Les groupes de canaux 0–3, 4–7, 8–11, 12–15 et 16–19 contiennent chacun les quatre parités |
| 2 | Flot final | FP16, 4 plans avec un pas de plan en éléments `flow_cstep` |
| 3 | Masque final | FP16, les W×H valeurs à partir de l’offset du descripteur |

Pousser les neuf entiers non signés de [MotionParams](finish_motion_abi.h), soit 36 octets. Vérifier `ranges()` et les tailles des vues avant de soumettre. Les dimensions doivent être paires. Pour le stockage NCNN, mettre `pitch=0`, `pack=elempack` (1 ou 4) et `cstep` au pas de plan NCNN, en éléments **packés**. Pour le stockage par pixel CUDA, mettre `x_pitch=4` (flot compact) ou 32, `y_pitch=56`, et `x_pack=y_pack=1`. Les décalages de vues appartiennent aux descripteurs. Le shader ne touche pas au remplissage entre les plans de flot.

Avec le point d’entrée `main`, lancer `ceil(W/32) × ceil(H/8) × 1` groupes. Les quatre variantes compilent indépendamment les formats X et Y. Si un intermédiaire NCNN est en FP32, le shader arrondit les éléments lus à la frontière FP16 du CUDA avant de calculer en FP32. Les stores FP16 portent explicitement la décoration RTE. Les binaires SPIR-V 1.4 validés pour Vulkan 1.2 déclarent `StorageBuffer16BitAccess`, sans capacité d’arithmétique FP16 ou entière 16 bits. [Conversion FP16 Slang](https://docs.shader-slang.org/en/latest/external/core-module-reference/global-decls/packhalf2x16-4.html).

Pour les deux cas TensorRT B4 archivés, utiliser `finish-motion-x16-y16.spv`, X `pair-i/input.f16`, Y `pair-i/baseline/*.raw`, et les neuf mots `1920,1088,0,0,2088960,32,56,1,1`. Les entrées correspondent aux deux exécutions du plan TRT 11.5 HWC8. Leurs empreintes et celles des sorties CPU sont dans le [reçu](results-cpu.json).

## Compilation et contrôle CPU

Dix cas synthétiques exercent les quatre combinaisons de type, pack1 et pack4 avec pas rembourrés, les pitches CUDA et le flot compact. Deux paires capturées exercent le vrai profil 1920×1088, via les entrées et sorties brutes du bloc TensorRT B4. Le corps Slang compilé pour C++ a reproduit les 16 725 280 mots du flot face à l’oracle indépendant NumPy. Sur 4 181 320 valeurs du masque, 22 mots diffèrent de 1 ULP FP16 dans la seconde paire réelle. L’exponentielle CPU et celle de Vulkan ou de CUDA peuvent différer près d’un arrondi. Le contrôle n’établit pas la parité Vulkan ni la fidélité après le warp consommateur.

```bash
repo="$PWD"
proof="$repo/reports/portabilite-kirari-20261130/kirari-bake/rife-finish"
sdk="$repo/build/rd-slang/usr"
archive="$repo/build/chantier-nvidia/lot3-rife425-bloc4-trt115-tuner-20261128"
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"
work=$(mktemp -d)

bash "$proof/compile_shader.sh" "$sdk/bin/slangc" "$work" || exit
for x in 0 1; do
  for y in 0 1; do
    stem="$work/cpu-x$((32-16*x))-y$((32-16*y))"
    mkdir "$stem" || exit
    "$sdk/bin/slangc" "$proof/finish_motion.slang" -target cpp -fp-mode precise -entry main \
      "-DX_F16=$x" "-DY_F16=$y" -o "$stem/finish_cpu_generated.cpp" > "$stem/slang.log" 2>&1 || exit
    clang++ -O2 -Wall -Wextra -Werror -std=c++20 -ffp-contract=off "-DX_F16=$x" "-DY_F16=$y" \
      -isystem "$stem" -isystem "$sdk/include/shader-slang" "$proof/replay_cpu.cpp" -o "$stem/replay" || exit
  done
done
"$py" -B "$proof/verify_cpu.py" "$work" "$archive" "$work/results-cpu.json"
```

Versions locales Slang 2026.18.2 et NumPy 2.5.5. L’avertissement du compilateur sur `precise` concerne le rejeu C++ et la contraction d’opérations y est désactivée. Le SPIR-V a été validé statiquement. Aucun lancement GPU dans ce dossier.
