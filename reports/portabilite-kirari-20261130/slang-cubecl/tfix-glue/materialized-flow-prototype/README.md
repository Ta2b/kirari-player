# Colle TemporalFix : flot FP16 matérialisé avant le warp

## Défaut attribué

Le test `gpu-blocks-authorized-v1/22x18-half-planar-x2` est rouge (233 codes sur 39936), après X0/X1
exacts. Une seule capture diagnostique autorisée (`gpu-blocks-x2-attribution-v1`) reproduit le même
SHA `994471e142f78c32a5bab1e34b1f151d74f213bef72a9f31972e87b609db3373`. Elle conserve les 79872
octets du résultat et les coordonnées : tous les défauts sont dans les sept canaux warp (3–5,
10–13), aucun dans le flot c24/25, attributs ou hors X2. Max absolu 0,00244140625.

`../diagnose_blocks_unrounded.py` reproduit intégralement les 233 codes, le SHA et le brut GPU en
appliquant au warp le flot FP32 **sans** arrondir en FP16, le reste de la zone identique. Le couple
`packHalf2x16`→`unpackHalf2x16` sans stockage de `flow()` a donc le comportement d'une identité
numérique dans cette compilation GPU. Le pilote est une explication probable, pas un SASS inspecté.
La scalarisation CPU des adresses et les autres hypothèses (ratios ±3 ULP, FMA, résiduel, arrondi
intermédiaire, ordre des taps) ne reproduisent pas ce défaut. Le seuil bit-exact reste inchangé.

## Correctif privé

1. `tfix_flow.comp` calcule seulement les deux flots de chaque support et les écrit **FP16** dans
   c24/25 de X1/X2 déjà alloué, sans nouveau tampon. Il emploie le même `prev()`/résiduel extrait
   sans changement dans `blocks_prev.glsl`.
2. Le lanceur utilise la même suite de dispatchs et barrière de `Network::dispatch` :
   COMPUTE_SHADER/SHADER_WRITE → COMPUTE_SHADER/SHADER_READ|WRITE entre chaque passage.
3. Le `tfix_glue` lit c24/25 depuis la mémoire, et saute strictement ces paires de codes (aucune
   écriture pendant les lectures). Les autres canaux, warp, attributs et padding restent inchangés.

Planar : c24 démarre à `24*plane`, toujours pair même si `plane` est impair ; les deux canaux
contigus constituent `2*plane` codes, donc aucune paire ne chevauche un autre canal. Native :
deux paires [23,24] et [25,26] n'existent pas, car stride32 et c24 pairs ; [24,25] sont une paire
par pixel. Les offsets de zone sont alignés 256 octets et la paire unique n'alias ni Y précédent,
ni X1 résiduel. Le lanceur refuse les alignements incompatibles.

Le coût doit être mesuré dans la vraie chaîne. Déduction : pour chaque appui/pixel, l'ancien
calcul potentiel du flot est 2 composantes de sortie + 7 canaux warp×2 recomputations, soit 16
évaluations `prev` → 2. Les neuf attributs n'évoluent pas. Un dispatch+barrière supplémentaires
par bloc X1/X2, jusqu'à 28 octets de relecture FP16 par pixel/appui hors effet cache, aucune
allocation ou écriture finale supplémentaire. Pour réseau 960×540, X1+X2 cela représente
972000 pixels/appuis et ~27,2 Mo de lectures potentielles ; pas de promesse de gain.

`materialized-flow.delta.patch` (SHA
`c1565beb8ba4f0cab7423df42584d6302133435bd400775ec2652834ccb5562e`) ne concerne que cette copie.
L'ancien prototype, ses résultats, sources de production et oracle `blocks_fixture.py` restent intacts.

## Preuves CPU

`cpu_contract.py` reconstruit indépendamment les sorties à partir des véritables adresses packed
et zone, matérialise les codes du flot, les relit et calcule les sept warps, puis écrit seulement
les paires non-flot. Comparaison de la zone entière : **36/36**, dont 16 formes à plan impair,
32952 paires de flot vérifiées, ABIs planar/native et modes half/full. Vérification d'alignement,
non-recouvrement Y/X1 et bornes sur 32 formes larges jusqu'à 1920×1080 sans allocations élevées.
Les trois reçus d'anciennes fixtures GPU restent byte-identiques. `cpu-contract.json` liste les SHA.

Compilation C++ `-O2 -Wall -Wextra -Werror`; `glslangValidator`/`spirv-val` Vulkan1.2 sur les deux
nouveaux shaders. Le SPIR-V de `flow()` dans la colle appelle `zone_read` sans `prev` ni pack;
le shader d'écriture contient `PackHalf2x16` et `OpStore`; capacité `Shader` seule, `NoContraction`
conservé. Première et seed SPIR-V byte-identiques. Le `OpFDiv` des Resize bloc demeure
volontairement inchangé dans cette variante : l'attribution de X2 est exclusivement le stockage
du flot, et l'ancien défaut des ratios a été isolé séparément sur la pyramide.

```sh
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/materialized-flow-prototype"
for s in tfix_flow tfix_glue; do
  glslangValidator -V --target-env vulkan1.2 -I"$d" -o "$d/$s.spv" "$d/$s.comp" &&
    spirv-val --target-env vulkan1.2 "$d/$s.spv" || exit 1
done
g++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers -I"$PWD/src" \
    -I/home/ta2b/Documents/AnimeJaNai-AutoHDR/vulkan-headers/include "$d/blocks_probe.cpp" \
    -l:libvulkan.so.1 -o "$d/blocks_probe"
OPENBLAS_NUM_THREADS=1 python -B "$d/qualify.py" # CPU
# Nouvelle réservation RTX explicite ; 36 cas, défaut 12, seuil bit-exact, brut synthétique si rouge :
OPENBLAS_NUM_THREADS=1 python -B "$d/qualify.py" --local-authorized --full-matrix --out "$d/gpu-quality-v1"
```

## Intégration future S1, pas encore réalisée

Après réussite de la colle, compléter un **nouvel** assemblage isolé `window-vulkan` : fournir les
ratios host de pyramide `host-ratio-prototype`, enregistrer `tfix_flow` avant `tfix_glue` à X1/X2
dans la même instance/device/queue, avec les mêmes buffers et barrières. Pour le backend privé à
sept vues indépendantes, adapter le nouveau shader à leur common, que le flot ne lit pas (seule
zone Y/X1), ajouter au catalogue SPIR-V, à la séquence de recordings et à l'identité de cache;
garder les refus avant première soumission, ownership/offsets, fallback no-SPAN et guards existants.
Puis exécuter les vraies fenêtres S1 52 dB et le lecteur diagnostic. Aucune qualification GPU
de ce correctif, aucune promotion ni modification des anciens binaires n'est revendiquée ici.
