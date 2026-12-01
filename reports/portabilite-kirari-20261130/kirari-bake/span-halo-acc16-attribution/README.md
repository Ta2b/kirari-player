# Attribution statique HALO Slang acc16

Le Slang acc16 mesuré perd 2,01 à 3,05 ms face au GLSL du même plan, à sortie 4K FP16 exacte. La différence la plus directement isolable dans les modules est la configuration de l'adressage. GLSL connaît les dimensions et les pas à la création du pipeline. Slang les lit comme push constants. Son SPIR-V comporte 72 sites de chargement correspondants dans la boucle du halo et dans l'épilogue déroulé. Une instruction statique ne donne ni son coût ni sa fréquence finale sur RTX. Le compilateur NVIDIA peut hoister des lectures uniformes ou choisir un encodage peu coûteux. [Témoin ABBA](../span-slang-halo-network/results-rtx.json)

Le candidat déplace exactement ces quatre valeurs vers les constantes de spécialisation `0=width`, `1=height`, `2=input_pitch`, `3=output_pitch`. Le moteur privé les remplit depuis chaque dispatch témoin. Les bindings, groupes, sous-groupes, accumulation, conversions, clamp et barrières du Slang restent identiques. Les 16 substitutions utilisent les tuples `960,540,64,64` pour 12 dispatchs, `960,540,256,64` pour 3 et `960,540,64,256` pour 1. Le prévol valide les constantes, les offsets et l'étendue des vues.

| Sites statiques dans le SPIR-V Slang | Push constants | Spécialisation |
|---|---:|---:|
| `OpLoad` | 110 | 38 |
| Dont chargements de push constants | 72 | 0 |
| MMA / lectures / écritures coopératives | 16 / 8 / 16 | 16 / 8 / 16 |
| `OpControlBarrier` | 34 | 34 |

Une hypothèse de barrière Slang supplémentaire ne ressort pas du témoin. GLSL applique une barrière d'exécution de sous-groupe aux deux frontières de l'épilogue avec une sémantique mémoire plus large que Slang, et ajoute une barrière mémoire avant de lire C. GLSL conserve par ailleurs des boucles d'épilogue là où Slang déroule les seize blocs à la compilation. L'effet éventuel sur les registres, les instructions machine et la latence reste distinct de l'hypothèse des push constants. [IR et décomptes](ir.json), [Règles de synchronisation Vulkan](https://docs.vulkan.org/spec/latest/chapters/synchronization.html).

## Reproduction CPU

```bash
r=reports/portabilite-kirari-20261130/kirari-bake
d="$r/span-halo-acc16-attribution"
b=build/kirari-bake/span-halo-acc16-attribution
n=build/kirari-bake/span-slang-halo-network
v=build/kirari-bake/vulkan-shared-models-release
p=build/kirari-bake/vulkan-shared-models-qualification-v1/reference-profile/cache/kirari/engines/vulkan

LD_LIBRARY_PATH="$PWD/build/rd-slang/usr/lib" python3 -B "$d/prepare.py" build/rd-slang/usr/bin/slangc "$n" \
  "$v/src/gpu/vulkan/backend/kirari_vk_backend_spirv/net_conv_coopmat_acc16.spv" "$b"
python3 -B "$b/build.py" "$v" "$b"
"$b/span_halo_network" --plan "$p"/*Balanced*f2a1ce6498adc70f.ajpvk "$n/halo-dense.spv" all
```

Le candidat et les trois modules gelés passent `spirv-val`. Le binaire reproduit les 36 dispatchs et vérifie que les 16 C1/C2 gardent le contrat du plan. Aucune exécution GPU dans ce volet. [Prévol des 16 dispatchs](full-cpu.plan)

Pour isoler l'effet si un créneau est attribué, comparer les deux modules Slang sur le même artefact acc16, l'un avec les push constants et l'autre avec les constantes de spécialisation. Exiger le SHA FP16 4K déjà admis avant tout chrono. Si le delta reste dans la variabilité du même ABBA, les lectures de push constants ne suffisent pas à expliquer les 2 à 3 ms.

## Variante de déroulage de l'épilogue

Une seconde variante garde les quatre constantes de spécialisation et remplace seulement les deux annotations `[ForceUnroll]` de l'épilogue par `[unroll]`. Le SPIR-V conserve deux `OpLoopMerge` annotés `Unroll` pour laisser le pilote choisir le déroulage. Les 16 MMA et les huit lectures coopératives du corps restent statiques. Les sites d'écriture coopérative passent de 16 à un et les sites de barrières de 34 à quatre. Les boucles réexécutent ces opérations pour chaque tuile. Le gain éventuel vient de la génération du code et reste à mesurer.

Reprendre la commande de préparation avec `--epilogue-driver-unroll` et un autre dossier de sortie. Le module `f9002f0ec32a…` et les trois tuples spécialisés passent la validation SPIR-V. Le binaire reproduit les 36 dispatchs et les 16 substitutions dans le prévol CPU. La première comparaison doit garder les constantes de spécialisation des deux côtés pour isoler le seul déroulage, après parité 4K.

Le banc résident existant accepte ces deux variantes avec `--precision acc16 --candidate-build "$b"`. Le reçu enregistre les empreintes exactes du binaire et du module avant leur qualification. En mode `--cpu-plan`, il ne fait que relire et valider les dispatchs.
