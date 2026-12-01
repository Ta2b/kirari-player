# SPAN Balanced C1/C2 avec le HALO direct de Kirari

Le CUDA porté emploie Winograd vertical et des accumulateurs FP16. Le premier Slang N16 reproduisait cette suite de produits dans un bloc de 16×2 pixels, 16 canaux de sortie et un seul sous-groupe. Le port Shared A élimine les répétitions de transformées entre canaux et entre prises voisines. Son bloc reste haut de deux lignes, stage les coefficients B pour chacune des 12 tranches et exécute 26 synchronisations de groupe pour ce bloc. Ensemble ces coûts expliquent le choix du HALO direct comme prochain essai. Les compteurs de code décrivent les opérations demandées au GPU. Leur coût individuel reste à mesurer. [Shared A](../span-native-coop-shared-a/README.md), [anciennes mesures N8/N16](../span-native-coop/README.md).

Le chemin Vulkan public B3/C1 RC11 emploie le tactique `coopmat {4,8,0,0,1}`. Il groupe 16×32 pixels et 64 canaux de sortie à 256 fils, deux fenêtres HALO vectorielles en alternance, une tranche CI16 et les poids B au format direct `[ky,kx,ci,co]`. Le port Slang reprend cette géométrie, le chargement `uint4`, l'ordre chunk puis tap, les accumulateurs FP32 et le biais avant ReLU. Les écritures ont leur arrondi FP16 RTE. Les barrières d'épilogue ne synchronisent que les voies qui se partagent la tuile C. [GLSL de référence](../../../../src/gpu/vulkan/shaders/net_conv_coopmat.glsl), [archives de la géométrie](../../slang-cubecl/fp16/vertical-wino/README.md).

| Par convolution 960×540 | N16 vertical | Shared A SG4 | HALO direct Slang |
|---|---:|---:|---:|
| Tuile spatiale et canaux de sortie | 16×2, N16 | 16×2, N64 | 16×32, N64 |
| Groupes de travail | 64 800 | 16 200 | 1 020 |
| Mémoire partagée par groupe | 28 672 o | 25 600 o | 47 360 o |
| Barrières de groupe par groupe | 26 | 26 | 5 |
| Fragments MMA, bords inclus | 3 110 400 | 3 110 400 | 4 700 160 |

Le port vertical N8/N16 prenait 1 020 et 711 ms sur le graphe contre 535–580 ms pour le scalaire. Sur un autre banc, le GLSL HALO direct a pris 0,806 ms par convolution à cette forme. Deux Winograd verticaux GLSL déjà testés prennent 0,833 et 0,862 ms. Les résultats du noyau et celui de 32,2 ms sur le réseau Vulkan répondent à des périmètres différents. Le test présent cherche à rejoindre le noyau HALO rapide sur données réelles tout en gardant un port Slang. Les 80 appels C1/C2 du graphe CUDA bandé ou les 16 convolutions entières correspondantes comptent les opérations accessibles à ce chantier. Le temps de ce sous-ensemble dans le réseau Vulkan borne le gain possible. [Mesures HALO et Winograd](../../slang-cubecl/span-qualification/README.md).

## Préparation et contrôles CPU

```bash
r=reports/portabilite-kirari-20261130/kirari-bake
d="$r/span-slang-halo-direct"
b=build/kirari-bake/span-slang-halo-direct
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"
m=build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx
c=build/chantier-nvidia/graph-recipe-probe/span-vulkan-replay-v1/auto-full-b128

bash "$d/compile.sh" build/rd-slang/usr /home/ta2b/ajp-deps-main/include "$b"
python3 -B "$d/check_indices.py"
OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' "$py" -B "$d/fixture.py" "$m" "$c" odd "$b/odd"
OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' "$py" -B "$d/fixture.py" "$m" "$c" real "$b/real"
```

Slang et le harnais hôte compilent avec avertissements fatals, SPIR-V passe `spirv-val` Vulkan 1.2. Le désassemblage confirme les 16 MMA statiques par prise sans tableau local d'accumulateurs, le chargement A de pas deux `uint4`, le chargement B de pas 64 demi-flottants et les barrières de portées distinctes. Les indices du HALO, des filtres et de chaque écriture unique passent pour 17×13 et 960×540. Un essai post-traitement `spirv-opt --loop-unroll` a produit un identifiant SPIR-V indéfini. Le candidat utilise le déroulage Slang `ForceUnroll` validé. [IR](static-ir.json), [indices](indices.json).

Les entrées viennent de la frontière ONNX de B3/C1 d'un même film NCHW authentifié. La petite forme est dérivée d'une découpe au PTS du témoin. Les poids C1/C2 viennent de l'ONNX et sont comparés aux dumps CUDA. L'oracle indépendant calcule les deux convolutions directes en FP64 puis ramène chaque frontière en FP16. Le petit cas couvre 14 144 mots et la pleine forme 33 177 600 par couche. Les deux prévols valident les empreintes des modules et des données. [Fixture impaire](fixture-odd.json), [fixture 540p](fixture-real.json).

## Séquence GPU réservée

Le premier bras est le GLSL HALO archivé, le second remplace C1 par le Slang. Dans les deux bras, C2 garde la convolution GLSL avec ses propres poids. La qualification exige deux sorties exactes, seule C1 puis C1→C2, et consigne leurs écarts à l'oracle FP64. L'ABBA consomme le reçu de parité du même profil et revérifie l'empreinte de chaque sortie. Le chrono est GPU résident, par noyau puis au total quand le consommateur est présent.

```bash
"$py" -B "$d/run_locked.py" --local-authorized odd "$b/rtx-odd-qual"
"$py" -B "$d/run_locked.py" --local-authorized real "$b/rtx-real-qual"
"$py" -B "$d/run_locked.py" --local-authorized real "$b/rtx-real-abba-c1" \
  --timing-after "$b/rtx-real-qual/qualification.json" --layers 1
"$py" -B "$d/run_locked.py" --local-authorized real "$b/rtx-real-abba-c1c2" \
  --timing-after "$b/rtx-real-qual/qualification.json" --layers 2
```

Le runner tient les verrous ZML et RTX pendant chaque séquence, réserve 25 secondes maximum à chaque bras, et vérifie l'UUID, le pilote et les processus concurrents avant et après. Les fichiers `qualification.json` et `timing.json` sont accompagnés des journaux, argv, processus et mesures d'environnement. [Documentation NVIDIA des processus GPU](https://docs.nvidia.com/deploy/nvidia-smi/).

## Résultat RTX exploratoire

C1 seul et C1→C2 produisent les mêmes mots FP16 que GLSL sur les deux profils. Sur 17×13, les deux sorties couvrent chacune 14 144 mots. Le max absolu comparé à FP64 est de 0,0001220703 pour C1 et 0,0002441406 pour la paire. Sur 960×540, chaque sortie couvre 33 177 600 mots. Les max absolus sont de 0,00048828125 et 0,0009765625, les RMS de 1,7752e−6 et 7,1758e−6. Les deux sorties de chaque bras sont finies.

| ABBA à 960×540 | C1 médiane, µs | C2 médiane, µs | Paire médiane, µs |
|---|---:|---:|---:|
| A GLSL | 800,256 | 800,768 | 1 602,560 |
| B Slang | 860,160 | 798,720 | 1 666,045 |
| B Slang | 873,984 | 803,840 | 1 732,095 |
| A GLSL | 799,744 | 800,768 | 1 606,140 |

Sur ce bloc, l'attribution localise le surcoût à C1, +7,5 % puis +9,3 % face au voisin GLSL. La paire prend +4,0 % puis +7,8 %. Le bureau était actif selon la garde de trois échantillons par bras. Le résultat qualifie numériquement le port direct pour ces deux frontières. La performance de référence reste celle du GLSL. Le retune Vulkan full-only a par ailleurs essayé la variante distincte `coopmat:4,8,0,1,1` avec épilogue en registres, tandis que le comparatif ci-dessus emploie la référence RC11 `4,8,0,0,1`. Une comparaison réseau au Vulkan rapide doit préserver ce choix de témoin et inclure les autres convolutions, portes, caches et la présentation. [Reçus RTX](results-rtx.json), [retune full-only](../../span-full-vulkan/FULL-PRECISION-RETUNE.md).
