# C1/C2 SPAN Balanced par matrices coopératives KHR

Le CUDA archivé exécute les 80 C1/C2 de la capture 3 avec `vertical::convolution<64,false,true,true,false>` et une MMA `m16n8k16` à composants et accumulateurs FP16. Le module `n8` conserve cette forme. Le module `n16` couvre dans une matrice les canaux de deux fragments N8 voisins, tout en gardant la même suite de tranches K16 pour chaque canal. Le shader scalaire reste disponible pour les périphériques qui ne peuvent pas exécuter ces modules. [Inventaire du CUDA](../span-native-conv/results-c2-cpu.json).

Le groupe traite 16 pixels consécutifs d’une paire de lignes et N canaux de sortie. Il prépare les quatre transformées Winograd avec arrondi FP16. A est chargé par lignes depuis la tuile de pixels et B par colonnes depuis un fragment créé directement à partir des mots `uint4` de la capture. Pour chacune des trois prises horizontales, il parcourt les quatre tranches K16 dans l’ordre CUDA. Les quatre accumulateurs coopératifs FP16 restent distincts jusqu’à l’inversion Winograd. L’épilogue borne les valeurs non finies, recombine en FP32, ramène la convolution en FP16 avant le biais FP32 et le ReLU, puis écrit le FP16 en RTE. La précision et l’ordre interne d’une `OpCooperativeMatrixMulAddKHR` restent propres au pilote. La parité matérielle avec `mma.sync` reste donc à mesurer.

| Propriété | N8 | N16 |
|---|---:|---:|
| Portée matricielle | Sous-groupe de 32 | Sous-groupe de 32 |
| Forme | 16 × 8 × 16 | 16 × 16 × 16 |
| Type de A, B, C et résultat | FP16 | FP16 |
| Mémoire partagée déclarée | 26 624 octets | 28 672 octets |
| MMA par groupe | 48 | 48 |
| Groupes x / y / z en pleine image interne 960×540 | 60 / 270 / 8 | 60 / 270 / 4 |

La signature reprend les cinq bindings C1/C2 et les 20 octets de push constants du [port scalaire](../span-native-conv/README.md). La grille est `ceil(width/16) × ceil((row_end - (row_begin & ~1))/2) × (64/N)`. Les tuples de chargement et l’écriture sont indépendants du rangement des éléments choisi par le pilote dans un sous-groupe. Le masque garde les tuiles 32×8 du CUDA archivé. Un groupe peut sortir uniformément sur ce masque, car ses 16 colonnes et deux lignes ne traversent jamais la frontière de tuile.

Pour l’exécution, le périphérique doit activer `VK_KHR_cooperative_matrix`, le modèle mémoire Vulkan avec portée périphérique, Float16 et le stockage 16 bits. Il doit annoncer exactement la forme choisie, portée sous-groupe, types A/B/C/résultat FP16 et sans saturation. Le pipeline impose un sous-groupe de 32 complet et vérifie la limite de mémoire partagée déclarée. Un périphérique sans les possibilités requises emploie le module scalaire.

## Preuves hors GPU

Slang produit deux modules Vulkan 1.2 valides. L’inspection SPIR-V vérifie les tailles de matrices, la précision des quatre composants, la portée, l’absence d’opérande de saturation, les trois tableaux de mémoire partagée, les offsets de push, le groupe local et le stockage RTE. Le C++ généré depuis les mêmes indices de tuilage compare exactement 524 160 mots pour chacune des variantes. Les 18 témoins comprennent les 16 C1/C2 du modèle authentique, une bande réelle impaire masquée et un témoin dyadique. Les activations proviennent d’ORT CPU sur le flux RGB NCHW de la capture. Un oracle NumPy indépendant vérifie les produits, et un deuxième contrôle compte une seule écriture dans chaque adresse active. Le C++ réduit chaque K16 en FP32 puis arrondit en FP16. Il vérifie la correspondance des fragments et des frontières d’arrondi. [SPIR-V N8](static-ir-n8.json), [SPIR-V N16](static-ir-n16.json), [oracles CPU](results-cpu.json).

## Reproduction

```bash
repo="$PWD"
d="$repo/reports/portabilite-kirari-20261130/kirari-bake/span-native-coop"
b="$repo/build/kirari-bake/span-native-coop"
model="$repo/build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
cap="$repo/build/chantier-nvidia/graph-recipe-probe/span-vulkan-replay-v1/auto-full-b128"
scalar="$repo/build/kirari-bake/span-native-graph/ingredients/relu/replay_cpu"
bash "$d/compile.sh" "$repo/build/rd-slang/usr" "$b"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$HOME/.local/share/kirari-modelopt/venv/bin/python" -B \
  "$d/check_cpu.py" "$b" "$scalar" "$model" "$cap" "$b/fixtures" > "$b/results-cpu.json"
```

Les binaires sont produits sous `n8/vertical-relu.spv` et `n16/vertical-relu.spv`. Le script laisse les autres diagnostics Slang en erreurs. Il exclut seulement la notification d’ajout implicite de l’extension KHR pour SPIR-V et les deux diagnostics attendus du générateur C++. La validation SPIR-V et l’audit d’instructions contrôlent ensuite l’extension réellement émise.

## Rejeu des paquets coopératifs

`prepare_replay.py` vérifie les empreintes des poids, des entrées, des plans et des shaders du paquet scalaire v2. Les copies `package-n8` et `package-n16` conservent ces actifs, remplacent uniquement `shaders/relu.spv` et déclarent la forme, le type d'accumulateur, la mémoire partagée et l'origine du scalaire dans leur manifeste. Le paquet v2 garde son manifeste SHA-256 `b6ae3a9a3c47273fbe037517451c8fdcb0c443cfa750a834773400fb9e92df20`. Les manifestes N8 et N16 ont respectivement les empreintes `bd44a7c490e6c450645275b1306cdf7841666a74f68ebc9a28d512b5a886441e` et `e38c8d16eac95ba3eb380572890372a4dc7d56a14b5b69c43801151031214cb1`.

La sonde est indépendante du lecteur. Elle dérive une copie privée de l'enregistreur du graphe, avec ses alias et barrières identiques entre dispatchs, et remplace uniquement le pipeline et la géométrie des appels C1/C2. Les deux marqueurs temporels ajoutent deux barrières communes aux trois variantes. Sur le profil capturé, les 126 appels et les poids restent ceux de la recette. Avant compilation du pipeline, la sonde vérifie le sous-groupe de calcul 32, le modèle mémoire Vulkan avec portée Device, le type FP16, la mémoire partagée et la disponibilité de la forme KHR exacte. Pour une forme refusée, lancer explicitement le paquet scalaire v2.

```bash
r=reports/portabilite-kirari-20261130/kirari-bake/span-native-coop
b=build/kirari-bake/span-native-coop
a=build/kirari-bake/span-native-graph/package-v2
bash "$r/build-replay.sh" "$a" build/linux-prefix-cuda-release /home/ta2b/ajp-deps-main "$b"
"$b/span_coop_vulkan" "$b/package-n16" small --verify

bash "$r/run-locked.sh" --local-authorized query
bash "$r/run-locked.sh" --local-authorized replay scalaire small "$b/rtx-small-a.f16" 5
bash "$r/run-locked.sh" --local-authorized replay n16 small "$b/rtx-small-b.f16" 5
python3 "$r/compare_replay.py" small "$b/rtx-small-b.f16" "$b/rtx-small-a.f16"
```

La commande GPU ouvre la RTX du poste sous les deux verrous existants et vérifie l'UUID et le pilote. Choisir `n8` ou `n16` selon les formes annoncées par `query`. Après vérification du profil court, rejouer `small-unbanded` avec le même paquet et comparer bit à bit au profil `small`. Le profil réaliste `captured` prend l'entrée NCHW 1080p et produit le RGB NCHW 4K. Pour comparer à l'oracle indépendant, utiliser `../span-native-graph/check_gpu.py` avec `--capture` et le témoin FP32 archivé dans le rapport du graphe. `compare_replay.py captured` mesure les écarts entre deux relectures GPU de cette même entrée.

La sonde chronomètre le graphe complet avec deux chauffes, puis un horodatage Vulkan avant et après chaque rejeu. Les temps excluent transfert d'entrée, lecture de sortie et préparation des pipelines. Pour comparer les variantes, répéter en ordre ABBA sur `captured` avec les mêmes échantillons et consigner température et horloges. Traiter un écart numérique comme un résultat à expliquer avant d'interpréter le temps. Les neuf prévalidations CPU, des trois paquets sur les trois profils, passent. La sonde rejette un module N16 étiqueté N8. Compilation C++ avec avertissements fatals et validation SPIR-V Vulkan 1.2 réussies. La parité et les temps de cette sonde restent à mesurer sur le GPU.
## Résultats RTX 4070 Ti

Le pilote 620.73.04 expose les deux formes KHR en FP16 avec un sous-groupe de 32. Les sorties N8 et N16 coïncident bit à bit entre elles sur 111 024 mots du profil réduit et 24 883 200 mots du profil 1080p→4K. Face au graphe scalaire, les deux formes donnent 73,88 dB en 4K avec une erreur absolue p99 de 0,0006104. Les deux passages scalaires 4K donnent la même sortie bit à bit.

Sur trois mesures après chauffe de chaque variante, la médiane du graphe complet est de 579,50 ms pour le premier témoin scalaire, 1 019,87 ms pour N8, 710,57 ms pour N16 et 534,90 ms pour le second témoin scalaire. Le test relève l'activité du bureau et conserve une ambition exploratoire. Les deux variantes restent plus lentes dans ce banc et demeurent expérimentales. [Journaux et comparaisons](../../../../build/kirari-bake/span-native-coop/rtx-v1)

