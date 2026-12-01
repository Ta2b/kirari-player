# Partitions NCNN de SPAN Balanced

Le paquet source SPAN Balanced à 1920 × 1080 provient du graphe ONNX de production promu en FP32 et déjà qualifié sur le périphérique Vulkan de Kirari. Le découpage conserve les **80 couches et 35 convolutions** dans l’ordre et leur fichier de poids exact. Il ajoute des couches `Input` sans indication de forme aux frontières, en gardant les noms originaux des blobs. PNNX ne réoptimise pas les fragments. Les poids concaténés redonnent exactement le fichier original. [Graphe et qualification](../../kirari-bake/README.md)

| Dossier | Intervalle d’indices original | Entrées | Sorties à garder | Convolutions |
|---|---:|---|---|---:|
| `part-00` | [0,12) | `in0` | `3`, `14` | 5 |
| `part-01` | [12,21) | `14` | `15`, `26` | 4 |
| `part-02` | [21,30) | `26` | `37` | 4 |
| `part-03` | [30,39) | `37` | `48` | 4 |
| `part-04` | [39,48) | `48` | `59` | 4 |
| `part-05` | [48,57) | `59` | `70` | 4 |
| `part-06` | [57,66) | `70` | `81` | 4 |
| `part-07` | [66,76) | `81` | `85`, `94` | 4 |
| `part-08` | [76,80) | `3`, `94`, `15`, `85` | `out0` | 2 |

## Interface dans le lecteur

Le `span_partitions.h` généré dans le paquet exporte `kParts`, avec dossier, entrées et sorties nommées en largeur, hauteur, canaux logiques. Appeler `Extractor::input` avec le `VkMat` existant et extraire chacune des sorties déclarées dans le même `VkCompute` de la partition. Vérifier `c * elempack == channels`, `elemsize == 4 * elempack` ainsi que largeur, hauteur, périphérique, allocateur et plage. Conserver le `cstep`, l’offset et l’empaquetage des vues NCNN. La frontière externe est RGB FP32 planaire, 1920 × 1080 en entrée et 3840 × 2160 en sortie. Les activations entre partitions ont 64 canaux à 960 × 540.

Les blobs `3`, `15` et `85` sont des sauts qui restent en vie jusqu’à la concaténation originale. Un blob de frontière consommé a un seul consommateur dans ce découpage. Lorsqu’il est enregistré, l’extracteur et le `VkCompute` de ce consommateur conservent leurs références jusqu’à la retraite. Le lecteur peut alors libérer sa propre référence et retire les commandes terminées à mesure. Chaque activation 64 canaux vaut 126,6 Mio en FP32. Garder les références de toutes les étapes jusqu’à la fin des deux images ferait croître la mémoire et masquerait la vraie limite du lecteur. Un même allocateur Vulkan et un même périphérique suffisent. Aucun passage par l’hôte n’est requis.

Le seuil actuel du SDK pour le score 62 de la RTX est **4 194 304 groupes par soumission NCNN**. Une nouvelle commande Vulkan est requise par partition, avec la dépendance de timeline du producteur. Le compteur de dispatchs seul peut se remettre à zéro après un appel implicite à `submit_and_wait`. Le test compare donc aussi le nombre de soumissions observées depuis la file partagée.

## Contrôle CPU

La sonde charge le paquet d’origine et les neuf partitions dans le vrai NCNN 20261020. Elle vérifie les noms publics des entrées et sorties, puis compare les graphes sur trois formes et 62 448 mots FP32. Les sorties sont **identiques bit à bit**, y compris sur l’entrée signée. Ce contrôle établit le contrat de découpage et des poids. Il reste à comparer les sorties sur Vulkan au format de lecture. [Reçu CPU](results-cpu.txt) · [Manifest des frontières](partitions-v1.json)

```bash
root=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/span-partitions
source=build/kirari-bake/nvidia-to-vulkan-gpu-v2/span-balanced
out=build/kirari-bake/span-balanced-partitions-v1
sdk=/tmp/kirari-ncnn-adopt-src/span-install
python -B "$root/split_ncnn.py" "$source" "$out"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -I "$out" -isystem "$sdk/include" \
  "$root/check_cpu.cpp" -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o "$out/check_cpu"
"$out/check_cpu" "$source" "$out"
```

## Comparaison sur la RTX

Sur la RTX 4070 Ti, pilote 620.73.04, la sonde hors écran compose deux images de **3840 × 2160** avec RIFE 4.25 et les deux sources SPAN Balanced sur le dispositif de Kirari. Les deux sorties RGBA16 de 66 355 200 octets sont identiques octet pour octet avec le SPAN monolithique. L’appel initial enfile 20 soumissions explicites, dont neuf par SPAN. L’appel au nouvel instant réutilise les deux résultats SPAN et enfile deux soumissions. Les deux cas ont **zéro soumission NCNN implicite** et aucune lecture de mouvement côté hôte. Chaque image finale a une lecture réservée à la comparaison. Ce test hors écran qualifie les frontières sur ces deux cas. [Journal RTX](results-rtx-v1.txt) · [Empreintes et comparaison](split-vs-whole-rtx-v1.json)

## Regrouper les partitions à budget constant

Le générateur accepte un reçu `--group-receipt` sur les neuf partitions de référence. Les valeurs sont les groupes enregistrés séparément sur A et B, préparation Slang comprise dans la première valeur et conversion finale comprise dans la dernière. Le générateur retient le maximum des deux observations par partition. Il recherche le découpage contigu en un minimum de soumissions sous la limite, puis minimise le plus grand lot à nombre de soumissions égal. Les poids restent exacts et l’interface est régénérée. Les sommes servent de prévision. Il faut relever de nouveau les groupes et les soumissions implicites du paquet fusionné sur la RTX, car la suppression d’une frontière peut changer les choix de matérialisation de NCNN.

Le second passage instrumenté retrouve les mêmes images et compte le même nombre de groupes pour chaque source. Une source totalise **11 167 271 groupes**. Trois lots sont donc le minimum à partir des travaux mesurés. [Passage instrumenté](results-rtx-v2.txt) · [Comptes par source](rtx-groups-v2.json)

| Partitions de référence regroupées | Couches originales | Somme des groupes observés séparément |
|---|---:|---:|
| 0, 1, 2 | [0,30) | 3 904 072 |
| 3, 4, 5 | [30,57) | 3 782 196 |
| 6, 7, 8 | [57,80) | 3 481 003 |

Le regroupement dans les mêmes commandes avec les neuf nets inchangés conserve l’interface d’origine. Un paquet alternatif fusionne les lignes et poids originaux en trois nets et produit son propre en-tête. Le second permet un essai du plan d’extraction NCNN sur trois graphes. Il reproduit les 62 448 mots du témoin CPU. Les chiffres ci-dessus sont les mesures des neuf partitions, et les deux variantes de regroupement doivent passer une qualification RTX. [Manifest du paquet fusionné](partitions-merged-v2.json) · [Contrôle CPU du paquet fusionné](results-merged-cpu-v2.txt)

```bash
root=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/span-partitions
python -B "$root/split_ncnn.py" build/kirari-bake/nvidia-to-vulkan-gpu-v2/span-balanced \
  build/kirari-bake/span-balanced-partitions-merged-v2 --group-receipt "$root/rtx-groups-v2.json"
```
