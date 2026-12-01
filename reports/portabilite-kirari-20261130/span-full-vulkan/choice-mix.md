# SPAN Balanced Vulkan : choix stricts, Winograd vertical et coût de portage

**Périmètre** : lecteur RC11 `fb6b1b58`, Ada RTX 4070 Ti, modèle Balanced FP16 b8f64 original `b308e93c…`, 1920×1080 → 3840×2160. Aucun essai GPU effectué ici. Ne pas assimiler la latence d'un réseau résident à celle de la chaîne lecteur.

## Pourquoi le chemin Vulkan réel ne passe pas déjà en Winograd/ACC16

Le témoin matériel lecteur (`rc11-published-vulkan-portable-witness-v1/cold-x2.log:22–23`) ne garde **pas** les sommes FP16 choisies par sa recherche : son PSNR interne 68,1 dB tombe sous la garde stricte (noyaux de référence 75,6 dB, écart autorisé 0,5 dB). La version pleine précision obtenue atteint 75,7 dB et est gardée. Le réseau a 37 nœuds, 36 dispatchs ; seulement 6 classes de convolutions mesurées après regroupement, 343 variantes filtrées dès sondage. La médiane SPAN 28,71 ms est donc celle d'un moteur déjà autotuné et revenu aux accumulations FP32. La qualité de cette garde ne se compare pas directement aux dB du CUDA historique, mesurés sur d'autres images et dispositions ; **ne pas changer les seuils**.

Le cache exact du vrai lecteur, et non le plan synthétique 38 dispatchs précédent, a été relu sans le modifier : `…/b29b2451673ccf33.ajpvk`, SHA `9964f00d2d35acd6284e26fde171280d9b036911597754f3628ad3dbd6718574`. `choice_plan.cpp` a reproduit le programme sérialisé bit pour bit CPU à partir des 37 choix (alignements synthétiques 4…128 équivalents ; 256 ne reproduit pas les concat aliasées). À l'exécution réelle future, `verify_artifact` exige le **profil réel** de la carte et du pilote, sans inférer l'alignement physique d'une liste CPU. Le reçu négatif `choice-plan-v1.json` (alignement initial) est conservé ; `choice-plan-v2.json` passe.

| Programme accepté | Nombre |
|---|---:|
| `net_conv_coopmat_f16` (acc FP32) | 35 |
| `net_depth_space_f16` | 1 |
| Conv C64×C64, 3×3 | 24 |
| Conv 1×1 de porte fusionnée add/tanh/mul | 8 |
| Autres conv (stem 12→64, concat 256→64, tail 64→48) | 3 |

Pour C1/C2/C3 des blocs, le choix réel est `coopmat {4,8,0,0,1}` : tuile 2D à halo, 4 tuiles par sous-groupe, 8 sous-groupes, poids hors shared. Les 8 portes sont distinctes des C3, bien que `pass_fuse.cpp:219…` fusionne déjà la porte 1×1 avec l'Add résiduel et le Mul. Les concat sont aliasées : ajouter une simple fusion élément-par-élément ne supprime pas les principales écritures.

Winograd existe réellement (`net_conv_wino.glsl`, `net_weights.cpp:128`), F(2×2,3×3), produits scalaires/quads et accumulation float ou f16 par paquets de 16 canaux. `winograd_eligible` (`net_lower_conv.cpp:222`) exige Nhwc16 FP16, poids constants, groupe1, stride/dilation1, noyau3×3. Il y a 26 convolutions conformes (95 % des MAC). Mais **`candidates` ligne 404 les retire dès que `matrix_eligible`**. C'est un choix de conception explicite, pas un shader manquant ou une erreur de conversion ONNX. Le shader Winograd scalaire n'utilise pas les Tensor Cores et recalculera V par invocation/quads ; sur Ada il n'est pas a priori compétitif avec le véritable coopmat. Le CPU démontre seulement que 4 nœuds ciblés peuvent être abaissés en `net_conv_wino_f16` sans modifier leurs consommateurs ; aucune promesse de gain.

## Première expérimentation : deux îlots acc16, mêmes géométries

Les deux cellules sont pré-définies, et non issues d'une recherche de seuil. Ne pas toucher à C3, portes, stem, concat, tail ; l'activation ReLU de C1/C2 est déjà dans l'épilogue des convolutions. Les quatre et huit choix sélectionnés existent réellement dans le catalogue du backend, avec **bit pour bit la même** géométrie `{4,8,0,0,1}`. Seul le shader coopmat_acc16 remplace coopmat F32.

| Cellule | Modifications | MAC concernés | Fraction |
|---|---|---:|---:|
| `base` | aucune, artefact du lecteur | 0 | 0 |
| `mix4` | C1+C2 des blocs 3 et 6 | 76,44 G | 15,2 % |
| `mix8` | C1 des blocs 1…8 | 152,88 G | 30,5 % |

Les deux abaissent 36 dispatchs CPU, nombre inchangé ; mix4=31 FP32+4 ACC16+D2S, mix8=27+8+D2S. MAC du graphe total 502,04 G (sans compter opérations élémentaires). Même si les sommes FP16 doublaient le débit de chaque MAC visé sans autre coût, les plafonds de réduction du coût **arithmétique** sont d'environ 7,6 % et 15,2 % (speedups 1,08× /1,18×), pas une prévision d'un service à 10 ms. À partir de 28,7 ms, attendre 10 ms de ce seul îlot serait injustifié. L'intérêt est une qualification rapide, réversible, isolant la précision.

### Harnais prêt, seulement compilé sur CPU

`mix_prepare.py` réutilise le témoin `vkgraph-full` avec upload/download à barrières et double readback A5/5A. Il compile un TU et lie les archives existantes en Release `-Werror`, aucune édition du lecteur ou du cache. Le binaire RAM validé compilation seule : `/dev/shm/kirari-span-mix-v3/mix-vkgraph`, SHA `54ae62ab3ea9855f4035ffb026d93b85e17c28fa47874a7e7ddb0f17ee80c4da`. Reçu `mix-prepare-v3.json` (commandes exactes, source/image/oracle SHA), v2 conservé. Binaire **jamais exécuté**. Les sources et fichiers de sortie de cellules restent dans scratch privé `/dev/shm/kirari-span-mix-v3/{base,mix4,mix8}` ; aucune publication d'un `.ajpvk` candidat.

Le futur runner, uniquement après autorisation propriétaire spécifique + deux verrous GPU, doit :

1. Hacher les octets effectivement lus de l'artefact et de l'image, vérifier modèle, forme FP16 NCHW, profil réel/UUID RTX et abaisser l'artefact intact avec `verify_artifact`. Copier la liste de choix en mémoire seulement, remplacer les quatre/huit variantes explicitement nommées.
2. Appeler **`net::gate_network(..., strict=true)`** sans seuil modifié. Exiger jumeau tout float effectivement utilisé (`against_float`), absence de fallback et retour de la liste candidate exactement. Toute variante rouge s'arrête avant image/chrono ; ne pas compter le repli comme succès.
3. Créer `NetEngine` à partir du graphe et programme privés, une `PipelineCache` séparée non publiée ; faire deux exécutions froid/rejeu avec poison et lecture double, sortie finie identique et entrée inchangée, un enregistrement. Entrée réelle `8c8b5564…` et sortie FP16. Aucun chrono ici.
4. `mix_validate.py` CPU exige le reçu de garde strict et compare l'image à l'oracle ORT FP32 `197807bc…` et au stock NVIDIA `cc34d3da…`, mêmes métriques pixel et garde externe exploratoire que `span_full_ncnn_gpu.py` — max et p99 ≤1,1× stock, PSNR canal ≥max(55,stock−0,25 dB). La garde interne stricte reste distincte ; ne pas accepter une image si l'une échoue.
5. Seulement qualité verte : la commande `service_after_guard` du reçu peut être utilisée avec la même cellule/entrée, sortie `service.f16` et feuille qualité comme attente ; 3 warmups, 10 mesures host enqueue/flush/wait avec poids/E/S GPU résidents, readback avant/après hors chrono. `mix_validate.py` réclame un reçu précédent admis, le même SHA et la sortie service identique ; p50/p95/p99 descriptifs. Pas de relance automatique, pas de changement de grille ni de seuil.

La reproduction compile CPU uniquement :

```sh
/home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  reports/portabilite-kirari-20261130/span-full-vulkan/mix_prepare.py \
  --scratch /dev/shm/kirari-span-mix-v4 \
  --oracle-scratch /dev/shm/kirari-portable-span-ncnn-v1 \
  --out reports/portabilite-kirari-20261130/span-full-vulkan/mix-prepare-v4.json
```

L'analyse CPU, après une exécution matériel autorisée ayant enregistré la sortie et le journal `quality.log` de sa cellule, est :

```sh
/home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  reports/portabilite-kirari-20261130/span-full-vulkan/mix_validate.py \
  --cell mix4 --oracle-scratch /dev/shm/kirari-portable-span-ncnn-v1 \
  --out reports/portabilite-kirari-20261130/span-full-vulkan/mix4-quality-v1.json
```

## Ensuite : port Winograd vertical coopmat FP32, pas simple activement de l'existant

Le chemin NVIDIA qualifié (`docs/span-native16.md:228…`, `span_native_wino_vertical.cuh`, `span_native16.cu`) transforme seulement les trois rangées verticales, garde trois prises horizontales directes et utilise 4 points F(2,3) × 3 prises = 12 produits de matrices pour une paire de lignes, contre 18 directs. Poids transformés en double puis stockés FP16, produits MMA accumulés FP16, combinaison des quatre points FP32. Les tuiles sont 32×8, noyau vertical C64 traite paires de lignes, et C3+porte est fusionnée dans la tuile. Les bandes de 128 lignes/ordre rolling limitent le trafic et l'espace de travail. Le résultat qualifié CUDA Balanced réseau seul 10,244→8,980 ms (12,3 %), pas une preuve que la simple transformée vaut 3×. Le précédent F(2×2) CUDA avait même perdu en performance.

Une piste locale Vulkan crédible : partir de `net_conv_coopmat.glsl` (HALO partagé, poids `matrix_weights` au format `[ky,kx,cinp][coutp]`, accumulation `ACC_T float`), conserver les frontières NCHW/Nhwc16 et l'épilogue existants ; nouveau choix uniquement Conv3×3 stride1 C64, d'abord C1/C2 sans gate/résidu. Remplacer les 3 rangées poids par 4 points `G`, pack FP16 `[kx,point,cinp][coutp]`, halo vertical de quatre lignes par paire ; pour chaque prise x et paquet cin, les `coopmat<float16_t, MatrixUseA>` de quatre rangées donnent `d0-d2`, `d1+d2`, `d2-d1`, `d1-d3`. Accumuler chaque point dans `coopmat<float, MatrixUseAccumulator>` FP32 ; `M0+M1+M2`, `M1−M2−M3` reconstruisent la paire, puis le même biais/ReLU et write NHWC16. Le nombre de matrices d'accumulation simultanées augmente : choisir un pavage plus petit au début (pas réutiliser aveuglément `{4,8,…}`), puis mesurer pression registres/shared, occupation, barrières et qualité. Aux bords, phase paire fixe, halo nul et rangée impaire finale non écrite. Aucun support hors ces capacités KHR et matrices F16→F32 réelles ne doit être présumé.

Deux preuves CPU finies :

- `vertical_matrix_syntax.comp` compile glslang 16.6.0 (`-V --target-env vulkan1.3`), `spirv-val` vert ; disassembly contient OpFAdd/OpFSub sur cooperative MatrixUseA FP16, 4 `OpCooperativeMatrixMulAddKHR` et recombinaison FP32. SPIR-V SHA `6a84d5bda2d7e7e530697cf187a83638103a3b439958e234c3816b3438e99769`. Ce n'est pas le noyau entier et aucun dispatch n'a été exécuté.
- `vertical_math_cpu.py`, poids réellement livrés B3 C1, entrée synthétique FP16 64×11×17 et padding/phase aux bords : identité F32 transformée vs conv directe RMS 2,93e−7, max 2,38e−6 ; A/U arrondis FP16 mais produits + sommes FP32 RMS 4,93e−4, max .00473, p99 .00183 (85,80 dB pic de cette activation seule). C'est bien un **changement de précision** même avec accum FP32 ; exiger garde réseau et image réelle, pas extrapoler cette activation isolée.

Port estimé à quelques unités ciblées (nouveau shader, pack poids, branche lower/candidates et cache version, tests CPU et GPU), pas une réécriture du runtime. L'exact compiler de matrices coopératives est déjà là ; ne pas porter PTX/CuTe littéralement et conserver un candidat de référence existant. Plafond arithmétique si les 26 convolutions éligibles bénéficient exactement du facteur 1,5 : ~1,46× sur les seules opérations, sans effet sur lectures/écritures ni overhead KHR ; insuffisant seul à garantir 28,7→10 ms.

### Ce que la transformation ne résout pas : cadence et trafic des frontières

Le graphe actuel matérialise environ **2,306 Go** de sorties convolution par image (somme des `storage_bytes`, pas mesure DRAM), chaque C64 demi-résolution 66,36 Mo (~63,28 Mio) dépassant les 48 Mio L2 de l'Ada. La C3 et la porte 1×1 sont des dispatchs distincts dans chaque bloc : huit écritures/lectures intermédiaires de 66,36 Mo chacune, soit jusqu'à 1,06 Go de trafic logique par image. Le CUDA fusionne précisément ce couple dans une tuile, et traite des bandes avec fronts et anneaux de lignes plutôt que des activations pleine image partout. Même une excellente conv coopmat isolée ne ferme donc pas forcément l'écart. Après mix et vertical C1/C2, la meilleure piste plus substantielle serait de mesurer fusion C3+porte, puis exécution par bandes avec halos/phase corrects (rayon théorique 26 pixels demi-résolution pour le chemin le plus long à 26 conv3×3, à vérifier par oracle). Une régénération naïve de bandes répéterait les halos : la cadence réelle et les sorties de bord doivent décider ; ne pas lancer une refonte sur cette seule borne.
