# SPAN C64 Winograd vertical F(2,3), coopmat FP32

30/11/2026 — prototype **isolé, compilé CPU uniquement**. Aucun GPU, modification production, nouvelle dépendance, modification du cache SPAN ou conclusion de débit. Il porte une convolution C64→64 3×3+ReLU de SPAN Balanced (C1/C2), stride/dilation 1, padding zéro, poids FP16, stockage HWC64/Nhwc16 et sommes FP32. Les portes C3+1×1, activations résiduelles, fusions et bandes restent hors périmètre. Les formes sont 540×960 (réelle pour 1080p unshuffle) et 13×17 impaire, afin de qualifier une dernière ligne/tuile partielle.

Le vrai témoin n'est pas une convolution scalaire : [`shader-plan.json`](shader-plan.json) fige à chaque forme le **véritable** `net_conv_coopmat_f16.spv` RC11 et le choix lecteur B3/C1 `coopmat {4,8,0,0,1}` (preuve `span-full-vulkan/choice-plan-v2.json`, abaissement égal bit pour bit au programme du cache lecteur). TM=4, 8 SG×32 =256 fils, 32 lignes×16 pixels par groupe, KC16 (KC32 ne tient pas 48 K pour ce halo), les quatre blocs de 16 canaux sortie, poids B global, biais après somme, ReLU, FP16 stockage. La forme réelle conserve ainsi la meilleure voie GLSL observée, pas le précédent témoin pédagogique TM2/SG4. Le shader source et ses constantes ont leurs SHA enregistrés, aucun cache n'est réécrit.

## Port des mathématiques et du HALO

Le port adapte le chargement de halo vectorisé/double-buffer du shader réel `net_conv_coopmat.glsl` et la preuve d'API/maths `span-full-vulkan/{vertical_matrix_syntax.comp,vertical_math_cpu.py,choice-mix.md}`. Il s'inspire de `src/gpu/cuda/backend/span_native_wino_vertical.cuh` sans copier le chemin PTX/CUDA (qui avait une autre précision d'accumulation, géométrie et fusions). Ici les trois prises horizontales sont directes, seules les trois rangées verticales utilisent quatre points. Pour chaque prise horizontale et paquet CI16 :

```text
G w = [w0, (w0+w1+w2)/2, (w0-w1+w2)/2, w2] → FP16 pack
Bᵀd = [d0-d2, d1+d2, d2-d1, d1-d3]         → FP16 A
M[p] += A[p] × U[p]                          → FP32 accumulator
y0 = M0 + M1 + M2 ; y1 = M1 - M2 - M3       → FP32
output = FP16(clamp(ReLU(y + bias)))
```

Les poids d'origine en OIHW sont authentifiés, convertis OHWI, `G` appliqué en FP64 et **un seul arrondi FP16**; packing `[kx][point][ci][co]`. A/B sont FP16, les matrices accumulatrices et la recombinaison FP32, biais de l'ONNX promu float sans précharge, ReLU avant sortie FP16. Le halo inclut exactement les rangées `2p−1..2p+2` et colonnes `x−1..x+1`; zéros aux bords, phase 0 fixe. La rangée impaire finale éventuelle est calculée mais **non écrite**, comme les pixels hors largeur.

[`span_vertical.comp`](span_vertical.comp) est un shader unique avec 128 fils/4 sous-groupes, 16×8 pixels (une paire de lignes par SG), double halo partagé `18×10×16` par tranche CI16, poids B global. Deux géométries pré-définies, uniquement pour étudier la pression : N2 traite deux tuiles CO16 par SG (8 accumulateurs coopmat), en deux groupes par position x (les lectures du halo y sont répétées) ; N4 traite les quatre CO16 (16 accumulateurs, tout C64 d'un groupe). Les deux sont des noyaux complets, pas une mesure/autotune. Accumulations de points séparés puis somme FP32 des trois matrices ; épilogue partagé par SG et sorties suivant l'ABI HALO actuelle.

| Propriété | HALO stock direct | Vertical N2 | Vertical N4 |
|---|---:|---:|---:|
| Bloc de pixels | 16×32 | 16×8 | 16×8 |
| Fils (sous-groupes 32) | 256 (8) | 128 (4) | 128 (4) |
| Accumulateurs FP32 de taille 16×16 / SG | 16 | 8 | 16 |
| CO par groupe | 64 | 32 | 64 |
| Shared déclaré (octets) | 47 360 | 15 616 | 15 616 |
| Poids FP16 (octets) | 73 728 | 98 304 | 98 304 |

En 540×960, 19 110 297 600 MAC directes vs 12 740 198 400 MAC nominales (deux sorties par patch, 12 produits de matrices vs 18), hors pixels fictifs de la grille. C'est un plafond **arithmétique** de facteur 1,5 des MAC, pas une prédiction du temps GPU. Les transfos, recombinaisons, pression de registres, duplication du halo N2, bande passante, barrières, tuiles et absence de fusion C3+porte peuvent neutraliser ce gain. Pas de sélection de bras sans qualité et mesures ultérieures.

## Oracle CPU exhaustif et preuves statiques

[`oracle.py`](oracle.py) produit deux fixtures indépendantes par forme :

- Dyadique synthétique (entrées petits entiers/8, poids entiers/32, biais entiers/128) : toutes les sommes/transfos sont représentables exactement dans leurs domaines. **33 177 600** codes réels et **14 144** codes odd, direct et vertical FP16 bit-identiques CPU, identité mathématique FP64 sans erreur.
- Vrais poids B3/C1 de `2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx`, SHA source `b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c`, mêmes hashes de poids et biais que la preuve précédente de l'agent. Activations FP16 **synthétiques périodiques**, pas la capture intermédiaire d'image vidéo. Transfos FP16 réellement arrondies, accumulation/recombinaison FP32 ; une deuxième référence FP64 sur les *mêmes operands arrondies* isole l'erreur de transfo de l'ordre d'accumulation.

Pour éviter une conv exhaustive CPU de 19 G MAC et un dump permanent de plus de 200 Mo, les valeurs périodiques sont générées selon leurs clés **exactes** de voisinage (4 rangées d'une paire × 3 colonnes), avec classes de bords distinctes. Toutes les positions physiques sont couvertes et pesées par leur fréquence exacte ; pas de sous-échantillonnage de métrique. Audit scalaire `math.fsum` sur coins, centre, rangées et canaux variés, 36 positions par fixture, produit direct avec padding explicite. Pack G vérifié par deux formulations indépendantes. Les petits fixtures odd sont matérialisés, les grands le seront uniquement en RAM lors d'un futur run autorisé. Reçu [`cpu-oracle.json`](cpu-oracle.json) et fichiers `odd-dyadic`, `odd-actual`.

**Mesuré CPU pour vrais poids B3/C1, après ReLU :**

| Forme | Identité FP64 sans arrondi | Erreur transfo FP16 avant stockage (max / RMS / p99 abs) | Différence codes stockés FP16 (max / RMS / p99 abs) |
|---|---:|---:|---:|
| 13×17 | 0 | 0,003814 / 0,0004840 / 0,001765 | 0,0078125 / 0,0006306 / 0,0019531 |
| 540×960 | 0 | 0,003814 / 0,0005135 / 0,001837 | 0,0078125 / 0,0006591 / 0,0019531 |

L'ordre FP32 seul dans le vertical vs ses mêmes transfo FP16 évaluées FP64 donne max ≈1,19e−6, RMS≈1,71e−7 en 540p. Le direct FP32 vs FP64 max≈1,98e−6. En revanche **8 886 579 / 33 177 600** codes de sortie changent avec la transfo FP16 : le port n'est pas une simple optimisation mathématiquement équivalente du calcul FP16 réel, même avec sommes FP32. Il faut donc conserver la garde stricte du réseau, des sorties et de la vidéo avant de le proposer à la production.

Compilation CPU effectuée : `glslangValidator` sur N2, puis **glslc -O -Werror** (vraie recette du build) N2/N4, `spirv-val --target-env vulkan1.2` exit0. Disassembly des deux confirme `OpTypeCooperativeMatrixKHR` 16×16, scope subgroup, A/B half et accumulator float ; `OpFAdd`, `OpFSub`, `OpCooperativeMatrixMulAddKHR`. `GL_KHR_cooperative_matrix` est requis, sans présumer le JIT pilote ou la qualité matérielle. Les tests statiques ne prouvent ni l'exécution d'une addition de matrices KHR sur une autre carte ni le choix optimum de tuile.

[`probe.cpp`](probe.cpp) réutilise le petit `Network` Vulkan résident de Kirari (même harnais que le comparatif CoopMat) ; CPU compile/link `-Werror` et `--help` réussis, binaire SHA `1ec93b6c262b94bf6b70e09e05c1bfab4c5fab7807885f5e5d997a664d96a055`. GPU guard UUID RTX exact, tuile M16N16K16 F16×F16→F32, subgroup32, limites HALO stock ; sortie empoisonnée, lecture intégrale, aucun chrono. [`run_quality.py`](run_quality.py) CPU preflight PASS sur 4 modules, hôte et 2 fixtures odd. Pour futurs tests, porte dyadique **exacte** ; vrais poids : sortie finie et enveloppe analytique de conformité à l'oracle *de son propre algorithme* (2×γ_N des sommes absolues, N≈576 direct ou 192 vertical + marge recombinaison, deux ULP FP16 d'arrondi). Cette enveloppe de diagnostic ne juge pas la qualité du vertical contre le direct ; des codes de sortie peuvent légitimement différer, et l'erreur de transfo ci-dessus ne doit pas être acceptée automatiquement. La fonction de comparaison réelle a été testée CPU ref-vs-ref sur les deux modes, zéro dépassement. Futur run arrête au premier échec, conserve scratch d'échec, aucune mesure ni reroll.

```bash
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/fp16/vertical-wino"
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
OPENBLAS_NUM_THREADS=1 "$py" "$d/oracle.py" --self-test
python "$d/prepare.py"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers \
  -I/home/ta2b/Documents/AnimeJaNai-AutoHDR/vulkan-headers/include "$d/probe.cpp" -l:libvulkan.so.1 -o "$d/probe"
"$py" "$d/run_quality.py"  # CPU uniquement
# Après réservation exclusive explicite, mêmes deux verrous ; 6 cas odd ou 12 odd+réel, pas de chrono :
"$py" "$d/run_quality.py" --local-authorized --shape both --out "$d/gpu-quality-20261130"
```

## Suite discriminante : pas de remplacement automatique

1. Qualification GPU odd d'abord puis 540p sur les trois bras. Si écart dyadique, isoler mapping de matrices/pack/halo ; si écart numérique, conserver oracle et sortie, ne pas modifier la porte. Les opérations KHR en matrice peuvent être refusées par le pilote malgré SPIR-V valide ; ne pas inventer un fallback scalar comparable.
2. Extraire les vraies activations du bloc C1/C2 (même PTS et modèle) et mesurer les deux bras optimisés après parité. Le témoin de production est TM4/SG8 ci-dessus, pas le GLSL naïf. Sur un gain plausible, intégrer un **choix** de shader et pack dans le lowerer Vulkan, même ABI et cache versionné. Limiter initialement C1/C2 NCHW/Nhwc16 sans porte, vérifier que le `net::gate_network(strict=true)` contre le jumeau float passe **sans modifier le seuil** ni changer le témoin. Qualifier image et consommateur, et conserver le stock en cas de refus.
3. Le port CUDA vertical qualifié utilise une autre géométrie, somme FP16 et fusion C3+porte/bandes. Ne pas attribuer ses gains à ce shader. L'expérience réfutant l'intérêt est un bloc réel, puis le réseau complet avec garde, timings ABBA face au meilleur HALO et chaîne lecteur ; sur autre fabricant, vérifier capacité/qualité indépendamment. Aucun changement prod ni conclusion de débit aujourd'hui.
