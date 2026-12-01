# Préparation du comparatif portable de Kirari

**Décision de travail au 30/11 08:24 :** [premier candidat de portage, critères et réfutation](DECISION-PROVISOIRE.md). Les comparatifs micro et le SPAN NCNN entier motivent l'essai du backend Vulkan Kirari existant avec sa colle spécialisée, sans imposer un moteur externe. La [carte de portage](PORTAGE-RECETTES.md) rassemble résultats réels et écarts ; aucune qualification globale ni activation de production n'est revendiquée.

Pas de classement définitif ni de modification du moteur de production à ce stade. Les préparations CPU sont autorisées en parallèle, et les premiers essais GPU portables peuvent utiliser les créneaux où NVIDIA n'a pas de banc prêt. La lecture temps réel arbitre ensuite la décision. Le [plan produit](../nvidia-stack-upgrade-20261130/portabilite-future-note.md) fixe les portes, l'ordre et le portage effectif de la combinaison gagnante.

## Fixtures communes des graphes

[`fixtures.json`](fixtures.json) : trois sous-graphes ONNX dérivés des modèles réels de Kirari, déjà présents sur le poste et réauthentifiés. Même entrée fixe NCHW FP16 pour tous les candidats : les octets sont générés une fois par graine PCG64 et un ensemble dyadique exact. Les poids FP16 servent aussi à bâtir l'oracle ONNX Runtime CPU FP32 (aucune prétention à retrouver les poids de l'entraînement). Les formes et les SHA sont dans [`reference-cpu.jsonl`](reference-cpu.jsonl), trois sorties finies déjà calculées avec ORT 1.32.0/ONNX 1.23.2/NumPy 2.5.5. SHA `19fec05dd461405b6666f161995f8684ce13feca63f5c5ffbeb9181bdace9277`.

| Cas | Entrée FP16 | Sortie oracle FP32 |
|---|---|---|
| TemporalFix B2 | 1×26×270×480 | 1×11×68×120 |
| SPAN C64 bloc 4 | 1×64×540×960 | 1×64×540×960 |
| RIFE 4.25 bloc 4 | 1×28×384×640 | 1×52×192×320 |

```sh
py="$HOME/.local/share/kirari-nvidia-tools/venv/bin/python"
p=reports/portabilite-kirari-20261130
"$py" -B "$p/fixture_oracle.py" # prévol des trois SHA/ABI, aucun calcul réseau
"$py" -B "$p/fixture_oracle.py" --oracle temporalfix-b2
"$py" -B "$p/fixture_oracle.py" --oracle rife425-b4
```

`--emit DOSSIER_VIDE` avec `--oracle` écrit l'entrée `.f16` et la référence `.f32` pour un moteur qui les consomme, jamais par défaut. Attention au cas SPAN : environ 190 Mio de tenseurs. Les résultats sur ces fixtures synthétiques ne prouvent ni fidélité vidéo ni performance du lecteur. Un import FP32 lift ou une conversion qui modifie la précision doit rester identifiable et ne pas être confondu avec le bras FP16 commun.

## Dossiers de préparation indépendants

- `ncnn-mnn/` : import et exécution CPU de contrôle, futur backend Vulkan.
- `iree-burn/` : import et compilation AOT de contrôle, futur backend GPU.
- `slang-cubecl/` : opérations représentatives 3×3, warp et fusion, portage de CUDA.

Le classement devra prendre en compte le véritable consommateur, l'interop, les éventuels replis CPU et la lecture présentée (p95/p99, échéances, début/coupes/seeks, VRAM). Aucune promesse pour un autre matériel à partir de cette RTX seule.

## Premiers résultats GPU (30/11)

- Slang sur la RTX 4070 Ti : 6 fixtures, dont un seul pixel, une ligne et un stress non dyadique, 3 opérations par fixture, 18 sorties conformes à l'oracle indépendant. Max absolu `1,79e-7` sur les 5 premières et `3,338e-6` sur stress. Trois fixtures sont bit-identiques pour les trois opérations. Sorties sous `slang-cubecl/gpu-*-check-20261130`.
- NCNN 20261020 sur Vulkan RTX : les 3 blocs avec graphes relevés FP32 passent l'oracle, max abs TemporalFix `6,646e-6`, SPAN `3,219e-6`, RIFE `2,527e-5`. Entrée et sortie GPU via VkMat et audit du support Vulkan de toutes les couches ; pas de trace GPU interne. Ce n'est pas un essai FP16. Reçus `ncnn-mnn/logs/*.ncnn.vulkan.*`.
- IREE 3.14.0 : RIFE B4 FP16 exécuté sur Vulkan, cible Ada, sorties finies, max abs `0,022485`, p99 `0,004697`, RMS `0,0009205` contre l'oracle FP32. Garde activation non définie, donc caractérisation seulement ; la variante cible générique exécutée sur la même RTX a produit des valeurs non finies. Reçus `iree-burn/artifacts/rife-vulkan-*quality*.json`. Pas d'exécution RDNA3 sur RTX.
- CubeCL 0.11.4, runtime WGPU/SPIR-V sur RTX : les 6 fixtures et 18 sorties passent les mêmes gardes que Slang. Max abs `3,338e-6` sur stress. Slang/CubeCL identiques au bit sur 15/18 sorties ; delta max `1,192e-7` sur les trois fusions restantes. Reçu `slang-cubecl/cubecl-quality-20261130/summary.json`, aucun chrono.
- NCNN FP16 explicite : 6 sorties finies, `fp16-storage` et `fp16-arithmetic` sur trois blocs, poids vérifiés et buffers 16 bits. Écarts mesurés mais aucune porte qualité FP16 n'est fixée, donc pas de verdict. Stockage max abs TFix `0,007675` / SPAN `0,011204` / RIFE `0,078283`, arithmétique `0,021146` / `0,016795` / `0,116372`.
- IREE TFix/SPAN no-MMA, Ada : la suppression explicite des capacités de matrices coopératives dans la cible de compilation conserve dtype FP16 et rend les deux graphes exécutables (max abs `0,008698` et `0,002843`). Variante distincte, risque de perte importante en vitesse, aucune garde d'admission fixée. RDNA3 compile, pas exécuté sur RTX.
- Burn 0.22.0 généré des trois ONNX, CPU Flex et runtime WGPU/SPIR-V compilés. Le build Linux a requis 3,78 Gio temporaires en RAM ; la RTX a exécuté les trois graphes FP16 (TFix max abs `0,0115764`, SPAN `0,0034760`, RIFE `0,0785484`), sorties finies, oracle commun. Pas de garde d'admission ni chrono externe, caches d'autotuning privés distincts.
- MNN 3.6.2 source Linux (pile non exécutable) Vulkan Buffer instrumenté : 3/3 FP32 verts, TFix `4,470e-6`, SPAN `2,742e-6`, RIFE `2,193e-5` max abs, aucune commande CPU ni pont/copie hôte cachée détectée. Les commandes effectives et endpoints VkBuffer FP32 ont été audités ; preuve de dispatch, pas trace matérielle. Le chemin CPU dense est également vert (Winograd CPU par défaut rouge).
- Forme représentative HWC16 960×540 FP32 : Slang, CubeCL (conv, warp, fusion, split) et six variantes du vrai shader GLSL de convolution Vulkan actuel, 14/14 sorties bit-identiques à l'oracle FP64 (116,1 M valeurs). Le [protocole](slang-cubecl/PERFORMANCE.md) sépare le vrai contrat FP16 de production, les variantes optimisées et le diagnostic sous bureau actif.
- Diagnostic alterné HWC16 FP32, 18/18 bras qualité-vitesse réussis, bureau actif : p50 convolution Vulkan actuel Q4 `0,819 ms`, Slang scalaire `2,450 ms`, CubeCL scalaire `2,485 ms` ; fond convolution non homogène (30 points d'amplitude), donc indice fort du coût de prototypes non optimisés, pas classement portable. Warp `0,163/0,157 ms`, fusion `2,456/2,494 ms`, voie split `2,789/2,825 ms` (Slang/CubeCL). Reçus complets `slang-cubecl/perf-diagnostic-active-20261130/summary.json`.
- Slang CoopMat FP16 : cinq shaders RIFE C16 et SPAN C48/C64 accumulateurs FP32/FP16 exécutés, 5/5 bit-identiques à l'oracle dyadique exact (53 040 codes), aucun chrono ni prétention de débit optimisé. Reçus `slang-cubecl/fp16/gpu-quality-20261130/`.
- Témoin TensorRT 11.5 b63 FP16 NCHW linéaire, `3/0`, trois builds froids exacts et sorties finies. Écarts max/RMS/p99 : TFix `0,0197095/0,00139976/0,00435996`, RIFE `0,0674219/0,00277093/0,0143752`, SPAN `0,0110164/0,00043670/0,00148250`. Le contexte Inspector montre deux reformats CHW↔HWC8 dans chaque réseau, inclus dans le bloc ; mémoire contexte 10,63/18,68/199,07 Mo, pas VRAM de pointe. Ce témoin permet une lecture comparative à précision égale, sans ériger les seuls écarts d'activation en garde de fidélité vidéo. Reçus `trt-witness/logs/kirari-portable-trt.Bhl6YL.*`.
- Première tranche de service hôte→fin GPU (3 warmups/10 mesures, poids/entrée résidents) : RIFE NCNN FP16-storage p50 `0,679 ms`, TFix TRT FP16 `0,309 ms` (événement GPU `0,304 ms`), SPAN IREE no-MMA FP16 `69,243 ms`. Burn RIFE, après correction d'un prévol de fichier descriptif sans GPU, p50 `11,259 ms`, p95 `12,267 ms`, hôte dev non optimisé et qualité répétable. MNN SPAN refusé car sortie après série différente du contrôle, délai brut non retenu ; TFix NCNN FP32 prévol d'ancien schéma refusé. Tous reçus originaux conservés, diagnostic sous bureau actif, aucun classement de production. Matrice détaillée `trt-witness/comparison-resident.md` et `logs/resident-series-a-0-5.jsonl`.
- Deuxième tranche 6–11 : p50 service NCNN SPAN FP16-storage `8,361 ms`, NCNN RIFE FP32 `1,264 ms`, TRT RIFE FP16 `1,765 ms` (**événement GPU `0,544 ms`**), Burn SPAN FP16 dev host `10,818 ms`, IREE TFix FP16 no-MMA `2,385 ms`. MNN TFix FP32 répété : max abs du contrôle `4,47e-6` devient `1778,33` après répétitions, tous les 89 760 éléments hors garde. L'inspection source suggère la réutilisation de l'entrée interne MNN ; une sonde ciblée reste à exécuter. Aucun chrono MNN retenu. `logs/resident-series-a-6-11.jsonl`.
- Aucune mesure de vitesse retenue : cette série utilise les créneaux de vérification fonctionnelle pendant l'activité graphique du bureau. La comparaison de performance, l'intégration et la qualification des autres GPU restent à faire.
