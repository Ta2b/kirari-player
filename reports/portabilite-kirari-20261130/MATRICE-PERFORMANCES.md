# Matrice de performances portables — suivi

Demande de Tatoub (30/11, 19:03) : mesurer les performances de chaque voie viable. Ce tableau sépare strictement **mesuré**, **non comparable à qualité égale**, **à mesurer**, et **non exécutable ici**. Aucun temps ne remplace la garde de stabilité. RTX 4070 Ti Linux ; pas de GPU AMD, Intel, Apple ou Windows disponible.

## Runtimes de graphes : mêmes trois blocs réels FP16

Valeurs de service résident p50 en ms du [comparatif préexistant](trt-witness/comparison-resident.md), mêmes SHA poids/ONNX/entrées. Campagne diagnostique courte ; les variantes FP32, no-MMA, reset et host dev sont identifiées, pas de classement absolu de qualité ou de lecture.

| Voie | TFix B2 | SPAN C64 B4 | RIFE 4.25 B4 | Limite |
|---|---:|---:|---:|---|
| TensorRT FP16 | 0,309 | 7,919 | 1,765 | GPU events séparés ; NVIDIA |
| Vulkan Kirari FP16 générique | 0,321 | 9,104 | 0,382 | Témoin portable local |
| NCNN stockage FP16 | 0,430 | 8,361 | 0,679 | SPAN entier 70,38 ms, non gagnant vs actuel |
| NCNN arithmétique FP16 | 0,463 | 8,390 | 0,667 | Erreurs plus fortes, règle distincte |
| NCNN FP32 | 0,501 | 17,619 | 1,264 | Précision différente |
| MNN FP32 + reset D2D | 7,969 | 1107,830 | 22,951 | Trois répétitions sans reset rouge ; inclut vraie copie |
| IREE FP16 Ada | 2,385 | 69,243 | 5,095 | TFix/SPAN no-MMA nécessaires ; custom dispatch à examiner |
| Burn FP16 WGPU | 7,380 | 10,818 | 11,259 | Hôte dev, pas Release équivalent, pas d'intégration justifiée à ce stade |

Les p95/p99, erreurs et preuves de frontière figurent dans le rapport lié. Les résultats complets et réels SPAN/DRBA/RIFE ne se déduisent pas de ces blocs.

## Noyaux spécialisés et orchestration

| Voie | Périmètre | Résultat actuel | Limite / suite |
|---|---|---|---|
| CUDA Graph | deux warps 1920×1080, oracle exact | GPU p50 254,35–261,25 µs ; service 257–260 µs | [ABBA et queues](graph-recipe-probe/README.md) |
| Recette neutre → Vulkan GLSL | mêmes deux warps, oracle exact | GPU p50 225,55–225,97 µs ; service 247–251 µs | p95/p99 service variables ; pas FPS |
| Recette neutre C1 CUDA Graph | vrai 960×540 C64 conv+biais+ReLU, FP16 historique exact | GPU p50 335,74–341,38 µs ; service 337,00–338,14 µs | 33 177 600 codes exacts ; pas qualité réseau RC11 |
| Recette neutre C1 Vulkan Slang | même C64/poids/oracle exact | GPU p50 526,10–526,26 µs ; service 551,31–553,76 µs | CUDA ~1,55× plus rapide GPU ; ABBA interrompu après A1, [preuve](graph-recipe-probe/README.md) |
| GLSL HALO | RIFE C16 coopmat | 54,272 µs | Témoin isolé |
| Slang coopmat | même HALO | 64,512 µs | Contrôle exact ; pas avantage ce noyau |
| CubeCL | même HALO | 65,024 µs | Contrôle exact ; pas avantage ce noyau |
| Slang SPAN 28 dispatchs historique | full 1080p C64 | 13,8–14,6 ms **historique non comparable** | Même poids, mais accum FP16, 63,81 dB vs garde actuelle75,5711 ; accum FP32 ciblée 64,22 dB, également rouge, pas de chrono nouveau |
| GLSL SPAN full stock | 1080→4K C64, vraie lecture | ~28–30 ms | Accum pleine, témoin et vraie chaîne |
| Vulkan SPAN C64 local retune full4×8 | exact même choix de précision, 24 géométries modifiées | service résident22,642→26,038ms (+15%); lecteur p50 41,190→29,185ms (−29,1%), fréquence confirmée23,461→31,002Hz | 5 captures bit-exactes, manques181,5→108,5, encore non temps réel, preuve dépendance contexte lecteur/rendu |
| Vulkan SPAN full-only réel autotuner | provenance 25 nœuds/3 signatures du TSV réduit, 3 vraies mesures +22 caches, strict75,457 vs plancher75,571 ; oracle indépendant et Nia combinée83,328dB | résident23,345→24,543ms (+5,13%) ; lecteur41,455→33,730ms (−18,6%), fréquence23,519→29,385Hz, misses183→135 | qualité indépendante verte mais pas bit-identique, couverture lecteur verte, pas 48Hz, fixe4×8 précédent challenger |
| Vulkan TFix S1 complet | encode + fenêtre sur plans exacts, first013/002 | encode GPU p50 1,154–1,197 ms ; fenêtre fixed 11,045–11,207 ms, tuned 10,743–10,928 ms | ABBA, qualité 84,48 dB et exact ; recettes strict/normal distinctes, pas attribution tuner seul |
| Vulkan TFix S2/S3 | plans exacts fixed, mêmes oracles | S2 encode 1,179–1,180 ms fenêtre 10,843–11,063 ; S3 encode 1,163–1,166 fenêtre 10,907–11,382 | 4 bras ABBA, outputs exacts et plans immuables |
| Vulkan TFix S1 décomposition diagnostic | mêmes 5 plans tuned, sorties exactes, 32 timestamps par étape | conf_model2,169ms, conf_pack1,668, bloc2 1,177, conf_full .726, blend .459 | instrumentation StageClock, non banc promotion; conf_pack réutilisation ciblée à préparer |
| Vulkan RIFE4.25 stock | vrai lecteur 1080p, grade/SPAN/TFix OFF | moteur p50 63,225 ms, 34,327 Hz confirmées | Deux runs, stress78,94 dB |
| Vulkan RIFE4.25 wide mixed | même lecture 1080p | moteur p50 19,905 ms, 45,94 Hz confirmées | 3,18× p50, 77,5→2 manques vs stock ; stress57,70 dB, Nia ~86 chacun ; pas qualité égale, ABBA interrompu |
| Vulkan RIFE4.22 Lite stock | vrai lecteur 1080p, même périmètre | moteur p50 57,945 ms, 36,281 Hz confirmées | ABBA contigu, stress78,94 dB |
| Vulkan RIFE4.22 Lite wide mixed | même lecture 1080p | moteur p50 26,330 ms, 45,891 Hz confirmées | 2,20× p50, 70,5→3 manques, stress66,59 dB vs stock78,94, Nia ~86 chacun |
| Vulkan RIFE4.25 B2 motion mixed | vrai lecteur 1080p, même extrait 8s, no SPAN/TFix/grade | moteur p50/p95 26,74/29,71 ms + warp .16/.33 ms, 45,271Hz confirmées | 360/361 confirmées/fraîches, 9 manques; 1×/2× ring direct exact aux oracles séparés; pas ABBA, qualité différente image-only |
| Vulkan combiné 4.25 wide + TFix S1 + SPAN | vrai stage 11 strict plans mixed 425/Lite, oracles 4/4; lecteur 425 4/4 cellules | visible Hz stock OFF/ON 23,23/20,68 vs mixed OFF/ON 26,88/22,77 ; p99 stock90,92/103,04 vs mixed60,61/66,67ms | Grade OFF, bilinéaire, 4e cellule non contiguë; stabilité fonctionnelle, pas48Hz. Lite témoin stock+S1 span5,797<5,900s, arrêt avant mixed. |

## Nouvelles pistes d'automatisation

| Piste | État actuel | Performance / prochaine vérification |
|---|---|---|
| Slang RHI | vrai pool bit-exact 6/6, même shader SPIR-V1.6, adoption VkDevice/queue0 +3 VkBuffer sans copie exact768 codes | Vulkan direct8,192µs vs RHI12,288µs p50 GPU, diagnostic ; Kirari file2/index1 nécessite fork/verrou, pas intégré |
| LuisaCompute | DSL + runtime, pas convertisseur CUDA | Pas de chrono comparable sans réimplémenter ; évaluation statique en cours |
| Polygeist/MLIR | vrais builds cgeist SDK17/18 rouges API, pin exact 2023 non disponible en binaire ; vrai pool Clang23→NVVM compile mais llc→SPIRV refuse inline asm. MLIR GPU hand-lowered→SPIR-V Vulkan (pas conversion CUDA automatique) | 5/5 qualité exactes, 1 555 200 codes réel ; ABBA GPU GLSL9,600/9,600µs vs MLIR7,936/7,904 (−17,5%), service p50 ~29µs tous. [Preuve](polygeist-probe/README.md) |
| SYCLomatic/AdaptiveCpp | vrai pool RC11 traduit et DPC++ SM89 compilé, PTX/cubin exact extrait ; SPIR64 OpenCL non Vulkan ; AdaptiveCpp libclc32/64 verts mais clspv SDK23 API rouge | CUDA Driver 6/6 bit exact, p50 GPU9,216µs natif et traduit, 20regs/0 spill ; pas runtime SYCL ni performance Vulkan ; MMA PTX émulé dans historique |
| SYCLomatic → AdaptiveCpp Vulkan (reprise) | clspv CE LLVM24 précompilé, AdaptiveCpp LLVM20 installé localement, vrai fichier SYCLomatic sans extension Intel, pont hôte de capacité ciblé, SPIR-V Vulkan1.2 extrait valide, 3/3 oracles exacts | 960×540 ABBA direct GPU8,192µs vs SYCL Vulkan11,392/11,520, service B41,161/47,975µs ; différence de soumissions, FP16 émulé ; [preuve](../../research_notes/Automatisation%20du%20portage%20Kirari/translation-probe/README-adaptive-vulkan.md) |
| SYCL/AdaptiveCpp FP16 natif (overlay privé) | 2 conversions de type demi dans le header, même source migrée, JIT `Float16` valide et 3/3 bit-exactes, 4/4 ABBA exactes | même runtime GPU11,440→9,152µs (−20%), service p50 médian40,810→38,363µs ; direct Vulkan8,192µs et CUDA9,216µs autres harnesss ; [preuve](../../research_notes/Automatisation%20du%20portage%20Kirari/translation-probe/README-adaptive-vulkan.md) |
| SYCL JIT direct Vulkan BDA sans runtime | 2 shaders bruts, 6/6 oracles exacts ×2, canaris/opérations non-nuls, 8/8 ABBA+BAAB exactes | même exécuteur logiciel GPU10,560µs→natif8,256µs (−21,8%), service30,348→27,913µs, 128 échantillons/bras. [Preuve](adaptivecpp-spirv-export/README.md), BDA non activé Kirari RC11 |
| SYCL JIT natif BDA vs Slang descripteurs | même vraie fixture, minuterie et boucle de soumission, oracles exacts 3/3 Slang et 8/8 temps | GPU Slang9,984µs vs SYCL8,240µs (−17,5%), p95 10,229→8,456, service30,039→29,027 ; [reçu](adaptivecpp-spirv-export/slang-vs-native-bench-gpu-v1/summary.json) |
| SYCL JIT logique descripteurs sans BDA | vrai IR final reproduit SHA JIT natif, un flag clspv retiré, Vulkan1.2 valide, 3/3×2 exact BDA OFF, 8/8 ABBA+BAAB | même boucle BDA/logique GPU p50 8,224/8,224µs, p95 8,595/8,458, service29,355/28,084 ; nécessite Int64 non activé RC11 |
| Pool 4 voies CUDA RC11 vs SYCL logique vs Slang vs MLIR | même entrée prefix FP16, mêmes oracles, 4/4 qualité x2 +16/16 postguards, 128 échantillons par bras | GPU p50 µs CUDA8,192 / SYCL8,224 / Slang9,952 / MLIR8,192 ; service9,542 /28,127 /35,966 /28,657. [Reçu](adaptivecpp-spirv-export/nvidia-portable-pool-bench-v1/summary.json), domaine horloge CUDA vs Vulkan distinct |
| CrossTL 3.9 | vrai pool TemporalFix extrait refuse alias pointeur device | Non exécutable, aucun chrono |
| Triton Vulkan fork | aucun release/artifact ; SDK23 et vrai lowering+TTIR transforms compilés, full Python frontend rouge API. Driver C++ reprend tous groupes vendor : deux vrais TTIR officiels abaissés, `spirv-val` **2/2 rouges** (capability half absente et backedge non structuré), pas de coopmat émis | Non exécutable valide pour les sondes, aucun chrono ; pas de patch pour masquer validation |
| TVM Relax/TIR | roues officielles 0.27.0.post1 ; import réel TFix FP16 exact, wheel **USE_VULKAN=OFF** | CUDA FP16 défaut rouge ; variante FP32 accumulations et NVCC verte (max/RMSE/p99 0,00824/0,000860/0,002631), service résident p50 2,601 ms vs Vulkan 0,321 ; DLight par défaut. Vulkan non exécutable dans wheel. [Preuves](tvm-portable-probe/README.md) |
| IREE custom dispatch | véritable C64 Slang externe, même shader 960×540, 33 177 600 éléments FP16 bit-exacts deux rejeux par bras | ABBA service Vulkan direct 0,544/0,550 ms contre IREE 1,364/1,379 ms (+2,5×, incluant VM/alloc sortie); pas GPU timestamps. [Reçus](iree-custom-c64/README.md) |
| HIPify/HIP Graphs/rocWMMA | conversion PTX spécialisée non automatique ; RDNA2 notamment différente | GPU AMD absent, non mesuré ici ; ne pas substituer une émulation |
| Arm ML SDK/VGF | échange TOSA/Vulkan data graph, RTX 620.70.06 sans VK_ARM_data_graph ni VK_ARM_tensors | Aucun temps GPU natif comparable ici |

Les notes détaillées et sources seront synthétisées à partir de `research_notes/Automatisation du portage Kirari/`. Un échec de compilation ou de parité est un résultat, pas une raison de fabriquer une mesure. Ajouter de nouvelles lignes seulement lorsqu'une exécution ou une preuve de limitation existe.
