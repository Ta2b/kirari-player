# Débrief du comparatif Kirari NVIDIA / portable — 30 novembre 2026

## Verdict

**Je retiens Vulkan natif Kirari + graphes ONNX et noyaux GLSL spécialisés comme première architecture portable.** Conserver Slang/MLIR pour des noyaux ciblés si une preuve de qualité, performance ou réduction de maintenance le justifie. Ne pas imposer IREE, TVM, MNN, Burn ni un second runtime de graphes. NCNN est le challenger neuronal le plus crédible de cette campagne, mais n'a pas battu le moteur complet existant. Garder la recette NVIDIA hybride TensorRT/CUDA : le backend portable doit reprendre ses rôles, graphes, poids et règles de cadence, pas convertir des plans TensorRT opaques ni recompiler tout CUDA à l'aveugle.

Ce verdict clôt le **comparatif local de sélection**, pas le chantier produit. Toutes les familles considérées ont une mesure, un vrai prévol/échec de construction ou une limitation matérielle/architecturale vérifiée. Plusieurs outils n'ont pas de résultat GPU portable ; ce ne sont pas des chronos négatifs inventés. Le seul matériel réel local est la RTX 4070 Ti, Linux, pilote NVIDIA 620.70.06. AMD, Intel, Apple et GPU Windows restent à qualifier. Les temps sont des p50, par rôle et périmètre explicités ; jamais une addition universelle ni une comparaison d'un microbanc à des images/s.

## 1. Runtimes neuronaux : ce qui remplace potentiellement TensorRT

Blocs ONNX réels isolés, mêmes poids/entrées et formes FP16, service résident en ms. Les voies à précision différente, no-MMA, reset/host dev sont signalées ; les parités sont documentées dans le [comparatif résident](trt-witness/comparison-resident.md) et la [matrice](MATRICE-PERFORMANCES.md).

| Runtime | TemporalFix B2 | SPAN C64 B4 | RIFE 4.25 B4 | Décision |
|---|---:|---:|---:|---|
| TensorRT FP16 (témoin NVIDIA) | 0,309 | 7,919 | 1,765 | Témoin par bloc, pas portable |
| **Vulkan Kirari FP16** | **0,321** | 9,104 | **0,382** | Meilleur candidat global déjà intégré |
| NCNN, stockage FP16 | 0,430 | **8,361** | 0,679 | Bon challenger bloc SPAN, à comparer si nouveau levier |
| NCNN, arithmétique FP16 | 0,463 | 8,390 | 0,667 | Erreurs plus fortes, recette séparée |
| NCNN FP32 | 0,501 | 17,619 | 1,264 | Précision différente |
| MNN FP32 + restauration D2D | 7,969 | 1107,830 | 22,951 | Rejets répétitions sans reset ; très loin du temps réel |
| IREE FP16 Ada | 2,385 | 69,243 | 5,095 | TFix/SPAN no-MMA ; écart important |
| Burn FP16 WGPU | 7,380 | 10,818 | 11,259 | Hôte dev, pas Release équivalent, pas gain évident |
| TVM, CUDA FP32 accumulations | 2,601 | — | — | Parité verte après intervention ; Vulkan absent du wheel |

Précisions : NCNN SPAN entier stockage FP16 ~70,38 ms malgré le bon B4 (Vulkan complet ~28–30 ms en lecture), donc pas de gain intégré. Le wheel TVM 0.27.0.post1 importait TemporalFix mais son premier FP16 défaut était rouge ; 11 convolutions promues à FP32 avec frontières FP16 et NVCC passent l'oracle, toujours ~8× plus lentes que Vulkan B2. Le codegen Vulkan de cette version n'implémente que coopmat NV, pas KHR cross-vendor. IREE a aussi exécuté notre SPIR-V C64 externe bit-exact (33 177 600 éléments) : direct Vulkan 0,544–0,550 ms vs IREE 1,364–1,379 ms de service, surcoût VM/alloc compris (~2,5×). Ce sont précisément des essais de remplacement des sous-graphes TensorRT, pas un remplacement de tous les noyaux CUDA.

## 2. Noyaux spécialisés et conversions automatiques

**Comparatif demandé ensuite avec la chaîne NVIDIA native :** vrai cubin CUDA RC11 SM89 (20 registres, 0 local/shared/spill) et trois shaders portables, input FP16 commun exact 3×1080×1920, pool 960×540, 4/4 gardes prospectives ×2, 16/16 bras chronométrés et revalidés. 4 blocs de 32 par candidat, ordre équilibré, grade hors microbanc. GPU p50/p95/p99 µs : CUDA **8,192/10,240/10,240** ; SYCL logique **8,224/8,394/9,158** ; Slang **9,952/10,218/10,839** ; MLIR **8,192/8,448/9,103**. Service p50 CUDA9,542 vs SYCL28,127, Slang35,966, MLIR28,657µs. Même travail et cadence des mesures, domaines API/horloge distincts ; ce n'est pas le coût de chaîne TensorRT/CUDA complète. [Reçu du comparatif à quatre](adaptivecpp-spirv-export/nvidia-portable-pool-bench-v1/summary.json).

| Piste examinée | Preuve et performance | Verdict |
|---|---|---|
| GLSL actuel, Slang, CubeCL | HALO C16 coopmat exact : 54,272 /64,512 /65,024 µs | GLSL gagne le noyau mesuré ; Slang/CubeCL utiles seulement au cas par cas |
| Slang SPAN historique | 13,8–14,6 ms ancien réseau, mais 63,81 dB au lieu de 75,57 requis ; accumulateurs FP32 ciblés 64,22 dB | Rejet, pas de chrono nouveau ni promotion à qualité différente |
| CUDA Graph → recette neutre Vulkan | deux vrais warps 1080p exacts : CUDA GPU 254–261 µs, Vulkan 225–226 µs, service voisin | **Retenu pour automatiser l'orchestration/dépendances**, pas une traduction PTX |
| Même recette, C64 conv+biais+ReLU fusionné réel | 33 177 600 codes exacts, CUDA Graph 336–341 µs GPU / Vulkan Slang526 µs, 337–338 vs551–554 µs service | CUDA ~1,55× plus rapide GPU ; la recette commune reste utile pour portabilité |
| MLIR GPU → SPIR-V | vrai pool TemporalFix abaissé manuellement, GPU 5/5 exact, GLSL9,600 vs MLIR7,904–7,936 µs (−17,5 %), service ~29µs | Aval valable et intéressant ; **pas conversion automatique CUDA→MLIR** |
| SYCLomatic → DPC++ / AdaptiveCpp | vrai pool CUDA source traduit, cubin SM89 exact, 6/6 bit-identiques ; GPU natif/converti 9,216/9,216µs. **Suite demandée :** AdaptiveCpp Vulkan construit, 3/3 exact, shader Vulkan1.2 valide ; codegen FP16 natif privé 9,152µs vs logiciel 11,440 (ABBA exact). SPIR-V extrait direct, même boucle Slang9,984 vs SYCL natif8,240µs (−17,5%) | Conversion complète réelle sur ce noyau, sans runtime SYCL à l'exécution directe, mais ABI BDA spécifique et vrai warp complet non migrable automatiquement. Pas encore intégration Kirari ni autre GPU. [Suite](../../research_notes/Automatisation%20du%20portage%20Kirari/translation-probe/README-adaptive-vulkan.md) |
| Slang RHI | 6/6 pool exact, même SPIR-V1.6 ; Vulkan direct8,192 µs vs RHI12,288 ; adoption même queue0 +3 VkBuffer sans copie exact768 codes | Fonctionnel standalone, ~4µs plus coûteux ici ; vraie queue Kirari index1/verrou impose fork/ABI/plusieurs TU, pas retenu |
| Polygeist | Source exacte configurée SDK17 et18 ; builds cgeist bloqués par API des deux côtés du pin LLVM2023 ; Clang→NVVM réel, llc retarget SPIRV refuse inline asm | Frontend CUDA→MLIR non exécutable ici. Ne pas écrire une migration API massive sans bénéfice démontré. |
| AdaptiveCpp PCUDA Vulkan | Source develop, LLVM20+LLD20 installés, libclc Vulkan32/64 exactes construites ; clspv épinglé refuse `LibraryOptionsContext.h` absent du SDK23.1.6. Aucun binaire exact disponible. | Non exécutable, pas de chrono ; historique SYCL C64 scalaire 13,723ms vs native .351–.374, autre recette. |
| Triton Vulkan fork | Module `VulkanTritonToLinalg` et TTIR transforms réellement compilés. Full Python frontend bloqué API `RegionSuccessor`. Driver C++ reprend tous les groupes `compiler.py`, 2/2 TTIR officiels abaissés mais SPIR-V **invalides** (matmul FP16 Float16 capability absente, pas de KHR coopmat émis ; vector-add backedge sans loop header). | Pas de GPU sur shader invalide ; garde non contournée. Ne pas imposer ce fork ni généraliser son état à Triton CUDA/ROCm. |
| CrossTL 3.9 | Trois sondes simples compilent Slang/SPIR-V ; vrai pool CUDA refuse alias device `p`, PTX/masks refusés | Pas de conversion générale convaincante |
| HIPify / HIP Graphs / rocWMMA | vraie fermeture C64 convertie, même exécution NVIDIA/IP, MMA PTX reste ; port RDNA compilé WMMA mais GPU AMD absent | Outil utile pour AMD spécifique, ne résout pas la compatibilité Apple/Intel ni PTX ; pas chrono AMD inventé |
| Arm ML SDK/VGF | extensions `VK_ARM_data_graph` et `VK_ARM_tensors` absentes sur RTX | Non exécutable natif ici; émulation non comparable |
| LuisaCompute | DSL + runtime, pas import CUDA C++, pas réutilisation native de notre ordonnanceur démontrée | Coût de réécriture non justifié ; ne pas créer un deuxième runtime expérimental |

Preuves : [automatisation](../Automatisation%20du%20portage%20Kirari.md), [recette graphes](graph-recipe-probe/README.md), [MLIR](polygeist-probe/README.md), [installation et prévol source](CONVERSION-PREFLIGHT-SOURCES.md), [CLSPV](CLSPV-TOOLCHAIN-20261130.md). Triton brut `build/chantier-nvidia/portable-triton-vulkan-source-v1/private-lower/`, `*-full.val.log`, source driver `triton-vulkan-lower.cpp` ; pas de modification des passes vendor. Les essais Triton ne valident pas son modèle de convolution, encore moins la lecture.

## 3. État de chaque modèle dans le vrai lecteur

Le comparatif 4K complet en lecture confirme 45,19 i/s pour NVIDIA, 21,61 pour le témoin Vulkan et 24,46 pour Vulkan optimisé. Les substitutions isolées du pool Slang, SYCLomatic et MLIR restent entre 23,37 et 24,36 i/s. La médiane GPU du RIFE Vulkan fusionné est de 19,13 ms, contre 57,41 ms pour le témoin. SPAN reste autour de 27,9 ms de médiane et absorbe plus des deux tiers du temps GPU des modèles du Vulkan optimisé dans ce passage. [Cadence, compteurs et totaux de lecture](portable-full-export-v1/RESULTATS-LECTURE.md).

Comparaison descriptive des meilleures preuves locales, pas un ABBA NVIDIA↔Vulkan complet à qualité strictement égale. Mesures NVIDIA RC11 exact public CUDA13.5/TRT11.5 ; Vulkan privé/stable stock selon ligne. Grade OFF sauf HDR distinct.

| Modèle | NVIDIA, résultat réel | Portable, résultat actuel |
|---|---|---|
| SPAN Balanced C64 | natif ~9,65ms p50,10,87 p95 sur lecteur ×7 ; duel dense historique CUDA10,02–10,08 vs TRT13,87–13,95ms | stock ~28–30ms vrai lecteur ; local autre géométrie ~40–41. Nouveau retune FP32 24×4→8 groupes : cinq captures **bit-exactes**, lecteur41,19→29,19ms (−29 %), mais résident22,64→26,04ms (+15 %), cadence23,46→31,00 Hz, encore non temps réel. |
| TemporalFix Light/Normal/Strong demi | encode ~0,125–0,13ms ; fenêtres Light2,31–2,68, Normal2,294, Strong2,527ms ; vrai froid/chaud et caches vérifiés | S1/S2/S3 oracles 84,48/84,36/84,32dB, first002 exact ; encode ~1,17, fenêtre10,7–11,4. Diagnostic conf_model2,169 + conf_pack1,668ms : cible concrète de réutilisation. |
| RIFE4.25 | fusion 2,61ms p50/3,46p95 ; vrai 45s ×7 SPAN+TFix 7067 confirmations (~157/s) | wide image 63,225→19,905ms p50, 34,327→45,94Hz no-SPAN/TFix ; stress78,94→57,70dB (tous≥55) et Nia ~86 chacun. B2 FP32 motion 2× stress67,147dB, Nia86,407, direct ring 1×/2× exact, lecteur 45,27Hz no-SPAN. |
| RIFE4.22 Lite | fusion1,996ms warm ×2 ; ×7 45s, 7070 confirmées (~157/s) | wide image57,945→26,330ms,36,281→45,891Hz ; stress78,94→66,59dB, Nia~86. Combined stage vert, vrai stock+S1 témoin span5,797<5,900s : arrêt avant mixed reader. |
| DistilDRBA v2 Lite | fusion warm .693ms, SPAN/TFix ×2 269 confirmées/6s ; 4K isolé9,740→6,703ms et plans plus petits | stock fusion3,66ms avec SPAN Balanced ~45Hz ×2, ~83,8Hz ×7 (manques397). C48 Performance + DRBA ×7 ~148,8Hz, **poids différents**. Chemin existant à préserver. |
| GMFSS Fortuna Union pure | GridNet native17,731ms vs TRT27,009, réemploi FeatureNet −2,740ms ; vraie cadence ~34–35Hz ×2, non 48. GMFlow 11.5 garde numérique non résolue. | Pas de port complet admissible ; attendre recette NVIDIA stable, ne pas promettre un moteur Vulkan GMFSS. |

En particulier, le vrai backend privé **combiné** RIFE wide + TemporalFix S1/2/3 (opt-ins séparés) + SPAN stock a compilé ABI66, catalogue stock public exact conservé plus 5 shaders RIFE. Stage RIFE4.25/Lite strict froid puis Nia chaud 4/4 (320 assertions, 11 plans nouveaux ; stress58,50/66,33 et Nia86,03/86,08dB), caches intacts. Le vrai lecteur 4.25 bilinéaire 4/4 cellules stock/mixed × TFix OFF/ON qualifié fonctionnel : stock 23,23/20,68Hz, mixed26,88/22,77Hz ; p99 visibilité90,92/103,04→60,61/66,67ms, non contigu. Ce n'est pas encore un moteur 48Hz stable ni une preuve de toutes scènes. Le mode motion B2 transposé avec vrai SPAN 2× donne 83,33dB Nia et ring exact, mais cadence initiale rouge (142 fraîches,230 manques). Retune améliore, ne résout pas encore. Le dual image/motion à clés distinctes est compilé et reste à qualifier matériellement.

## 4. NVIDIA : stabilité, release et obstacle réel

- `origin/main` stable de référence `6a7fe551…` sur 11.3 ; CI main exacte Linux/Windows verte, banc matériel Ada/Linux 15 groupes verts, 2 skips et aucun échec. La branche locale n'est pas identique (375 modifications utilisateur conservées). Prérelease **RC11** `fb6b1b58…` TensorRT11.5/CUDA13.5 publiée antérieurement, archives Linux et Windows construites ; Linux véritable lecture SPAN/TFix/RIFE/DRBA qualifiée froid/chaud, repli cache vide et coupes EOF. Windows GPU et autres SM non mesurés. Pas de nouveau push/tag dans ces expériences privées.
- Mise à jour 11.5 n'était pas une promesse de gain : mêmes poids, vrais caches et tests de release priment. Les optimisations NVIDIA récentes sans gain fiable (RIFE CRD lectures, TFix séparation libaji) ne sont pas promues. Strong plein format : lecteur fonctionnel mais dernier plan/Inspector/sidecar incomplets, cache chaud non qualifié.
- **GMFlow/GMFSS est le chantier réellement difficile.** TensorRT for RTX 1.7.1 stock et full-control rouges ; la divergence porte sur une propagation avant Add_28, les taps supplémentaires changent même les sorties et empêchent l'attribution. Témoin ORT CUDA EP FP32/noTF32 (100% CUDA, cuDNN exact) améliore 26/27 rôles, mais la translation échoue encore sur masque (56/74 flips vs184/187 TRT, min38,73dB <45). Même oracle ORT CPU FP32 sans changer graph/poids/entrée, seulement ordre du graphe optimisé→non optimisé, donne 8/9 et 24/32 flips, min42,375dB <45. Cela prouve la sensibilité du garde binaire à l'ordre de calcul, **pas** que chaque différence soit visuellement mauvaise. Ne pas relâcher silencieusement le seuil ou prétendre avoir résolu la qualité. Si aucun levier ciblé ne se dégage, décider explicitement de conserver la dernière recette stable et développer GMFSS déficitaire hors release ; pas de mode hybride RIFE/GMFSS réintroduit.
- Les branches distantes `codex/dev-nvof`, `codex/dev-cuda-direct`, `codex/dev-gmfss-rife-hybrid` sont conservées. Les effets optiques NVOF (parallaxe, décors, lueurs, plaques) insuffisamment fiables ne doivent pas revenir dans le chemin stable sur la seule foi d'un test isolé. Le HDR grade a un essai 11.5 séparé : ×7 20s, 2 686 confirmées (~134/s), 324 manques, pas de nouveau plan ; cet essai ne qualifie pas automatiquement les effets NVOF.

Sources NVIDIA : [bilan initial chiffré](../nvidia-bilan-provisoire-20261129.md), [RC11 réel](../nvidia-stack-upgrade-20261130/RC11-LINUX-PUBLICATION.md), [audit objectif](../nvidia-stack-upgrade-20261130/AUDIT-OBJECTIF-NVIDIA.md), [ORT CUDA et sensibilité oracle](../nvidia-stack-upgrade-20261130/gmfss-split-product/ort-cuda-control/README.md).

## 5. Installation et maintenance

LLVM/MLIR/Clang23.1.6, DPC++2026.2.0, LLD20.1.8 et pybind11 installés dans le chantier privé, aucun paquet système remplacé. SDK17 et18 testés puis retirés après incompatibilité Polygeist ; leurs listes de paquets et logs restent disponibles. Les archives de téléchargement inutiles (~1,4 Gio) et 39 caches extraits propres aux SDK retirés ont été supprimés ; aucune donnée personnelle supprimée. Environ 5,3 Gio libres au point de contrôle. Les libclc Vulkan32/64 exactes et les objets de lowering Triton restent disponibles. Une compilation LLVM intégrale pour Polygeist/clspv n'est pas un coût raisonnable de produit sans preuve d'avantage ; ce sont des limitations de toolchain précisément identifiées.

## 6. Plan après le comparatif

1. **NVIDIA d'abord** : garder CUDA spécialisé lorsqu'il gagne (SPAN, GridNet, glue/réemploi), TensorRT pour les blocs où builder/autotuning et garde donnent la meilleure recette. Clôturer les dernières preuves de release réellement possibles et définir le sort de GMFSS non stable. Pas de moteur utilisateur CUDA séparé.
2. **Porter le même contrat portable** : ONNX/poids et recettes versionnées par source, fenêtre, paire et instant ; code génération de dispatchs/ABI, cache et barrières, queue/cadence/pools de Kirari. GLSL natif et KHR coopmat là où les capacités exactes le permettent, fallback générique maintenu. Slang ou MLIR seulement si un noyau réel fait mieux ou évite une réécriture significative. Aucun second runtime imposé.
3. **Terminer la convergence** : unifier image/motion RIFE avec clés distinctes et catalogue attesté, qualifier caches froid/chaud/replis/seek/coupe/EOF, 1080→4K, SPAN retune dans contexte lecteur, TFix réutilisation de confidence, DistilDRBA intact, GMFSS une fois sa recette stable. Mesurer actual cadence et p95/p99, pas uniquement temps noyau. Comparer à grade OFF puis valider HDR séparément.
4. **Compatibilité externe** : tests équivalents AMD/Intel/Apple/Windows dès matériel disponible. Vérifier matrices coopératives, formats, stockages FP16 et fallback selon chaque GPU ; aucune promesse depuis la seule Ada. Une release stable requiert fidélité, cadence suffisante, démarrage et repli attestés. Ne pousser `main` que lorsque le périmètre choisi est réellement stable.

Ce plan conserve l'objectif complet : un lecteur NVIDIA hybride très performant et une alternative portable maintenable, sans substituer une simple démonstration de laboratoire au produit.
