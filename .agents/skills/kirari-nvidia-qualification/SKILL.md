---
name: kirari-nvidia-qualification
description: Qualified CUDA C++ and TensorRT development for Kirari Player. Use for changes to CUDA kernels, PTX/SASS, CUTLASS, CUDA graphs, NVIDIA inference models and TensorRT builder/runtime/packaging. Requires compiler inspection, independent numerical parity and engine inspection before promotion.
---

# Qualification NVIDIA de Kirari

Lire les règles du dépôt et les skills Kirari de banc GPU, fidélité vidéo et revue scientifique si leurs périmètres s'appliquent. Ne pas importer les hypothèses d'un projet LLM ou d'un benchmark PyTorch dans ce lecteur vidéo sans les vérifier.

## CUDA : preuve de compilation obligatoire

- Figer le GPU SM cible, les versions `nvcc`, `ptxas`, pilote, runtime, compilateur hôte, les flags et le commit. Construire en Release avec les mêmes options que le témoin.
- Pour chaque noyau CUDA modifié, conserver la sortie réelle `ptxas -v` / `nvcc -Xptxas=-v` de la compilation pertinente. Relever pour les noyaux concernés registres/thread, mémoire partagée et constante, stack, spill loads/stores et architecture émise. Comparer témoin et candidat ; si JIT ou un autre compilateur, conserver son diagnostic équivalent et expliquer la limite. Ne déclarer ni baisse de spill ni hausse d'occupation sans preuve.
- Si une hypothèse repose sur les instructions, inspecter le PTX/SASS avec `cuobjdump` ou `nvdisasm` et identifier les instructions réellement émises. Un `mma` dans le source ne prouve ni le code machine ni la latence. Si nécessaire mesurer les métriques ciblées Nsight Compute (registres, occupancy, stalls, DRAM/L2, instructions), puis chronométrer sans profileur.
- Exécuter Compute Sanitizer `memcheck` sur la variante ; `racecheck`, `synccheck` et `initcheck` selon les dépendances et buffers modifiés. Archiver les retours et erreurs. Si ce contrôle est indisponible, qualification incomplète, pas de promotion implicite.

## TensorRT : audit Engine Inspector obligatoire

- Vérifier la version installée, les en-têtes et l'aide effective `trtexec --help` et, lorsqu'elle existe, `--helpBuildRoute`. TensorRT 11 impose le typage fort : ne pas réintroduire les options faibles de TRT 8/10. Vérifier les formats d'E/S contre les bindings et le consommateur réel, pas seulement contre le parseur.
- Archiver commande exacte, modèle/poids/dérivation et SHA, profils min/opt/max ou statiques, type/accumulation, route de tactiques, cache, workspace, pavage/L2, auxiliaires, matériel/SM, OS, pilote/CUDA/TRT et ABI plugins. Séparer recherche et chemin de production ; ne jamais réutiliser un plan ou timing cache sous une identité incompatible.
- Exiger `--profilingVerbosity=detailed --exportLayerInfo=…` ou un export équivalent `IEngineInspector` pour chaque candidat retenu. Relever formats, dispositions, tactiques, couches de conversion/Reformat, poids, allocations persistantes et contexte, et coût des frontières avec leurs consommateurs. Les nœuds de backend compilateur ne sont pas nécessairement des couches ONNX ; distinguer observé et inféré.
- Mesurer désérialisation, warm-up, capture/rejeu et première image séparément. Tester plan absent/incompatible et repli effectivement utilisable sans constructeur. Un profil connu sur Ada ne qualifie pas Ampere, Blackwell ou Windows.

## Parité numérique avant mesure de performance

- Fixer l'oracle indépendant (ONNX Runtime CPU FP32 ou primitive de référence), entrées réelles et synthétiques, précision, formats, padding, sémantique de flot, PTS et seuils AVANT l'essai. Utiliser des sorties intermédiaires et finales ; changement exact d'ordonnancement → résultat bit à bit lorsque le calcul est inchangé.
- En arithmétique différente, rapporter PSNR par image ou sortie, erreur maximale et p99, et nombre NaN/Inf ; appliquer les seuils Kirari justifiés par modèle. Couvrir bords, dimensions irrégulières, coupes, poses tenues, mouvements/occlusions, HDR/SDR, seek et EOF. Ne valider ni l'interpolation ni la fidélité temporelle avec un PSNR global unique.
- Comparer à effort et qualité équivalents. Témoin isolé → bloc et consommateur → chaîne complète. Un seul essai/builder chronométré GPU à la fois, sous le verrou du chantier. ABBA, p50/p95/p99, VRAM, température/fréquence/puissance ; vrais retours de présentation séparés des soumissions. Garder aussi les résultats négatifs. Pas de promesse de gain basée sur une extrapolation.

## Outils et confidentialité

- Privilégier `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `ncu`, `nsys`, `compute-sanitizer`, `nvidia-smi`, `trtexec` et clangd locaux. Préférer une trace courte Nsight Systems pour le chemin critique, puis Nsight Compute ciblé ; le verdict vient du banc sans profiler.
- Le MCP CUDA Docs NVIDIA ne sert qu'aux recherches génériques de documentation/API. Ne jamais lui envoyer code privé, poids, journaux, traces, données utilisateur ou secrets. La télémétrie et l'analyse de rapports restent locales. Ne pas lancer de boucle autonome, installer des dépendances ni modifier horloges/GPU sans l'autorisation du chantier.
- Si les preuves compilateur, parité, inspection moteur ou mesures sont absentes, indiquer précisément ce qui reste à qualifier au lieu de déclarer une optimisation terminée.
