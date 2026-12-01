# Coûts autour de SPAN et RIFE en lecture ×4

L’archive ABBA du 30 novembre compare le moteur NVIDIA hybride et le Vulkan B2 avec rejeu sur RTX 4070 Ti, pilote 620.70.06. Elle couvre six secondes du même passage, 1080p vers 4K HDR, SPAN Balanced, RIFE 4.25 ×4 fixe, grade avant warp, TemporalFix désactivé et FPS visibles. Les deux chauffes sont exclues. [Résultat lecture ×4](../graph-recipe-probe/rife-replay/RESULTATS-LECTURE-X4.md)

| Mesure par passage | NVIDIA hybride | Vulkan B2 avec rejeu |
|---|---:|---:|
| Instants confirmés sur 576 | 518–519 | 164–183 |
| Passes SPAN mesurées | 141–142 | 120–132 |
| Passes RIFE mesurées | 130 | 53–58 |
| Warps mesurés | 378 | 122–123 |
| Ingestion, p50 GPU | 0,081 ms | 0,110–0,111 ms |
| Mesures de paire, p50 GPU | 0,032 ms | 0,191–0,194 ms |
| Entrée RIFE, p50 GPU | 0,365–0,605 ms | 0,125–0,132 ms |
| Écriture du ring, p50 GPU | 0,280–0,283 ms | 0,288–0,294 ms |
| Warp et mélange, p50 GPU | 0,890–0,893 ms | 0,948–0,953 ms |
| Grade libplacebo avant warp, moyenne GPU | 1,599–1,681 ms | 1,513–1,552 ms |
| Relecture du ring, p50 GPU | 0,216–0,220 ms | 1,938–2,000 ms |
| Affichage GPU, p50 des lignes fraîches dans la fenêtre | 0,505–0,515 ms | 0,594–0,662 ms |
| Attente hôte de la mesure de paire, p50 | 0,01 ms | 27,07–30,01 ms |
| Attente hôte d’un slot, nombre et total | 520 et 5,85–5,89 s | 98 et 1,66–1,70 s |

Les étapes du fichier GPU couvrent toute la mesure, y compris les bords. La couverture d’affichage utilise la fenêtre de PTS demandée. Les temps d’attente, de rendu et de calcul peuvent se recouvrir. Le temps source→SPAN NVIDIA de 60,2–60,3 ms inclut le calendrier de soumission et le travail entre l’ingestion et la fin de SPAN. Il ne faut pas l’ajouter aux étapes ni l’interpréter comme un temps de convolution. La convolution seule n’est pas isolée dans ces traces. Les moteurs complets sont à 8,40–8,80 ms (SPAN) et 2,27–2,32 ms (RIFE) sur NVIDIA, contre 28,29–28,50 ms et 25,72–26,10 ms pour le Vulkan de l’archive. 

Les deux passages NVIDIA attestent l’utilisation de surfaces NVDEC sans copie hôte et de warps écrivant directement dans le ring de présentation. Le grade avant warp a néanmoins sa propre boucle GPU, avec écriture du tenseur vers une image RGBA16, grade libplacebo vers une seconde image, puis relecture en FP16 planaire. Cette relecture a été chronométrée sur 140–141 images NVIDIA et 119–131 images Vulkan. [Boucle de grade](../../../src/app/play/placebo_source_grade.cpp#L76)

**La relecture GPU porte des frontières de temps différentes.** CUDA place le premier événement après l’attente du sémaphore libplacebo et le dernier avant le signal du slot libéré. Vulkan enregistre l’estampille de début avant le travail qui introduit l’attente externe. Le groupement sépare ce travail quand l’attente n’est pas satisfaite par le groupe précédent. La mesure Vulkan peut ainsi contenir l’attente. Cet ABBA ne permet pas de déduire un rapport de vitesse des noyaux de relecture, ni de soustraire la moyenne du grade des médianes de relecture. [CUDA](../../../src/gpu/cuda/backend/tensorrt_kernels.cpp#L388) · [Estampilles Vulkan](../../../src/gpu/vulkan/backend/kernel_ops.cpp#L150) · [Groupement Vulkan](../../../src/gpu/vulkan/compute/queue.cpp#L250)

**Vérification courte de cette frontière.** Comparer dans un test d’interop deux runlets, l’un avec une timeline déjà signalée et l’autre libérée volontairement après 5 ms, même image, même shader et aucune attente CPU en production. Placer l’estampille de début Vulkan en tête du groupe qui porte l’attente, avec le travail et son estampille de fin dans le même groupe avant le signal de slot. Le coût d’exécution doit rester stable, l’attente doit apparaître seulement dans une mesure distincte et la sortie et les valeurs de sémaphore doivent être identiques. Garder la portée à la mesure tant que ce test est seul.

## Correction privée du profil Vulkan

Une soumission instrumentée place dans le même `VkSubmitInfo` l’estampille de début, le travail et l’estampille de fin. Les attentes déjà calculées par la file précèdent les trois commandes. Les signaux de fin restent ceux de la file, du travail et des slots, complétés par les valeurs internes des estampilles pour leur durée de vie. Le groupe conserve les règles qui isolent une attente externe des travaux précédents. Il n’y a ni duplication de l’attente ni nouvelle attente hôte. Le chronomètre de chaque soumission unique suit cette frontière, y compris pour l’ingestion. Les mesures globales des moteurs à plusieurs étapes gardent leur portée actuelle. [Patch Vulkan](vulkan-stage-after-waits.patch) · [Portée de l’attente Vulkan](https://docs.vulkan.org/refpages/latest/refpages/source/vkQueueSubmit.html) · [Estampilles Vulkan](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWriteTimestamp.html)

Le test de relecture part d’une image du ring déjà écrite puis attend un producteur qui signale après 80 ms. Le départ du travail et de ses estampilles dans le même lot prouve la frontière sans imposer de seuil de temps dépendant du pilote. Le test vérifie les valeurs de sémaphore, l’absence d’attente hôte pendant la soumission et la sortie relue à la tolérance RGBA16. Il injecte aussi un refus de soumission. Le signal de rattrapage doit partir sans qu’une ancienne paire de requêtes soit comptée. Avant correction, l’attente ajoutait un second `VkSubmitInfo` et le refus ajoutait une mesure. Après correction, lavapipe valide **57 assertions sur 4 tests** de profil et **188 assertions sur 14 tests** d’exécution. Compilation privée en Release avec `-Werror`. La couche de validation est absente. La mesure de l’effet sur l’ordonnancement et la cadence sur RTX reste ouverte, en particulier le coût de la barrière entre l’estampille et le travail. [Avant](vulkan-stage-before.log) · [Après](vulkan-stage-after.log) · [Exécution](vulkan-stage-compute.log)

## Essais NVIDIA

### Contrôle de lecture RC11 avec le profil de Tatoub

Le paquet public exact RC11 a été retrouvé localement par empreinte. Le prévol authentifie l’application, le module CUDA/TensorRT, les huit fichiers NVIDIA distribués, les deux modèles et les onze plans chauds historiques, puis isole le profil, son cache et sa LUT. Le profil de départ a la sortie HDR forcée et le grade désactivé. La copie active le grade, prévoit RIFE 4.25 ×4 fixe, garde SPAN Balanced, TemporalFix désactivé et les FPS visibles. La mise à jour automatique est coupée dans cette copie. L’application utilisateur et son cache sont préservés.

Le passage Wayland de six secondes a tourné sur RTX 4070 Ti avec le pilote 620.73.04. RC11 emploie SPAN FP16 natif, RIFE 4.25 fusionné mouvement en ×4 fixe et TensorRT 11.5 avec les plans existants. Les onze plans et le profil d'essai sont intacts. Le grade avant warp traite 137 sources et la sortie annonce HDR10 PQ. Wayland a confirmé 497 des 576 positions de la grille de la fenêtre. La grille de référence compte aussi les positions sautées par la politique de coupes, de dessins tenus et de cadence. Le fichier du lecteur donne 9,10 ms médiane et 10,74 ms p95 pour SPAN, 2,36 ms et 3,94 ms pour RIFE. Ces temps décrivent ce passage unique. Le journal confirme le chargement du look et de la table 129³. La LUT fusionnée de 65 points est absente du journal. [Reçu du passage](../../../build/chantier-nvidia/upgrade-11.5-20261130/rc11-user-profile-x4-v1/smoke-3/result.json)

Le garde accepte le panneau KDE seulement comme application graphique inactive et sous son chemin réel. L'analyse hors GPU du passage archivé reconnaît les libellés de route en anglais et en français et vérifie aussi la valeur Vulkan du pilote. [Harnais RC11](qualify_profile_rc11.py)

```bash
python_kirari=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
script=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/qualify_profile_rc11.py
out=build/chantier-nvidia/upgrade-11.5-20261130/rc11-user-profile-x4-v1
# Prévol déjà effectué dans ce dossier.
"$python_kirari" -B "$script" --out "$out" --run-local-authorized
# Relecture des fichiers du troisième passage sans ouvrir la vidéo dans le lecteur.
"$python_kirari" -B "$script" --out "$out" --verify-attempt smoke-3
```

**Essai CUDA de réduction de trafic.** Le flot FP16 d’une paire 1920×1088 représente 15,94 Mio et peut être relu plusieurs fois après une seule passe RIFE. Le lecteur a déjà `--warp-l2`, qui positionne une fenêtre de cache CUDA sur le flot sans modifier les calculs du noyau. Comparer A (réglage actuel) et B (ce seul drapeau) sur la même lecture ×4 en ABBA, avec une chauffe de chaque, le même grade et les mêmes modèles. Confirmer l’utilisation effective de la fenêtre L2 avant d’interpréter B. Garder le réglage seulement si le coût du warp baisse d’au moins 5 % sur les deux B, avec p95 de bout en bout et couverture au moins équivalents compte tenu de la variation A/A, et après parité du warp aux mêmes PTS. La réserve L2 peut retirer de la place à SPAN et à RIFE. Le gain est une hypothèse. Si la question porte d’abord sur le temps passé avant le SPAN de B, le drapeau `--span-b-ahead` l’enfile dans des conditions strictes avant l’attente du premier slot. Cet essai d’ordonnancement doit rester indépendant du test L2. [Fenêtre CUDA](../../../src/gpu/cuda/backend/tensorrt_warp.cpp#L112) · [Préparation de B](../../../src/app/play/upscale_span.cpp#L298)

**Résultat L2 sur RC11, pilote 620.73.04.** Deux chauffes, puis A/B/B/A. Les deux B annoncent 16 Mio de L2 réservé, avec une fenêtre maximale de 127 Mio. Les onze plans sont inchangés, le grade HDR reste actif et les PTS présentés suivent la grille ×4. Les médianes de warp gagnent 0,09 % puis 0,18 %. Les p95 augmentent de 0,45 % puis 0,90 %, et le retard p95 du lecteur augmente de 8,57 % puis 7,54 %. Les confirmations Wayland sont 516 → 519 et 518 → 518 sur 576 positions. La dérive entre témoins est de 0,09 % à la médiane et 0,36 % au p95 du warp. Le réglage est écarté pour cette recette. Les quatre passages et leurs deux chauffes sont conservés avec les commandes, les statistiques et les relevés GPU. Rejouer avec `--warp-l2-abba` à la place de `--run-local-authorized`. [Résultats bruts](../../../build/chantier-nvidia/upgrade-11.5-20261130/rc11-user-profile-x4-v1/warp-l2-abba/summary.json)

**Défaut reproduit et corrigé dans le chronométrage CUDA.** Le compteur d’événements avançait même si CUDA refusait une estampille de début ou de fin. Lorsqu’une paire d’événements avait déjà servi, cela acceptait une ancienne estampille. Une durée positive artificielle et une durée négative pouvaient même s’annuler dans un total. Le correctif rejette la paire si l’un de ses deux enregistrements échoue. Le test fait le tour des 16 paires, injecte les deux refus et vérifie que la mesure fraîche suivante passe. Résultat avant le correctif, 19 mesures et p95 de 33 ms. Résultat après le correctif, 17 mesures valides, totaux et p95 attendus. Ce test n’utilise aucun GPU et n’attribue aucun des écarts de l’ABBA à ces erreurs. [Correctif appliqué](../../../src/gpu/cuda/backend/gpu_timing.cpp) · [Test et reproduction](cuda_event_failure.cpp)

Reproduction CPU de ce reçu depuis la racine du dépôt.

```bash
python -B reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/read_profile.py \
  build/chantier-nvidia/graph-recipe-probe/nvidia-vs-vulkan-rife-x4-v1
```

[Reçu des quatre passages](abba.json)

Reproduction du test de chronométrage sur le poste, depuis la racine du dépôt.

```bash
set -e
probe=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4
source=src/gpu/cuda/backend/gpu_timing.cpp
tmp=$(mktemp -d --tmpdir kirari-cuda-timing.XXXXXX)
flags=(-std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -Wno-missing-field-initializers
       -I src -isystem /opt/cuda/include -isystem /home/ta2b/ajp-deps-main/include -DSPDLOG_FMT_EXTERNAL)
git show "198ac94c:$source" > "$tmp/gpu_timing.cpp"
c++ "${flags[@]}" -I "$(dirname "$source")" "$tmp/gpu_timing.cpp" "$probe/cuda_event_failure.cpp" -lfmt -o "$tmp/avant"
c++ "${flags[@]}" "$source" "$probe/cuda_event_failure.cpp" -lfmt -o "$tmp/apres"
status=0
"$tmp/avant" || status=$?
test "$status" = 1
"$tmp/apres"
```
