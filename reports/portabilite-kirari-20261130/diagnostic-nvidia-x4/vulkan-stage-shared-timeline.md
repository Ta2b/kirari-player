# Frontières de profil Vulkan et RIFE 4.25 emprunté

`vulkan-stage-after-waits.patch` est réancré au `queue.h` qui expose `submit_shared`. Il place les marqueurs de l'ingestion et du ring dans le même lot que l'opération et ses dépendances. `vulkan-stage-shared-timeline.patch` s'applique par-dessus et couvre le moteur RIFE NCNN qui soumet son propre `VkCommandBuffer` sur la file empruntée.

La soumission profilée d'un moteur emprunté suit cet ordre.

1. La file soumet le départ après la dernière valeur de la voie et toutes les attentes explicites. Le même `VkSubmitInfo` signale le point `ready`.
2. RIFE attend `ready` et signale son point `done` habituel. Le consommateur aval conserve ce point.
3. La file soumet aussitôt la fin, avec une attente sur `done` et un signal privé de retrait. Les noms du rôle et de la forme sont alimentés par la même paire.

Il y a deux marqueurs avec profilage, et les enregistrements du moteur conservent leurs ressources et signaux. La fermeture ne retient aucune vue RIFE. La paire reste réservée jusqu'au retrait des deux marqueurs. Si le callback refuse avant de soumettre, la valeur `done` proposée reste disponible pour la suite. Si la soumission du marqueur de fin est refusée après acceptation de RIFE, le résultat de RIFE et `done` restent valides et la mesure est abandonnée. Aucun de ces chemins n'ajoute d'attente hôte.

Ce chrono couvre l'intervalle de file qui commence quand les dépendances sont prêtes et se termine après le moteur. Il peut inclure un creux si la construction CPU du command buffer arrive après `ready`, ainsi que les effets de coactivité sur la file. Un chrono limité aux dispatchs NCNN demanderait des requêtes dans le command buffer emprunté. Les scopes génériques entourant plusieurs soumissions conservent leur sémantique. Les deux marqueurs et leurs dépendances ajoutent du travail au mode instrumenté. La cadence avec et sans profilage reste à contrôler sur le lecteur.

## Vérification et relance

Les patches empilés passent `git apply --check` sur une copie de l'état courant. Les unités C++ touchées et le nouveau test compilent en overlay avec les avertissements fatals. Le test `[shared_timeline]` tient une dépendance non signalée pendant la soumission, vérifie les trois `VkSubmitInfo`, l'absence d'attente hôte, le point publié et l'intégralité de la sortie FP32. Il vérifie ensuite un refus du moteur et un refus de l'estampille de fin, puis le rejeu sans mesure résiduelle. Les tests de profil du ring contrôlent son intégrité RGBA16 et la frontière de sa dépendance.

```bash
r=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4
b=build/kirari-bake/vulkan-shared-models-release
o=build/kirari-bake/vulkan-stage-shared-tests-v3
git apply --check "$r/vulkan-stage-after-waits.patch"
# Pour reproduire la construction, choisir une nouvelle sortie.
python3 -B "$r/build-vulkan-stage-shared.py" "$b" "${o}-rebuild"
```

Le script exige un build du backend partagé complet. Il copie les sources et archives affectées et lie le test et le module Vulkan sous la sortie privée. Lancements RTX uniquement sur le créneau du coordinateur, sous les deux verrous ZML et RTX et avec la garde graphique courante.

```bash
"$o/kirari_vk_backend_tests" '[stage_clock]'
"$o/kirari_vk_backend_tests" '[shared_timeline]'
```

Le cas de test emprunte le contrat de file via un calcul simple qui écrit un motif déterministe. Une mesure de lecture doit employer le module privé `$o/kirari_backend_vulkan.so` avec le paquet RIFE authentifié, ainsi que l'entrée et le ring du témoin. Relever les compteurs d'attentes et les stages moteur, ingestion et ring, et comparer flot et masque ou une sortie vidéo alignée avant de rapporter un effet de cadence.

Le binaire de test et le module Vulkan sont liés dans l'overlay v3. L'inventaire CPU de Catch2 recense cinq cas, dont la relecture du ring et la timeline partagée. Les deux binaires portent les nouveaux symboles attendus. L'overlay v2 correspond au build témoin, car Git découvrait le dépôt parent et ignorait les hunks hors du préfixe courant. Le script empêche cette découverte et exige que chaque fichier du patch change effectivement. Le module réemploie le membre `rife_ncnn_device.cpp.o` compilé après l'ajout de `glue_.prepare({})`. Le lecteur copié dans `$o/reader/kirari` découvre le module instrumenté placé à son côté. Reprendre le profil Vulkan privé et les chemins explicites vers les modèles de l'essai. Le RPATH conserve le SDK NCNN asynchrone du build témoin. [Reçu du lien privé](vulkan-stage-shared-build.json).

Le passage RTX v3 a révélé que le harnais du lecteur construit trois voies sur cette carte. Le test v4 construit explicitement une file logique unique avec `BackendQueue::create(context, false)`. Le marqueur, le callback, la jointure de retrait et le profil emploient cette même file. Seul l'objet de test est recompilé puis relié aux archives privées v3. Les sources de l'overlay de production sont identiques entre v3 et v4. L'exécutable v4 recense les cinq cas et son exécution RTX reste à faire. [Binaire v4 et reçus](vulkan-stage-shared-build.json).
