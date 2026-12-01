# RIFE 4.25 — regrouper les deux phases de la colle D1 étroite

**Verdict : prototype privé, exact sur le contrat CPU de la première tranche. Aucun CUDA compilé ou exécuté, aucun gain mesuré.** Le pilote A0 du 30/11 a retenu `staged=1`, `fused_end=1` (760 images nouvelles). La variante D1 CRD au pavage large ne s'exécute pas dans cette route. Ni sélection, ni seuil, ni repli ne sont changés ici.

## Frontière effectivement touchée

Dans `rife_native_glue.cu`, `glue_staged` regroupe déjà relèvement des Y, warp, attributs et première convolution dans **un seul noyau**. La tuile D1 16×4 lit un rectangle 33×9 à pas global 2. `stage_motion` et `warp_staged_tile` parcourent exactement les mêmes `q = threadIdx.x + n * 128`, sans barrière entre les deux. X complet n'est jamais écrit en mémoire globale. Le premier parcours écrit toutefois quatre FP16 de flot (`slot[16..19]`) et le masque FP16 (`slot[20]`) en mémoire partagée, et le second recharge les cinq valeurs pour écrire X[0..15].

`staged_grouped.inc` remplace seulement ces deux parcours pour D1, K=4, HWC4, échelles fixes 8/8/4/2 et accumulation FP16. L'arrondi flot vers demi, puis le décodage des deux paires avant le warp sont identiques ; le masque subit son passage demi comme avant, mais entre directement dans X[15]. L'instant reste X[14]. Le padding du flot garde ses quatre mots : la seconde tranche `glue_half` les relit pour X[24..27] puis exporte le flot compact de chaque pixel propriétaire (`r, col > 0`) vers `g.x`, lu par `rife_finish.cuh`. Pas de modification de cette vraie frontière globale, ni de X[16..31], du padding de convolution, des Y, des barrières, du pas 2, de l'ordre `conv(0)` puis `conv(1)` ou de la sortie de couche. Le halo hors image reçoit toujours seize zéros et n'écrit pas de flot. Le masque ne traverse plus le padding 20, que ni la convolution ni la seconde tranche ne lisent.

Déduit du source : 12 octets d'accès **logiques en mémoire partagée** évités par point valide de chaque tuile (8 relus pour le warp, 2 écrits et 2 relus pour le masque), soit environ 29 Mo par passe D1 1920×1088 incluant les halos répétés. Aucune baisse de capacité réservée en mémoire partagée, aucun lancement ni trafic DRAM retiré par construction. Le meilleur contre-argument est le code stock : les deux boucles dissocient les durées de vie des registres du flot et du warp. Un gain d'instructions partagé peut être effacé par des spills ou une occupation plus faible ; le compilateur peut aussi déjà éliminer une partie de la frontière. Ne pas sélectionner B si ptxas/SASS ou les mesures ne justifient pas le changement.

## Vérification CPU et génération (ne lancent pas NVCC)

Depuis la racine du dépôt :

```sh
p=reports/tfix-libaji033-20261130/rife-staged-phases
u=build/chantier-nvidia/upgrade-11.5-20261130
out=$(mktemp -d /tmp/kirari-rife-staged.XXXXXX)
g++ -std=c++23 -O2 -fno-strict-aliasing -Wall -Wextra -Werror \
  "$p/test_staged_grouped.cpp" -o "$out/staged-cpu"
"$out/staged-cpu"
python3 -B "$p/prepare_overlay.py" "$u/build/compile_commands.json" \
  "$u/crd-src/src/gpu/cuda/backend/rife_native_glue.cu" "$out/overlay"
```

Le test compile **le même corps** que l'overlay, avec des primitives hôte et un oracle en deux phases indépendant de son parcours. Il compare les 24 mots de chaque case (poison dans le padding non écrit) avec l'ordre des canaux, le regroupement pair/impair, les arrondis aux demi-ULP, le zéro signé et les halos d'images 1×1, petites, impaires et 1920×1088. Rouge avant ajout : mot de halo à zéro encore empoisonné ; vert : **8 179 tuiles, 58 299 912 mots exacts**. Ce test de frontière n'est ni un oracle de `warp_lib` ni une preuve pour les MMA, la dernière couche ou le résultat GPU.

Le générateur n'exécute aucun compilateur. Il épingle l'unité source et l'en-tête commun, écrit le témoin inchangé, la candidate et `manifest.json` dans un dossier neuf, puis affiche deux commandes reprises des options Release SM89 de la compilation existante. Il a été essayé sur le code du stage A0 (arbre `crd-src`, CRD désactivée par la recette de lecture), le témoin 11.5 et la source principale (`198ac94c`). Sur les deux arbres 11.5, D2 reste dans une branche séparée. Il n'y a aucun changement sur les stage/arbres existants. Fichiers privés générés : moins de 0,1 Mio par paire hors compilation.

## Après autorisation CUDA/GPU uniquement

1. Exécuter **séquentiellement** les deux commandes imprimées, même SDK/hôte/flags ; vérifier séparément les deux codes de retour. Le même `probe.o` privé est réutilisé, fichier plafonné à 4 Mio par la commande (un LOG par bras). Archiver registres/thread, shared, stack, spills et SM pour `glue_staged<4, true, true, 1, Acc::kF16>` ; comparer les instructions partagées dans le SASS si la différence présumée demeure. Ce couple compile la même TU, n'édite aucun binaire de lecture et ne relie rien. Si l'objet dépasse le plafond, ne pas augmenter le budget sans revoir la sortie.
2. Arrêt si erreur de compilation, nouveau spill cible, perte d'occupation estimée sans compensation, ou aucun trafic partagé supprimé au SASS. Si ça passe, utiliser un stage privé à part : A/B sans forcer quoi que ce soit, exiger `staged=1`, `fused_end=1` et confirmer par trace le noyau D1 HWC4 dans la grille naturelle 60×136×1. S'il change de route, l'essai ciblé n'est pas comparable. Avant chronos : comparer bits du flot compact, sortie de conv puis sortie vidéo et référence GPU indépendante, halos/formes impaires et jeux réels, `memcheck`/`racecheck`/`synccheck`/`initcheck` selon portée. Aucun résultat CPU ne remplace ces portes.
3. Seulement ensuite ABBA : mêmes entrées/plans/recette et pile NVIDIA, isolation noyau puis consommation par la fin, puis lecture combinée. Une amélioration de la colle qui n'améliore pas la chaîne ou s'accompagne d'un écart d'image n'est pas un motif de promotion.

## Résultats du 30/11 — parité isolée, route lecteur non comparable

Les deux variantes Release SM89, CUDA 13.5.37, ont une seule barrière rapportée par `ptxas`, ni stack ni spill. A → B : 80 → 122 registres/thread, 2 376 → 2 344 instructions SASS statiques et 125 → 122 LDS+STS statiques (LDSM inchangées). Le calculateur SDK `cudaOccMaxActiveBlocksPerMultiprocessor`, alimenté par la RTX 4070 Ti locale et les attributs `ptxas`, donne **4 → 4 blocs/SM**, soit 33,33 % théorique. À 128 threads et 19 824 octets de mémoire partagée dynamique, la limite partagée reste 4, la limite registres passe de 6 à 4, occupation mesurée inconnue. Sur 1920×1088, les 60×136 blocs de 16×4 sorties couvrent exactement la grille de sortie 960×544 ; le halo reste borné. Il n'est pas question de changer le nombre de threads ni les launch bounds pour cet essai.

La [sonde de parité](micro-parite/) se lie à chaque objet authentifié et appelle le noyau D1 étroit réel sur cinq cas synthétiques discriminants. Les deux sorties complètes (56 716 mots FP16 par bras, flot + première convolution) ont le même SHA `a71a8c0a…` et `cmp` passe. Les cas clairsemés contrôlent les deux tranches de canaux avec oracle CPU exact ; le cas dense contrôle l'accord A/B et le flot de référence sans postuler l'ordre d'arrondi du MMA sur la convolution dense. `memcheck`, `synccheck`, `initcheck` et `racecheck` : exit 0 et mêmes sorties pour B. C'est une preuve locale de frontière, pas une mesure ni une parité vidéo intégrale.

[`relink_reader.py`](relink_reader.py) a produit le module privé `3ae05cfb…` avec le même ELF public qu'A0, en isolant les empreintes de verdict RIFE et GMFSS ; un seul objet CUDA a changé. Le court essai du lecteur sur TensorRT 11.5, onze plans en cache, a présenté une chaîne fonctionnelle. Cependant, **A0 choisit `staged=1`, B choisit `staged=0`** au moment du nouveau réglage. Ne comparer ni les FPS ni l'image des deux lectures comme si le noyau changé avait été actif en B. Ne pas recopier le verdict d'A0 ni relancer le réglage en boucle pour obtenir le résultat souhaité. Avant de donner à cette piste davantage de temps, préférer un essai contrôlé 1920×1088 du noyau avec son consommateur, et ne revenir au lecteur que si ce résultat le justifie.

Preuves locales : `build/chantier-nvidia/upgrade-11.5-20261130/rife-D1-staged-{reader,reader-smoke,micro-gpu}-20261130/` et `rife-staged-pair-ptxas-20261130/`. Rien n'est activé par défaut.
