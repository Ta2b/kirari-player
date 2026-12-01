# Staging : observer les codes de présentation sans regrader

29/11/2026. **Patch non appliqué**, aucun changement de défaut, aucune
compilation CMake ni exécution GPU. Voir `grade-history-observer-and-plate.md`
pour le diagnostic et la distinction grade CPU/historique GPU.

Artefacts : `snapshot-presented-staging.patch` (330 ajouts, 10 suppressions),
`snapshot-presented-probe.cpp`. Le patch ne remplace pas l'ancien snapshot PPM.
`git apply --check` passe sur le worktree courant. Il est compatible avec le
patch `reports/nvof-decor-20261128/suivi-local/snapshot-packed.patch` dans **les
deux ordres**, contrôlés dans des copies privées sans modifier les sources
partagées. Le packing de l'ancien raster reste distinct.

## Contrat de l'essai

`--debug --snapshot=essai.pq.ppm --snapshot-presented` implique vidéo seule
(sans UI, OSD ni sous-titres ajoutés par Kirari). Les sélecteurs de PTS et
d'interpolation restent ceux de `SnapshotFilter`. Sans un vrai `RingFrame`,
aucune capture. Les journaux identifient PTS/pair/instant/slot/signal/époque et
génération, ainsi que format, profondeur RGB, primaires, transfert et PPM8/16.
La capture est une observation de la cible destinée à être soumise, pas une
preuve que le compositeur/écran a effectivement présenté cette image.

| Situation de l'image déjà rendue / à rendre | Action du diagnostic |
|---|---|
| Composition gardée propre, lisible ou copiable | téléchargement du cache ou copie au même format vers texture host-readable |
| Composition gardée avec sous-titres incorporés | refus explicite au PTS, aucun second rendu |
| Composition gardée sans copie/readback possible | refus explicite, aucun second rendu |
| Composition directe sans overlays, cible lisible/copiable | rendu normal, lecture/copie avant UI |
| Composition directe non lisible ou avec overlays, cible `blit_dst` et format compatible | **unique** rendu vidéo vers propre texture même format/crop/couleur/mapping ; blit sur vraie cible puis overlays et UI ; téléchargement de la texture propre |
| Pas de capacité ou allocation refusée avant rendu | rendu normal et refus de capture ; aucune autre tentative mutable |

Dans la composition gardée, le booléen propriété du **contenu** est enregistré
lors de la composition, pas déduit des sous-titres de la demande actuelle.
L'absence de sous-titres ajoutés n'enlève naturellement pas un texte déjà
encodé dans les pixels de la vidéo. En cas d'échec du rendu propre ou de ses
overlays, le refus du rendu suit celui du lecteur, jamais un deuxième `compose`.
Le refus de capture consomme la tentative comme le snapshot historique, sans
prendre un autre PTS silencieusement.

Portée du format volontairement bornée : UNORM RGB mono-plan plein niveau,
host-readable au sens de la capacité libplacebo, disposition little endian
non opaque, non émulée et non retournée ; R/G/B de même profondeur 8/10/16 bits.
Le helper utilise à la fois `pl_fmt::sample_order`, `host_bits`,
`component_depth` et `pl_plane::component_mapping`. Le PPM16 élargit les
codes de 10 bits de manière injective, pas un nouveau rendu 16 bits ; PQ exige
`.pq.ppm` et vrai PQ BT.2020. SDR conserve la couleur de cible, PPM16 si les
codes dépassent 8 bits. Aucune conversion implicite PQ→SDR, ni de fichier
marqué PQ si la cible ne l'est pas. Une cible incompatible est refusée. Les
formats de sortie libplacebo/OS effectivement disponibles sont à vérifier sur
GPU. En particulier, aucune promesse que toutes les swapchains soient lisibles.

## Preuves CPU et statiques

Le petit probe reprend la récurrence shader `history = value+1` à 24 fps et
deux observations du même B. `LEGACY` simule le deuxième `compose` actuellement
présent dans `save_snapshot`, avec les mesures de zone A=.35, B=.44, C=.41.
Ce n'est **pas** un test d'une vraie exécution de libplacebo ; il prouve que
l'observation mutable du pointeur d'état a une conséquence sur la prochaine
zone, et teste la politique de route et le packing proposés.

Dans la copie privée Linux, avec les en-têtes `ajp-deps-main` effectivement
utilisés par le build Release :

```bash
g++ -std=c++23 -DLEGACY -O0 -Wall -Wextra -Werror \
    snapshot-presented-probe.cpp -o /tmp/legacy-probe
/tmp/legacy-probe
# same PTS observer: C=0.419512 reference=0.403091  (exit 1 / RED)

# Après application du patch DANS UNE COPIE : chemin vers son src.
g++ -std=c++23 -O0 -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
    -Wsign-conversion -Werror -I/COPIE/src -isystem "$HOME/ajp-deps-main/include" \
    snapshot-presented-probe.cpp -o /tmp/observer-probe
/tmp/observer-probe
# same PTS observer: C=0.403091 reference=0.403091  (exit 0 / GREEN CPU)
```

Route clean/cache/refus, packed RGB10A2 et BGRA8, absence de composante RGB
testées par le probe (assertions actives). Deux tests Catch2 staging dans
`options_test.cpp` ajoutent admission/CLI et contrôles de format. Ces tests
Catch2 sont syntaxiquement valides mais **non exécutés** à ce stade.

Syntaxe `-fsyntax-only` (pas de code objet), commandes de compilation exactes
de `build/linux-prefix-cuda-release/compile_commands.json`, seul changement :
chemin source vers la copie, son `-I.../src` avant l'original et suppression de
`-o ... -c`. `placebo_snapshot.cpp`, `placebo_screen.cpp`, `options.cpp`,
`options_test.cpp` : **exit 0** ensemble. Le compiler était GCC du preset,
`-Werror` et conversion/signe activés. Le vrai C++ et les caps des en-têtes
libplacebo compilent ; seule la validation réelle pixel/interop reste ouverte.

## Porte avant usage comme oracle

1. Appliquer dans le groupe de build approuvé, compiler app/test et exécuter
   le filtre `[app][options]`. Confirmer que l'ancien mode produit les mêmes
   octets qu'avant (avec ou sans patch de packing du décor).
2. Sur GPU réel observer le format négocié, notamment `rgb10a2` offscreen ;
   si refus cap, ne pas contourner par un second grade. Comparer le rendu
   propre normal d'une même cible à celui issu du mode clean et à la copie
   finale, avec/sans sous-titres et UI (exactitude du blit, dithering, overlays).
   Vérifier aucune inclusion des overlays dans le PPM, et que les overlays
   restent visibles sur la vraie cible. Ne pas traiter l'absence de fichier
   comme un résultat qualité vert.
3. Mire discriminante GPU A/B/C avec captures sur B : comparer C à A/B/C
   sans captures, et contrôler le RED par une séquence de deuxième rendu
   historique explicitement instrumentée. Tester mêmes PTS/générations,
   pause et redessin/cache propre, changement de taille, coupe/seek, SDR/PQ,
   erreur allocation et libération du dernier lecteur du slot. Validation
   Vulkan et traces de la queue avant toute revendication d'ordre GPU.
4. Même source + PTS et cartes exactes comparables (pas de carte voisine),
   clips continus réels et contrôles quiet. Le délai de readback/PPM peut
   déplacer l'admission d'une carte malgré l'absence de mutation temporelle :
   tracer ce délai et les paires exactes admises. Cette variante ne démontre
   donc pas que les comparatifs intégrés grade écran/préwarp précédents sont
   devenus verts. Aucun choix d'ordre de grade ou d'architecture de plaque
   n'est promu par ce staging.
