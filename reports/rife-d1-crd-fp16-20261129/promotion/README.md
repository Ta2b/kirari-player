# D1 CRD — proposition post-verdict (non appliquée)

Périmètre : base stock `eb0e41a2` (mêmes fichiers CUDA RIFE que `45865593`) et le prototype opt-in exact déjà qualifié isolément. **Aucune compilation/qualification de ce nouveau patch, aucun GPU, aucun changement du produit ni du dossier d'intégration précédent. Ne l'appliquer pour promotion qu'après HDR/export.**

- `rife-d1-crd16-promote-after-route.patch` : diff incrémental à appliquer **après** `../integration/rife-d1-crd16-experiment.patch` sur un arbre isolé.
- `rife-d1-crd16-after-route-combined.patch` : même état final directement sur `eb0e41a2` stock. Les deux `git apply --check` passent sur leur base respective ; format clang-format-20 vert. Le second est le plus facile à reprendre. `work/` contient seulement les fichiers expérimentés, pas un nouveau worktree.

### Contrat

1. `try_native` et `try_cached` utilisent **exclusivement le stock** : plus de bool CRD dans le constructeur Net ni dans les chronos de sélection. Même clé de verdict pour A/B ; la nouvelle empreinte source déclenche une seule sélection stock à froid, puis ses choix/poids/tuiles/précisions/fin/colle sont repris normalement. Pas de migration automatique de verdict historique (simplicité et empreinte stricte). Un ancien verdict A peut être utilisé dans un cache privé pour une qualification volontaire à recette fixée ; il reste soumis à `try_cached` et `still_holds`. Jamais migrer le verdict expérimental B.
2. Le préfixe encodeur hybride Lite est réglé **avant** de décider CRD. Le moteur vérifie que le dernier bloc et sa colle à la volée sont déjà retenus, `staged=false`, encodages réellement HWC4. Tout autre chemin (16×4, CHW, colle à part, TensorRT, FP32 ou axe inconnu) ne fait aucun essai supplémentaire et conserve le stock. Le dernier lanceur possède aussi son garde exact 1080p HWC56, échelles et flot compact existant.
3. Si éligible seulement, une paire synthétique existante donne une sortie stock puis une sortie CRD, en réutilisant `trial_output` (direct/capture/rejeu). Le flot et le masque 5P sont contigus ; les sorties partent de NaN. Les `float` lus sont des promotions FP16 exactes ; comparer tous les bits, y compris le signe du zéro, et refuser NaN/Inf. Une autre paire réelle n'est pas nécessaire au chargement mais est couverte par le banc/exports indépendants. Aucune modification de la route, `staged`, `apart` ou tête.
4. Sans parité, ou refus CUDA nonfatal et drainage propre, remettre le pointeur stock. Toute voie perdue reste fatale. Effacer les graphes et encodages gardés après drainage, restaurer les compteurs de l'essai : le lecteur ne réutilise pas une capture pré-CRD. L'activation ne change pas pendant la vie du moteur. Le surcoût de démarrage (deux essais existants, copies hôte) reste à mesurer ; ne pas créer un autre tuner ou un cache supplémentaire sans preuve de nécessité.
5. Le patch représente une **proposition après qualification** : 4.25 exact manifeste motion 1080p Ada 60 SM est éligible par défaut, `KIRARI_AB_RIFE_D1_CRD=0` le désactive pour A/B. Lite reste uniquement opt-in `422` tant que la vraie chaîne large n'a pas été qualifiée. Il n'a pas de voie CRD CHW, ni de changement de menu. Si Lite reste naturellement 16×4 (historique `a0aa…`, encodage HWC4), ne pas le forcer en 32×4 et ne pas promettre un gain. Même remarque pour les anciens verdicts 4.25 `067f…` à `staged=1` : le patch peut être dormant, ce qui est le contrat voulu.

### Preuves à faire avant application

Les tests CPU nouveaux couvrent : identités et défauts de mode (4.25 défaut, Lite expérimental, `0` désactive), exclusion du non-large/natif/CHW, égalité finie stricte, différents bits, signe zéro, NaN, Inf et taille. RED de comportement dans une copie isolée : retirer `!staged` → le test narrow échoue ; remplacer comparaison des bits par `==` → le test zéro signé échoue ; retirer `isfinite` → Inf égal admis et test échoue ; activer Lite par défaut → test mode échoue. GREEN : restaurer le patch exact, compiler et lancer `[rife D1 CRD]`. En plus, test d'ablation de rollback dans une copie GPU d'essai : forcer temporairement `exact=false` lors de l'essai post-verdict, le journal doit indiquer « parité refusée, colle stock conservée » et la trace de production ne doit contenir aucune CRD. Ne jamais commiter la mutation.

```sh
git -C "$experiment_tree" apply --check "$combined_patch"
git -C "$experiment_tree" apply "$combined_patch"
cmake --build "$experiment_build" --target kirari_gpu_tests kirari_backend_tensorrt -j 2
ctest --test-dir "$experiment_build" -R 'rife D1 CRD' --output-on-failure
```

Relever ptxas/SASS Release réel SM89 (HWC4 128→124 registres, zéro spill/stack à confirmer), règles statiques complètes, tests matériels RIFE, Compute Sanitizer. Le microbanc ayant été effectué avec les mêmes noyaux, ne pas répéter son ABBA identique à chaque changement d'orchestration. Archiver plutôt la preuve d'exécution du lanceur réel et la garde de rollback. Le runtime garde normalement le stock si le CRD ne tient pas ; aucune promotion si crash/DeviceLost, perte de parité ou chemin inattendu.

### Banc utilisateur (pas de modification effective ici)

Le SDR 4.25 à recette identique est déjà mesuré dans `build/chantier-nvidia/rife-crd425-chain-abba-same-recipe` et trace same-recipe-v2/B : A stock 105 / B CRD 109 noyaux, 11 plans identiques, gains p50/p95 des deux ABBA. L'ancien gate pertes strict rouge est conservé. La règle prospective utilisateur est max 2 échéances/20 s, frais écartés stricts, pas de hausse répétée hors tolérance. **Pas de répétition de ce SDR identique avant la qualification HDR.**

1. Expérience opt-in existante : 4.25 HDR réel 165 Hz, puis 60/120 Hz physiques si on veut qualifier tous les modes. Toujours trace A/B et verdict stock large identique. Lite : d'abord constater le stock réellement sélectionné dans son cache privé signé. Si étroit, pas d'ABBA forcé. Si large HWC4, trace puis HDR/SDR avec même verdict/route. Caches : `/tmp/kirari-rife-verdict-v3-rife425-seed-20261129/profil/.cache/kirari` et `/tmp/kirari-rife-prewarm-20261129/runs/rife-body-signed/profil/.cache/kirari`. Binaire historique expérimental `/tmp/kirari-rife-verdict-v3.9Xrwaa/build/src/app/kirari` : vérifier module SHA, car cet arbre sert aussi à la distribution et ne contient pas forcément l'ancienne expérience.
2. Export chaîne exacte A/B : `build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv`, source FFV1 SDR 1920×1080/24 PTS/coupe 501 ms. Le script de référence `build/chantier-nvidia/qualifier-export-combine.py` montre la commande, mais **ne pas utiliser son ablation hybride↔TRT**. Même argv et verdict, seule la variable CRD diffère : `--present=open --seconds=1 --work-height=1080 --rife=2 --motion=rife --span-native --trt-cache-only --no-scene-map --keys=0.5:export-lossless=<A/B>.mkv` avec modèles SPAN/RIFE et `combine.configure` TemporalFix Light. Vérifier log export réellement mouvement/natif/CRD, 47 PTS 4K, même format/colormétrie, précision du demi-tick, coupe répétée et EOF ; `ffmpeg -v error -i <export> -map 0:v:0 -f framemd5 -` exactement égal pour A/B, SDR puis grade HDR FFV1 (tag PQ BT.2020 et log grade réel). Un export historique ≈97 Mio ; réserver 250 Mio libres, ne pas copier plans. Les seuils absolus ONNX du modèle restent ceux déjà qualifiés, cette comparaison supplémentaire vérifie précisément la non-altération de la chaîne existante.
3. Si HDR/export verts et nouveau patch autorisé, utiliser `promotion/chain_abba.py` (copie isolée du driver existant), **A env0**, B modèle explicite ; même clé et fichier de verdict contrôlé par SHA après le premier A, mêmes options/geometry trace et plans SHA, porte p50/p95 ≥1 %, `--loss-jitter-per20s 2`. Si le stock est étroit ou CRD non retenu après parité, le pilote s'arrête sans forcer la géométrie. Rapport de démarrage froid/chaud et VRAM à ajouter à cette campagne ; une trace diagnostique prouve qu'A ne lance que stock et B effectivement CRD en lecture (ancre NVTX, nœuds de graphe).
4. Seeks/reprise avec `--keys=3:Right,5:Space,6:Space` sur épisode long, distinct du chrono. Tester repli CHW/étroit et autre taille, aucun changement de recette ni CRD hors périmètre. Pas de promotion sur Ampere/Blackwell/Windows non mesurés, le garde Ada/Linux qualifié doit rester conservateur. Pas de tag/release ici.

Exemple du pilote post-verdict, après qualification et build explicitement autorisés :

```sh
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
driver=reports/rife-d1-crd-fp16-20261129/promotion/chain_abba.py
models=build/lecteur-zml/src/app/models
video='/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv'
base=(--kirari "$promotion_bin" --models "$models" --video "$video" \
      --private-cache /tmp/kirari-rife-verdict-v3-rife425-seed-20261129/profil/.cache/kirari \
      --model 425 --hz 165 --seconds 20 --start 220 --loss-jitter-per20s 2)
"$py" "$driver" "${base[@]}" --grade --system-hdr --require-hdr --out build/chantier-nvidia/rife-crd-postroute-hdr
"$py" "$driver" "${base[@]}" --grade --system-hdr --require-hdr --trace --out build/chantier-nvidia/rife-crd-postroute-hdr-trace
```
