# Reprise CRD post-route : compilation distincte (préparation CPU)

État vérifié le 30 novembre : `crd-src` contient exactement dix différences par rapport à `src`, les dix chemins du patch post-route combiné SHA `e5f99f198cd0c06c204de27512b756799f99b8bee93e911b03f13221e1f8fc90`. `patch --dry-run --reverse --fuzz=0` réussit dans cet arbre. Aucune construction, aucune exécution GPU effectuée ici. Le candidat est séparé de `release-src`, `rebased-src` et du candidat de certificats.

Contrôles locaux déjà effectués : `clang-format-20 --dry-run --Werror` des dix fichiers patchés réussi ; syntaxe shell et Python réussie ; `config-build-crd.sh --plan` réussi et `--configure` refusé par la garde disque avant écriture du build (comportement voulu). Le `std::getenv("KIRARI_AB_RIFE_D1_CRD")` est couvert par l'exception textuelle `env: banc` de `check-no-getenv.sh` pour les campagnes A/B, pas par une dispense de la campagne de qualification.

## Commandes préparées

```sh
bash reports/nvidia-stack-upgrade-20261130/config-build-crd.sh --plan
# Seulement une fois ≥4,5 Gio libres et compilation autorisée:
bash reports/nvidia-stack-upgrade-20261130/config-build-crd.sh --configure
bash reports/nvidia-stack-upgrade-20261130/config-build-crd.sh --build
u="$PWD/build/chantier-nvidia/upgrade-11.5-20261130"
env KIRARI_AB_RIFE_D1_CRD=0 "$u/crd-build/tests/unit/gpu/kirari_gpu_tests" '*D1 CRD*'
env KIRARI_AB_RIFE_D1_CRD=0 "$u/crd-build/tests/unit/gpu/kirari_gpu_tests"
python reports/nvidia-stack-upgrade-20261130/stage-crd-exact.py "$u/crd-exact-stage"
python reports/nvidia-stack-upgrade-20261130/stage-crd-exact.py --verify "$u/crd-exact-stage"
sha256sum "$u/crd-exact-stage/stage-proof.json"
```

La configuration repart du vrai cache stock SHA `899d2823c569fbddf23e973a9d5249848033ce970198d2183e34125ce192d72f` ; elle reprend les pins explicités (`Release`, `89-real`, nvcc `/opt/cuda/bin/nvcc`, CMake 4.4, Ninja local, SDK TensorRT 11.5.0.63, `trtexec` raw vendor, `DEV_BACKEND_PATHS=OFF`, SPAN FP8 ON/FP16 AUTO, clés publiques et fixtures), mais ne copie ni cache interne ni objets. `KIRARI_SPAN_DERIVE_OUT` pointe sur une nouvelle sortie privée. Les cibles **`kirari kirari_gpu_tests`** suffisent pour construire app, backend TRT et backend Vulkan (dépendances du lecteur), les tests de règle CRD et les dépendances nécessaires ; le stage CMake Linux n'effectue que des symlinks vendor. Ne pas construire `all` ni `test` en vrac. Les trois en-têtes de structures modifiés commandent une reconstruction cohérente de tous leurs consommateurs, et non un remplacement/relink d'un seul `.o`.

Le calcul reproductible du digest CMake des `rife_*` et `warp_lib*` donne `bab2b88710f654e7` stock et **`d1c25c92430faf67` CRD**. Le digest GMFSS natif change aussi, puisque son glob comprend `rife_native*` ; ne pas réutiliser des verdicts natifs GMFSS du stock ni considérer l'expérience comme un candidat de release global.

## Disque et compilation

- `df` observé : 4,2 Gio libres sous le workspace, `/tmp` distinct presque plein (530 Mio restants), `/dev/shm` annoncé en lecture seule. Le build stock pèse 494 Mio sous `src`, 216 Mio sous `tests`, 9,6 Mio sous `CMakeFiles`; ses trois binaires finaux totalisent ~82 Mio. La marge de 0,7 Gio courante ne garantit pas une nouvelle compilation + stage + transitoires. Le script refuse avant de toucher au build si moins de 4,5 Gio ; réserver en plus l'espace des exports et traces avant GPU. BTRFS permet `cp --reflink=auto` pour les binaires du vrai stage, mais ce n'est pas une garantie de place libre en cours de compilation.
- Préserver les sorties CMake et ptxas (`crd-config.log`, `crd-build.log`), y compris les noyaux RIFE modifiés, registres/stack/spills, SM89 et commandes. La cible a déjà `--ptxas-options=--verbose,--warn-on-spills`; ne pas extrapoler les anciens chiffres 128→124 registres. Les cibles SPAN ont volontairement `89-real;120`, comme stock : ne pas réduire pour accélérer le build de cette comparaison.
- La configuration garde les options des tests matériels mais n'exécute aucun test matériel. Les unités Catch2 ci-dessus ne qualifient ni le noyau ni la parité GPU. Avant benchmark, compiler séparément la sonde indépendante documentée dans `reports/rife-d1-crd-fp16-20261129/`: vérifier son adaptation 13.5 et la parité des deux modèles/crops; Compute Sanitizer memcheck/racecheck/synccheck et traces. Lancer les règles locales statiques du dépôt ; l'ancienne pile et le patch post-route non compilé ne sont pas des preuves 11.5.

## Audit du branchement et du stage

- `requested` refuse hors Linux RTX 4070 Ti nom exact, SM89/60 SM, motion, 1088×1920 et stem/poids exacts. 4.25 est **default-on lorsque l'environnement est absent** ; 422 n'est permis que si `KIRARI_AB_RIFE_D1_CRD=422`. Tout lancement stock, même de simple préparation du verdict, doit explicitement mettre `=0`. Les scripts AB/BA historiques doivent être vérifiés au même titre.
- L'essai intervient après route native stock (cache valide ou choix frais) et éventuel encodeur hybride. Une route native large, gluée, non staged/HWC4 est nécessaire ; ensuite `use_d1_crd16` teste le lanceur/la première couche. Le candidat est accepté seulement si toutes les valeurs de flot et masque sont finies et identiques bit à bit à la sortie du témoin (zéro signé compris), sinon retour stock ; erreur fatale propagée. La parité de cette paire de mise en route n'est toutefois pas un oracle indépendant ni une vérification de plans réels. **`d1_crd16_one` peut encore appeler le noyau stock `glue_one` si `match_d1_sources<K>(g)` ou un garde de forme refuse à l'exécution** : même le log `retenu après parité exacte` ne prouve donc pas activation. Lancer séparément les passages de trace A/B démontrant CRD effectivement présent après ancre de lecture, et absence en stock, sans stock large parasite en B.
- `stage-crd-exact.py` est une surcharge isolée du script stock, pointant correctement sur `crd-src`, `crd-build/src` et leurs trois binaires réels. Elle ne réutilise pas les SHA historiques : création calcule les nouveaux, vérification les relie à leur source de build et aux fichiers copiés. Le script stock vérifie le lock NVIDIA et ses 8 membres, le manifeste/fetch des 16 ONNX et les liens exacts ; le script CRD vérifie maintenant aussi les quatre LUT sur leurs propres empreintes et le lien de stage, et refuse les binaires symlink en mode vérification. Le fichier `stage-proof.json` reste une déclaration locale mutable : conserver son SHA dans le journal externe de campagne et le contrôler avant chaque phase. Ne pas créer deux stages au même emplacement.
- Après stage, `env -u LD_PRELOAD LD_LIBRARY_PATH="$stage" ldd ...` et contrôle `trtexec --help` doivent prouver bibliothèque stage réelle et version 110500 b63; contrôler les chargements différés et `objdump` de l'interface (ABI 66/layout stock attendu, non mesuré). La construction lie sur le SDK et le stage exécute les octets verrouillés raw : ce sont deux périmètres différents à vérifier.

Ensuite suivre `RIFE-D1-CRD-QUALIFICATION.md` (verrous et cache privés, 4.25 en premier, ABBA et export bit-identique). Aucune modification de source du produit, aucun builder lancé dans cette préparation.
