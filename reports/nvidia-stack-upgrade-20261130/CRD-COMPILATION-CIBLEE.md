# RIFE D1 CRD : preuves de build ciblées, CUDA 13.5 / SM89

Base stock 11.5 de `6a7fe551b8b9d149272efc0d48335818050f08fb`, CMake/Ninja Release (`89-real`), NVCC et ptxas 13.5.37, GCC 16.2.1, pilote installé 620.70.06. Le patch post-route reste séparé (`e5f99f198cd0c06c204de27512b756799f99b8bee93e911b03f13221e1f8fc90`). Les scripts réutilisent les commandes du Ninja stock et ne modifient ni ses objets, ni les sources du produit, ni la garde de 4,5 Gio de la compilation complète. Aucun GPU lancé.

## Mesuré localement

- `rife_native_glue.cu` compilé en stock et CRD avec les options Release `-O3 -DNDEBUG`, `--ptxas-options=--verbose,--warn-on-spills` et `-Werror=all-warnings`. Dans `build/chantier-nvidia/upgrade-11.5-20261130/crd-targeted-build/` : commandes, versions, SHA et journaux ptxas complets. 66 entrées stock, 68 CRD ; les deux seules nouvelles entrées sont `glue_conv_kernel` D1 HWC4 large FP16 CRD à trois/quatre sources. Pour ces deux formes : **128 → 124 registres par thread**, une barrière et 640 octets de mémoire constante stock comme candidat, zéro stack/spill store/spill load des deux côtés. Pas de mémoire partagée statique rapportée ; le lanceur réutilise la mémoire partagée dynamique du stock. Cela ne mesure ni l'occupation, ni la latence, ni l'activation réelle de CRD.
- `rife_native_net.cu` compilé en stock et CRD : cubins SM89 vérifiés par `cuobjdump`, mais aucune entrée device et seul `0 bytes gmem` dans chaque journal ptxas. Après un contrôle textuel initial trop strict, la reprise isolée `--continue-net` s'est terminée avec succès ; SHA objet candidat `4d240a6de689822142443318abe991b5cc331e186436f8ae4a729e0d093a20ab`. Le manifeste SHA contient les quatre objets des deux unités ciblées.
- `kirari_gpu_tests` : recompilation `rife_native_verdict_test.cpp` et `guarded_relay_test.cpp` (ce dernier lit l'arbre source candidat), puis relink de la commande Ninja originale avec seulement ces deux objets substitués. `KIRARI_AB_RIFE_D1_CRD=0` : **3 cas CRD, 29 assertions** ; suite entière sans GPU : **75 cas, 10 955 assertions**. Journaux et SHA dans `build/chantier-nvidia/upgrade-11.5-20261130/crd-targeted-tests/`.
- Lien de contrôle CPU : les 38 objets CUDA stock du Ninja, dans le même ordre, ont produit une archive mince GNU privée. Le module TensorRT stock relinké par la ligne Ninja (`--no-undefined` intact) est **bit-identique** au stock (`bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4`). Manifeste d'objets/archives/Ninja stock revérifié ; seul le `.so` de contrôle transitoire a été supprimé après comparaison. Preuve dans `build/chantier-nvidia/upgrade-11.5-20261130/crd-stock-thin-link-proof/`. C'est une preuve de méthode avec les objets stock, pas un lien CRD.

## Fermeture de la variante avant le relink

Les dépendances Ninja stock incluent **17 `.cu` et 16 `.cpp` TRT** avec les chemins exacts des en-têtes CUDA modifiés, dont `rife_native_net.h`, qui ajoute un membre virtuel. `gmfss_trial.cpp` est un 17e objet C++ à reconstruire pour l'empreinte GMFSS. Les chemins homonymes `src/gpu/vulkan/backend/rife_fused_engine.h` ne sont pas touchés : aucun objet Vulkan de cette fermeture ; app et frontière ABI publique inchangées dans le diff. Refaire cette vérification sur les objets figés utilisés et rejeter toute dépendance périmée ou non traçable.

Les empreintes doivent évoluer, sans réutiliser les verdicts : RIFE `bab2b88710f654e7` → `d1c25c92430faf67` dans `tensorrt_rife_fused.cpp` ; GMFSS `1be4e6c4ec6dcf0b2b393bfe1fc0d4fd24445c864d0b19a45ef6388d5eae5be3` → `caed23d13c732970d0762c12c3bc0fd2079f48755b8c1b6a971785c77ed1f22e` dans `gmfss_trial.cpp` (sha du CMake, versions/flags et glob trié, reproduit à l'identique sur le stock).

Le relink expérimental peut substituer uniquement cette fermeture et conserver l'ordre prouvé de l'archive mince. Le plan en lecture seule a été vérifié :

```sh
python reports/nvidia-stack-upgrade-20261130/plan-crd-closure.py
# Uniquement après feu vert créneau CPU/NVCC, hors lot GPU protégé :
python -u reports/nvidia-stack-upgrade-20261130/plan-crd-closure.py --run
# Une fois closure.sha256 produit et selon le budget d'extents Btrfs :
u="$PWD/build/chantier-nvidia/upgrade-11.5-20261130"
python -B reports/nvidia-stack-upgrade-20261130/stage-crd-exact.py --closure "$u/crd-closure-exact-stage"
python -B reports/nvidia-stack-upgrade-20261130/stage-crd-exact.py --closure --verify "$u/crd-closure-exact-stage"
sha256sum "$u/crd-closure-exact-stage/stage-proof.json"
```

Les 32 compilations restantes représentaient 22,91 Mio d'objets et 232,07 secondes cumulées sur le stock ; réserver ~5 min, pas de valeur mesurée pour ces compilations CRD. Avec les preuves précédentes et une sortie de taille stock, l'estimation persistante est 94,42 Mio hors stage. Le script observe les fichiers temporaires et impose un plafond par fichier correspondant au budget restant ; il abandonne si le total apparent atteint 100 Mio, ou si la marge avant le lien est trop faible. Sans archive pleine, sans copie de modèles ou de bibliothèques et avec un seul processus de compilation à la fois. Un stage ultérieur doit utiliser des reflinks obligatoires pour les binaires (aucun repli copie) et réauthentifier les modèles, bibliothèques et LUT, sans écraser de stage existant.

## Réalisation de la fermeture et du stage

`--run` a terminé avec code 0. Les 32 nouveaux objets, les 2 objets CRD préparés et l'archive mince de 38 membres ont produit `build/chantier-nvidia/upgrade-11.5-20261130/crd-closure-build/kirari_backend_tensorrt.so` (SHA-256 `1ebed6bac186306d5f9bc6d1b029bf6d2a71628781fa14ed46c6d822d43ba38a`). Environ 3 min 03 s entre la création du dossier et la fin du manifeste ; 95,59 Mio apparents en fin de liaison, preuves antérieures incluses, sous la surveillance du plafond. Aucun temporaire de compilation résiduel. Le module conserve l'interface exportée et les dépendances ELF/RUNPATH stock ; `objdump` mesure ABI 66 et layout `0xb7be1118b57903de`, tous deux identiques au stock. `nm` trouve `d1_crd16_one` pour K=3 et K=4, `cuobjdump` trouve les deux cubins `rife_native_glue` et `rife_native_net` SM89. Les SHA des entrées de lien stock et des sorties du candidat ont été revérifiés indépendamment après le lien.

Stage neuf créé et contrôlé en mode `--closure --verify` sous `build/chantier-nvidia/upgrade-11.5-20261130/crd-closure-exact-stage/`. Les 8 membres NVIDIA, 16 ONNX et 4 LUT ont été réauthentifiés ; `ldd` avec `LD_LIBRARY_PATH` du stage résout `libnvinfer.so.11` du stage et aucune bibliothèque manquante. `btrfs filesystem du` mesure **0 octet exclusif** pour chacun des trois binaires clonés. Le manifeste de fermeture a pour SHA `357bec0fc27b00371d3d3417ed67166905a42ae8f8af723c864439f554ee5f5d`, et `stage-proof.json` `878ac760628ca9f77aafb06b6441ea6a97438bfe18c0b79d1a380cd6ddcf4af2`. Aucun autre stage n'a été modifié.

La qualification indépendante GPU reste à faire : parité, sanitizer, traces d'activation, lecture et export A/B. Les spécialisations liées ne prouvent pas leur activation, et la baisse du nombre de registres ne mesure pas un gain en lecture. Utiliser `KIRARI_AB_RIFE_D1_CRD=0` explicitement pour le témoin avant toute campagne, et suivre `RIFE-D1-CRD-QUALIFICATION.md`.
