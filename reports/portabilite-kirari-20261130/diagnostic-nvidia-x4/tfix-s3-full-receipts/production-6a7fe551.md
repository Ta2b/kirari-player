# Contrat du constructeur NVIDIA sur origin/main 6a7fe551

La branche de production `6a7fe551` active la voie `raw_vendor` du constructeur Linux. Le cache exige encore un reçu SHA uniquement pour `classic_prewarm` dans `src/prepare/builder.cpp:373`. Sous verrou et sans reçu, `src/prepare/cache.cpp:89–105` peut hacher puis réattester lui-même le plan ordinaire. Une erreur d'écriture du SHA après le renommage du plan est ignorée pour cette recette à `src/prepare/cache.cpp:208–213`. Cela explique le chargement cache seul et la persistance du plan même après une publication incomplète.

L'essai CPU recompile les unités `builder.cpp` et `cache.cpp` extraites avec `git archive 6a7fe551`. Il reprend la compilation Release avec `-Werror` de RC11 et les tests privés de durcissement. Le faux constructeur tourne dans un processus enfant et écrit de vrais fichiers dans un nouveau dossier sur un volume de travail privé. Les bibliothèques de support restent celles du banc de qualification RC11.

| Sélection | Résultat |
|---|---:|
| `[receipts]` sur le code de production | 5 cas rouges sur 8, 47 assertions rouges sur 92 |
| `[vendor]` d'origine sur le même binaire de test | 8 cas verts, 59 assertions vertes |

Les refus manquants concernent les journaux de construction invalides, les marqueurs de début et de réussite absents, les rapports Inspector manquants ou incomplets, les fichiers temporaires hérités d'une tentative précédente et l'auto-attestation en cache seul. La voie d'import signé testée reste valide.

Le correctif privé qualifié matériellement ajoute un reçu obligatoire à la voie brute ordinaire en gardant la vérification rapide par estampille. Il exige un journal et un rapport valides avant publication et ne réutilise aucun reste du premier essai. La recette certifiée classique garde le rehachage intégral. Le patch privé contient du contexte propre aux recettes certifiées GMFSS et DRBA4K, absentes de `6a7fe551`. Les fichiers cache et les tests helper/vendor de la base privée sont identiques à ceux de production avant durcissement. La rebase doit préserver le contrat d'origin pour ces recettes.

Les commandes de compilation et de lien, les sources extraites, le rouge ciblé et le témoin vert sont dans `build/chantier-nvidia/upgrade-11.5-20261130/production-6a7fe551-receipts-red-v1`. Aucun essai GPU ni changement de fichier de production dans cette vérification.
