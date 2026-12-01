# GMFSS : conserver le choix de précision sans supprimer sa garde — 29/11/2026

## Contrat et Red/Green

Base stable `e70b1108a1280d916421b4627f6510ab85ae1706`, RTX 4070 Ti SM8.9, TensorRT 11.3 build99, Linux Release. Les quatre plans signés de test déjà qualifiés sont présents dans un cache isolé ; aucun constructeur. RED réel : 34,768 s jusqu'à la première image visible, aucun verdict conservé. Les 11 convolutions de la paire et 45 de la fusion sont réglées, puis toutes les précisions de chaque morceau sont comparées à nouveau à chaque lancement.

Le correctif conserve seulement les mélanges positifs, pas une autorisation d'ignorer la garde. Fichier borné, versionné et analysé strictement ; l'identité comprend carte/UUID, pilote Cuda, runtime CUDA/TensorRT, configuration de compilation et sources natives, manifeste, SHA des plans, trajet et seuil. Toutes les sorties de la paire (14) et la sortie de fusion sont revalidées contre le plan TensorRT actuel : ≥45 dB et à moins de 1 dB sous le verdict initial, puis nouveau banc intercalé de 11 tours, seuil de gain de 2 % inchangé. Absent, incompatible, illisible ou non confirmé : recherche complète ; les erreurs de calcul gardent le comportement de repli existant. Les forçages de banc désactivent la lecture et l'écriture de l'indice. Aucun noyau, graphe TensorRT, poids, seuil ou option publique modifié. Les tactiques de convolution, l'essai GMFlow et les variantes de fusion restent réglés à chaque lancement.

## Mesures de démarrage — même source et mêmes plans

Profil 1080p GMFSS ×2, SPAN Balanced natif, Wayland 165 Hz, sortie SDR gradée (LUT utilisateur absente dans le profil de test), lecture 3 s. Alternance A/B/B/A après création de l'indice par un passage séparé. Le code de test exige moteur natif réellement actif, images visibles, zéro import ou construction supplémentaire et empreintes des plans inchangées.

| Cas | Première image visible | Images fraîches / confirmées |
|---|---:|---:|
| A1, témoin RED | 34,768 s | 109 / 88 |
| B froid, écrit les deux indices | 34,724 s | 109 / 88 |
| B1 chaud | 22,696 s | 108 / 85 |
| B2 chaud | 23,090 s | 108 / 84 |
| A2, témoin | 34,483 s | 109 / 89 |
| B, couple d'indices altéré (DB fausse + texte tronqué) | 35,480 s | 109 / 91 |

Médiane de deux passages : 34,626 → 22,893 s (−33,9 %). Le faux verdict numérique est refusé et le verdict tronqué ignoré : recherche complète des deux unités et réécriture, sans nouveau plan. Pas de promesse d'amélioration du débit : la lecture de 3 s reste nettement sous le 48 i/s voulu, avec quelques PTS de moins sur les deux passages chauds ; aucune promotion de nouveau calcul sur ces chiffres.

Après correction du contrôle statique des variables de banc (mêmes conditions, appels littéraux exigés par CI), **module final** SHA `8761b33cd6e6653bc651f2834bb7cc94e1f0432c3607c68ee25ed5a7d1e59047` : invalidation par identité de sources testée avec les deux anciens indices encore présents, écriture de deux nouveaux en 34,784 s, conservation byte à byte des anciens. À chaud 23,174 s (108/88) et nouveau contrôle des deux mélanges. Forçage de banc `KIRARI_AB_GMFSS_GRID_TAIL=1` : 34,467 s, pas de lecture ni de modification des quatre indices. Tests hôte ciblés : 14 assertions / 2 cas, vert. Résultats bruts, commandes, indices et implémentation du banc dans `gmfss-mix-cache-e70b1108-20261129/`.

## Limites et prochaine action

Le changement récupère environ 11,7 s sur le démarrage chaud ; le banc de convolutions coûte encore ~2,2 s pour la paire et ~8,2 s pour la fusion. La prochaine piste est de conserver les formes de lancement exactes, en distinguant les variantes de noyaux et en vérifiant leur admissibilité, puis de refaire la garde numérique et chronométrique avant usage. Ne pas remplacer le réglage par des formes fixes approximatives ni retirer les contrôles IFNet/GridNet/GMFlow. Le débit GMFSS reste le problème indépendant du temps de démarrage ; le dernier profil combiné montrait ~95 % de couverture temporelle CUDA, donc retirer uniquement les attentes CPU ne suffit pas.

Suite générale pilote réel : 2 635 réussites, 7 sauts, zéro échec sur 2 642 tests, 127,98 s. `clang-format` des fichiers modifiés, `git diff --check`, no-getenv, chemins UTF8 et commentaires passent. Deux échecs statiques antérieurs détectés sur la branche de release, dans des fichiers tous inchangés par ce patch : limite 800 lignes (`player.cpp` 804, `settings_test.cpp` 806) et 7 journaux avec chemin complet pour 6 autorisés (`settings_toml.cpp`, `builder.cpp`). À traiter avant release ; ne pas diminuer les règles. Correctif intégré localement `06f4fa9fc67a82ca8427f41535e5c6a89544eaeb` (13 fichiers identiques au banc, patch SHA `f20d9fc024a6f63d59d7306ec2a3d3be3ec74f5c2813c691ea5dd1757a41aec9`). Module et application archivés `release-stable-06f4fa9f`, bundle vérifié SHA `cf1d21f049b4c72fb80597bb17b74418d49302320d202c19cea80fda585aa19f`. Aucun push, aucun tag, aucun merge.
