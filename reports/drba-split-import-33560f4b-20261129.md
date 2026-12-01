# DistilDRBA fractionné : distribution et repli de format — 29/11/2026

Base `33560f4b990cef07b3b4b6dd882204d032fe47fd`, Linux Release, RTX 4070 Ti SM8.9, TensorRT 11.3 build 99. L'encodeur et les trois blocs du chemin hybride étaient vérifiés par simple désérialisation, sans callback d'import signé. RED réel : plan d'encodage authentifié mais refusé par ce chemin, puis lecture réelle avec DistilDRBA entier. Le patch partage le contrat de chaque pièce entre construction/import et chargement : E/S FP16 statiques, formes, nombre, noms déclarés par le graphe et pitch exact. Sur Ada 1080p à réduction 4, seul le dernier bloc peut être HWC8 (pitch 112/56) ; le repli planaire garde une identité et un contrôle distincts. Aucun noyau ni seuil n'est modifié.

Patch SHA256 `4ab385bcc1a3cb54e898abed9f9ce0fe444481296d570897c36e083a1a55accb`, module Release `7235256f45191605f2c8d87f4050d8a03158ada26d9c61cd0579a8ced850ebe3` après compilation Werror. Les fixtures signées avec clé privée de test uniquement réutilisent des octets historiques ; elles n'affirment pas une provenance de construction historique. Les identités locales/portables proviennent du planner réel.

| Essai | Résultat | Images fraîches / confirmées |
|---|---|---:|
| RED (ancien) | Encodeur refusé, repli entier | voir résultat brut |
| GREEN | Encodeur importé, bloc manquant → repli entier | 166 / 160 |
| 4 plans | Imports exacts, chemin hybride actif ×7 | 494 / 484 |
| Mauvaise pièce sous identité encodeur | Refus, aucun nouvel import, repli entier | 164 / 158 |
| Plan planaire présenté comme HWC8, plus véritable repli planaire | Faux HWC8 refusé, 4 plans corrects importés, chemin hybride actif | 497 / 491 |
| Production neuve | Quatre plans construits, provenance stricte | 496 / 490 |
| Consommateur sans constructeur | Quatre plans neufs importés, octets exacts, chemin hybride actif | 496 / 489 |

Lecture réelle SDR, SPAN Balanced natif, DistilDRBA ×7, 1080p et affichage Wayland; passages courts de 1/3 s, sans prétention d'endurance. Producteur : 24,795 s jusqu'à la première image (construction depuis copie de timing cache). Consommateur neuf : 3,135 s. Les images confirmées sont distinctes des soumissions ; le nombre seul ne prouve pas fidélité visuelle ni cadence longue.

Les quatre plans neufs mesurent respectivement 110 180, 6 323 116, 3 253 996 et 1 934 420 octets. Les deux blocs intermédiaires sont identiques aux anciens fichiers ; encodeur et bloc final diffèrent dans leur sérialisation. Les quatre rapports Engine Inspector sont identiques octet pour octet. Deux mires indépendantes de parité bas niveau, 8/8 sorties FP16 logiques exactes (padding HWC8 exclu). Deux autres mires vérifiées avec ORT CPU FP32, également 8/8 sorties exactes ancien/neuf, zéro non-fini. PSNR minimal par batch/rôle :

| Pièce | Mire aléatoire | Mire lisse |
|---|---:|---:|
| Encodeur | 77,29 dB | 79,82 dB |
| B0 | 60,06 dB | 60,49 dB |
| B1 | 61,71 dB | 60,56 dB |
| B2 | 65,11 dB | 68,30 dB |

Les rôles 16/4/32 sont contrôlés séparément ; erreurs max et p99 conservées, pas de seuil relâché. Ces résultats sont valables pour les graphes et plans exacts, et ne constituent pas une nouvelle qualification de toutes les résolutions ni de la vidéo complète. Les quatre Inspectors, la provenance stricte, les commandes, sources des fixtures, garde numérique et résultats bruts se trouvent dans `drba-split-import-33560f4b-20261129/`. Clé publique de test seule, aucun moteur ni clé privée publié.

Régression générale sur le pilote réel : 2 633 réussites, 7 sauts, 0 échec sur 2 640 tests en 127,59 s. Intégré dans le candidat local propre `e70b1108a1280d916421b4627f6510ab85ae1706` après comparaison exacte des trois fichiers, archivage `build/chantier-nvidia/release-stable-e70b1108`. Bundle vérifié `release-nvidia-stable-e70b1108.bundle`, SHA256 `f19b9c99df5b826bd26c9817aa07ab52e38ab2ca40c9947e86466458cc10987c`. Les tests GPU cachés hors du périmètre du nouveau contrôle ne sont pas revendiqués comme nouvellement rejoués. Aucun push, aucune fusion dans main.
