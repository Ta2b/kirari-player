# GMFSS : réglage chaud des convolutions et garde de reprise — 29/11/2026

Base `ab498d0a413b5235577a6ef0cd91cd955123b417`. Candidat Release Linux, RTX 4070 Ti (SM89), pilote 620.70.06, CUDA 13.5.37, TensorRT 11.3.0 build 99. Le coût de réglage au chargement restait de l'ordre de 10,4 s malgré le verdict positif de mélange déjà conservé. Le but est de retrancher ce coût sans changer les poids, les liaisons, la précision autorisée ou les seuils de fidélité.

## Contrat

- Un fichier `.formes` par identité du verdict GMFSS : même carte/UUID/SM, pilote, runtime, TensorRT, plans/manifeste, recette, seuil, sources et compilation. L'identité couvre désormais les flags de base et de configuration ainsi que la configuration effective (Release/Debug, y compris multi-config). Un essai forcé ne lit ni n'écrit l'indice.
- Sérialisation bornée et ordonnée des dix champs entiers de chaque forme ordinaire, sans adresse CUDA ni temps. Les sous-réseaux de la paire sont numérotés cumulativement. Une forme reprise doit exister dans les configurations exactes de la couche et repasser la référence numérique et le chronométrage du banc. Une forme absente, mal formée ou non admissible retrouve la recherche exhaustive ; les variantes groupées, anneaux/queues, IFNet et le choix de précision restent réévalués.
- Les résultats sont gardés uniquement après un drainage réussi. Suite à la contre-expertise indépendante, un indice présent avant un refus récupérable et drainé est invalidé avant le prochain chargement (aussi en cas d'échec lors de la création du réseau, avant le mélange). Un DeviceLost/Cancelled ou un drainage non prouvé ne modifie pas les indices de formes. Aucun seuil relâché.

## Mesures de démarrage, cache TensorRT seul

Même extrait réel, 1080p, SPAN Balanced, TemporalFix Light, GMFSS ×2, SDR grade OFF, sortie Wayland 165 Hz. Les plans signés et dérivés sont immuables ; aucune construction ni import. Les résultats concernent la **première image confirmée**, pas le débit de lecture.

| Passage | Première visible (s) | Formes revalidées paire/fusion | Images fraîches en 3 s |
|---|---:|---:|---:|
| A — ancien moteur, mélange chaud | 23,009 | 0 / 0 | 107 |
| B — candidat initial chaud | 13,444 | 27 / 66 | 108 |
| B — répétition | 13,445 | 27 / 66 | 109 |
| A — ancien moteur, répétition | 22,857 | 0 / 0 | 109 |
| Candidat final froid | 34,701 | 0 / 0 | 107 |
| Candidat final chaud | 13,284 | 27 / 66 | 106 |
| Deux caches tronqués | 23,027 | 0 / 0 | 107 |
| Après réparation | 13,464 | 27 / 66 | 108 |
| Un indice hors espace par réseau | 13,739 | 26 / 65 | 108 |
| Après remplacement des deux formes | 13,423 | 27 / 66 | 109 |

ABBA initial : médiane 22,933 → 13,444 s, **−41,4 %**. Le réglage de la paire descend de ~2,21 à 0,18 s, celui du GridNet de ~8,12–8,18 à 0,64–0,66 s. Le nombre d'images ne démontre aucun gain de cadence : GMFSS reste sous la cible 47,952 i/s avec ce travail combiné. Le premier passage sans indice reste coûteux. Le RED de l'ancien moteur a échoué exactement sur l'absence des deux caches attendus ; tous les cas réels de reprise/restauration, y compris un champ valide en syntaxe mais impossible pour la couche, passent sur le candidat initial et final. Les preuves par passage sont dans le dossier homonyme.

## Fidélité et non-déterminisme préexistant

Cinq exports FFV1 4K yuv420p10le de 47 images à 47,952 i/s, même source avec coupe, TFix+SPAN+GMFSS, grade OFF. Les PTS et formats sont identiques. Le changement du cache de formes ne fournit **pas** une preuve de bit-identité de tout GMFSS : 36 images sur 47 sont identiques ; les onze différences correspondent uniquement aux images synthétiques mobiles (indices 25,27,…45). Pour distinguer l'effet du cache de la variabilité existante, les deux contre-tests répètent exactement le même cache chaud et l'ancien moteur sans nouveau cache.

| Comparaison à PTS identiques | Pire PSNR (dB) | Max (LSB 10 bits) | P99 maximal par image (LSB) | Fraction d'échantillons différents |
|---|---:|---:|---:|---:|
| Candidat initial froid/chaud | 70,662 | 4 | 1 | 2,052 % |
| Candidat initial chaud/chaud | 70,663 | 5 | 1 | 2,054 % |
| Ancien moteur chaud/chaud | 70,247 | 5 | 1 | 2,263 % |

Ce résultat ne démontre pas une amélioration de fidélité, seulement l'absence d'écart supplémentaire observé au regard de la répétabilité de l'ancien moteur. Les 93 formes ordinaires sont revalidées selon les tolérances existantes du banc, les mélanges selon les seuils existants vis-à-vis de TensorRT. Les autres variantes demeurent retunées ; l'ordre des accumulations flottantes atomiques des splats est explicitement non déterministe. Ces deux mécanismes sont des causes plausibles, pas une attribution isolée. Les vraies images et les PTS sont exacts. Les preuves numériques brutes et empreintes des cinq exports sont conservées ; les cinq vidéos générées (482 Mio) ont été retirées pour la place, elles restent reproductibles à partir des commandes et de la source de banc.

## Compilation et qualification

- Release Werror compilée, aucun changement de noyau ni de format. `gmfss_conv_plan.cu` et `gmfss_conv_tune.cu` : ressources et sortie SASS exactement identiques. Les deux fichiers `gmfss_{pair_,}native_net.cu` ne diffèrent que par les identifiants des symboles anonymes : ressources normalisées identiques, neuf fonctions comparées instruction et mots machine identiques depuis l'ancien module archivé et le nouveau. Journaux ptxas et empreintes dans le dossier de preuves. Les modifications de reprise finales concernent seulement l'hôte et les identités de cache.
- 59 assertions, neuf cas CPU (format strict, corruption, reprise/refus, dont garde DeviceLost). RED de la garde avant implémentation, compilation puis GREEN. Les 23 contrôles statiques de la release passent sur le candidat final, aucune nouvelle exception de complexité. CTest ordinaire : 2 645 sélectionnés, 2 638 réussis, sept sautés, zéro échec, 129,86 s. La politique de refus fatal est testée sur hôte, pas par destruction volontaire d'un contexte réel.
- Les plans TensorRT n'ont pas changé : les audits Engine Inspector des quatre plans signés qualifiés précédemment restent applicables. Le banc vérifie la même identité de chaque plan avant/après chaque passage.
- Compute Sanitizer memcheck, filtré sur `conv_kernel` et `conv_stream`, limite 2 000 lancements, profil privé : **0 erreur** et les 27+66 formes reprises effectivement au journal. Ce n'est pas un memcheck exhaustif de tout le lecteur. Le réglage instrumenté n'est pas utilisé comme mesure de performance.

Pas de changement du lecteur habituel, aucun fichier vidéo personnel supprimé. La copie temporaire de 85 Mio du binaire témoin, vérifiée octet à octet contre l'archive locale `release-stable-ab498d0a`, est retirée ; l'archive et ses empreintes restent disponibles. Aucun push, aucune release.

## Intégration finale et découverte DistilDRBA 4K

Commit local **`f39ab921c0a3b6a3b9b17de98ca3445b1b49b35d`**, branche propre. Les trois tests matériels RIFE (1 365 assertions), DistilDRBA (268) et TemporalFix (4 183) passent, 3/3, 365,06 s. Le test DistilDRBA a reconstitué le plan entier 3840×2176 en cache froid : 208,0 s de trtexec et **681 490 028 octets**, dont **98,345 % de zéros**. L'ancien plan du même contrat était lui aussi volumineux (681 448 932 octets, 98,349 % de zéros). Les deux plans exacts sont conservés en zstd (9,6 Mio chacun, SHA du plan décompressé vérifié), l'Inspector et les journaux sont archivés. L'ancien exemplaire brut de banc a été retiré, celui du candidat reste disponible. Ceci ouvre une nouvelle piste de qualification du préchauffage de tactiques de DistilDRBA : reconstruire à cache chaud, comparer taille, sorties et Inspector indépendants avant toute promotion. Aucune hypothèse de gain n'est encore vérifiée pour ce modèle entier.

Archive `build/chantier-nvidia/release-stable-f39ab921`, module SHA256 `ad315b58c31250b35f5a03d0ba0d7658b9aa118dc81dba7893067d37a774f514`, lecteur `13794e7b068e80af0a1098f77f80d6a018d007f53723f9988c9402b2b8a9d32e`, Vulkan et trtexec inchangés. Bundle vérifié `release-nvidia-stable-f39ab921.bundle`, SHA256 `aedf17f88b11236c473da8e573706973cf58126a37d394867916430c54e59dce`, base `17b30e459c6c21dae806b76c848284ba077ebbb7`. Les six archives de relink jetables de bancs terminés (~533 Mio) et deux anciens exports RIFE 4.25 de banc (~195 Mio) ont été retirés après conservation des empreintes, résultats, métadonnées et binaires utiles. Environ 1,5 Gio disponibles dans `/tmp` et 1,7 Gio sur le volume du dépôt à la fin. Pas de qualification Windows/RTX30/RTX50 ou de CUDA 13.4 officiel ; publication sous contrôle du propriétaire, non effectuée.
