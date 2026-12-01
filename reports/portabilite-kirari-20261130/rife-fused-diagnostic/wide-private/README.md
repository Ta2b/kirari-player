# Extension privée RIFE mixte aux formes 1080p et 4.22 Lite — périmètre expérimental

Le vrai moteur strict 4.25 à 384×640 a atteint trois oracles ≥55 dB, crop/ring exacts, puis le lecteur privé 640×360 a effectué lecture jusqu'à EOF et une seconde lecture warm avec seek réel + cache immuable. Voir le [rapport parent](../README.md). La présente extension ne modifie pas ce module déjà qualifié ni la voie publique désactivée.

## Contrats CPU déterministes

- RIFE4.25 `de0fb71ae50fe082…` : plan 8,8,4,2,1, source de pièces 1088×1920 dans le cache local `combined-11.5`, SHA de chacun des six morceaux du manifeste d'origine exacts.
- RIFE4.22 Lite `8b30b93ef8ab0b3c…` : plan 8,4,2,1, cinq morceaux source déjà présents pour 384×640 et 1088×1920, SHA exacts des manifestes locaux. Les deux modèles utilisent alignement64 dans RC11 (`motion_model.cpp:121–123`) donc une image 1920×1080 est remplie en 1920×1088, top4 pair.
- E/B0/B1 de chaque nouveau contrat sont réellement promus en FP32 à poids identiques, sorties de forme explicite et ONNX checker, les autres morceaux entièrement byte-identiques à la source F16. Aucun plan TensorRT réutilisé ou conversion poids supplémentaire.

`prepare-v1.json` et `mixed_wide_cpu.py` contiennent ces identités. Scratch CPU initial 145,725,459 octets dans `/dev/shm`. Le choix de paire réelle autour de 220s de la source lecteur initiale a été arrêté : deux premières images strictement identiques, aucune des onze adjacences des 12 frames fixes ne répond à ΔRGB moyen [0.0015,0.10). Pas d'usage de sorties modèle ni troisième sélection. Le refus est conservé, aucune modification des copies de modèles lors de la reprise CPU.

À la demande du propriétaire, utiliser plutôt la paire native **Nia triplet18** déjà attestée : `reports/nvidia-stack-upgrade-20261130/gmfss-split-product/midpoint-triplet18/{A,B,C}.f16`, PTS 751,792,834 ms ; A,C comme entrée t=.5, B gardé seulement diagnostique. Les SHA des trois octets source, reçu, source vidéo et entrée padded shape [11,1088,1920] sont dans `nia1080-fixture-v1.json`, input SHA `31d9093da3c9696c53942f65540cea85e937ea83070bba6bb087874a48607cc7`. Aucun contenu source modifié. Stress large distinct : tuile RGB 3×3 de l'unique stress historique natif 384×640, recadrée source1080×1920 puis bord noir top4/bas4, nouvelle grille ONNX FP16 calculée exactement. Elle conserve des motifs difficiles sans lissage ni qualité-guidage. Les trois anciennes fixtures Lite360 restent mêmes octets F16.

## Proxies CPU indépendants

Le whole indépendant ORT CPU FP32 (poids source explicitement promus) est comparé à la cascade split CPU E/B0/B1 FP32 puis B2… FP16, grille normalisée FP16 d'entrée inchangée, mêmes dimensions. Deux threads CPU, ORT optimisations/arène/mem patterns désactivés pour borner mémoire, processus limité à 8GiB VA et 120/240s. Pas de GPU. Les sorties finies et PSNR unité1 sont vérifiés whole et crop à la même garde55.

| Cas | Fixture | PSNR whole / crop (dB) | Max |
|---|---|---:|---:|
| 4.25 1080p | Nia A,C | 81.645 / 81.613 | .0010425 |
| 4.25 1080p | stress tiled | **56.261 / 56.243** | .290371 |
| 4.22 Lite 1080p | Nia A,C | 82.190 / 82.158 | .0009881 |
| 4.22 Lite 1080p | stress tiled | 63.744 / 63.712 | .184687 |
| 4.22 Lite 360p | stress archive | 65.048 / 65.048 | .065941 |

Les cinq proxies sont verts à la garde inchangée, mais la marge 4.25 stress large est étroite et son max élevé ; ni ce PSNR ni ce modèle de précision CPU ne prouvent la parité GPU. Nia comparaisons à B réel, **diagnostic sans seuil d'équivalence** : 4.25 mixed 52.8776 dB, whole 52.8844 ; Lite mixed 52.9102, whole 52.9162. Le B source n'est pas un oracle d'identité du réseau.

## Module privé et prochain test matériel

`mixed_wide_engine.py` produit un overlay isolé, quatre contrats exacts (2 modèles × 384×640/1088×1920), forme/plan/SHA stricts, sortie image bilinéaire uniquement. Le même moteur privé mixte est conservé, agrandissement des vues typées avec asserts de disjonction et limite dispatch cast, aucune autre précision. Scratch de colle calculé (non VRAM mesurée) à 1088×1920 : 4.25 350,814,720 octets (+88,062,720 vs all-half), Lite 356,167,680 (+96,092,160). Les arènes des réseaux et l'ensemble du lecteur ne sont pas inclus. Ce sont des coûts potentiellement importants ; si débit trop faible, all-half normalisé **strict** est un challenger conditionnel non mesuré (le half nonstrict déjà rouge n'est pas repris).

`engine-private/build-v1.json` : quatre TU compilées `-Werror`, mêmes cinq SHA SPIR-V de la sonde 360 stricte, même app stock/ABI66/layout/exact export set, nouveau module SHA `80dd207ac2d2451c8b30eaacf4ebdd3531fa6de9dc3cd00800ce80924e1664c4`. Opt-in distinct `KIRARI_AB_RIFE_VK_GRID_WIDE_PRIVATE=1`, clé composite `rife-fused-vk-mixed-wide-v1:` ; par défaut la voie reste inaccessible. Pas de production.

`stage-build-v1.json` : vrai moteur de ce module, même archive exacte, 2 TU tests consommateurs relink CPU. Deux erreurs de compilation locales du wrapper (RingSlotDesc int et parenthèses Catch) corrigées sans changer le moteur, aucun essai GPU à ce stade. Binaire `/dev/shm/kirari-rife-wide-stage-v1/wide-stage-probe`, SHA `76c305762ca9d6a7a01218616d7a20f30a4320ee587d3a6ce82e3bbc2ab67bda`. Cinq prévols CPU `--before --check-only` verts. Cache privé distinct par contrat : aucun `.ajpvk` initial, autotune seed strict antérieur byte exact, clés de la forme calculées avant exécution par FNV (model SHA, shape, precision, driver/lowering, strict=true, m8=false). Première cellule doit construire ces 6/5 nouveaux artefacts ; seconde fixture du même contrat exige la première verte et tous SHA/inode/mtime identiques, zéro rebuild. Aucun cold non qualifié répété. La sonde reconstruit les 11 plans de l'entrée via `rife_input` réel et exige bit-identité avant enqueue ; conserve le crop et le ring RGBA16 avant toute attente hôte. Les doubles readbacks/sentinelles sont réellement pris ; pour limiter scratch, une seule copie de chaque octet validé est archivée (input, output, crop, ring). Le comparateur CPU indépendant vérifie les quatre tailles, SHA, ring exact, whole et crop ≥55. Aucun benchmark de vitesse ni lecteur large lancé dans ce périmètre.

Après réservation explicite, ordre prévu : 4.25 1080 stress cold puis Nia warm si vert ; Lite1080 stress cold puis Nia warm si vert ; Lite360 stress en dernier. Deux verrous communs sur chaque lancement, 600s cold, 90s warm, arrêt premier vrai défaut sans reroll.

## Qualification matérielle terminée — image seule

Les cinq cas pré-déclarés ont réellement passé l'oracle independent FP32 ≥55 dB, entrée reconstruite exacte, crop et RGBA16 ring byte-exacts, aucune non-finitude. Warm Nia : mêmes clés, SHA, inode, mtime qu'au cold stress. Les reçus `gpu-*-v1.json` sont la preuve primaire. Pas de nouvelle variante ni reroll.

| Modèle / cas | PSNR whole / crop (dB) | max abs |
|---|---:|---:|
| 4.25 1080 stress | 57,698 / 57,673 | .252529 |
| 4.25 1080 Nia | 86,026 / 85,994 | .000371 |
| 4.22 Lite 1080 stress | 66,587 / 66,555 | .095704 |
| 4.22 Lite 1080 Nia | 86,080 / 86,048 | .000323 |
| 4.22 Lite 360 stress | 66,527 (whole) | .043608 |

Stress max élevé malgré PSNR : 4.25 p99/p99.9 du max RGB par pixel .002446/.013652, 197/2,073,600 pixels >.05 et 47>.1 (aucun proche des coutures de tuiles ±2 px), pire (554,1040) GPU .4597 vs whole .7122, gris des deux extrémités .8501/.1000, grand contraste (pas bord/couture). Lite p99/p99.9 .001274/.004591, 17 pixels>.05, zéro>.1. Distributions `stress-{425,422lite}-1080-distribution-v1.json`. Ce ne sont pas de nouvelles gardes rétroactives, et un seuil commun ne rend pas deux précisions visuellement équivalentes. Sur Nia, PSNR à B retenu 52,882 (4.25)/52,913 (Lite) ; whole indépendant 52,884/52,916, diagnostic de contenu distinct de l'équivalence réseau.

## Vrai lecteur 1080p A/B image seule — deux modèles

Le stock entier et le mixed sont exécutés avec **la même app Release locale et le même catalogue noyaux SPIR-V**, seuls cinq shaders glue spécifiques du module mixte s'ajoutent. Même source fixe 192 images, 8,008 s, native 1920×1080×24 FPS, coupe incluse. RIFE×2, pas de SPAN, TemporalFix, grade, ni resize, vrai Wayland. Strict `fast_precision=false`, deux verrous, caches modèles/autotune inchangés SHA/inode/mtime sur tous les runs warm, télémétrie GPU pré/post, EOF et coupes attestés. Les deux routes ont d'abord passé le **même oracle floor 55 dB** stress/Nia pour chacun des deux modèles, mais pas la même précision mesurée : stock strict 4.25 stress 78,94 dB, Lite stress 78,94 dB vs mixed 57,70 et 66,59 ; sur Nia tous ≈86 dB. Ne pas transformer le gain ci-dessous en comparaison à fidélité égale au sens fort.

Le catalogue des deux artefacts stock précédemment publics diffère de celui de l'app locale : 4.25 stress initial GPU 67 assertions mais wrapper identité rouge (ancien SHA `afbb1d3e…` → nouveau `72905b02…`), car le hash shader construit à l'époque n'est plus celui du module local. `net_build.cpp:261–266` refuse normalement ce cache et `VulkanBackend::build` reconstruit ; ne pas appeler ce cas warm. Comparaison exacte graph/poids, choices 176/176, dispatches189/189, seuls hashes shader diffèrent. Diagnostic des dumps déjà acquis sans reroll révèle oracle stock 78,936/78,917 dB. Le nouveau plan est adopté via `reader-ab/stock-425-1080-adoption-v1.json` : parseur réel, chacun des shaders déclaré correspond à son catalogue généré, 13 shaders noyaux présents byte-exacts dans les deux DSOs et 5 shaders glue mixtes exacts. Lite stock était pré-déclaré cold local sur les neuf hashes publics différents, adoption distincte même contrôle et aucun reroll. Les reçus publics originaux et l'échec identité stock initial restent intacts. Dans les deux modèles, Nia stock warm vérifie les mêmes artefacts adoptés, aucun rebuild.

ABBA réel, médianes de deux passages par route :

| 1080p | 425 stock | 425 mixed | Lite stock | Lite mixed |
|---|---:|---:|---:|---:|
| GPU moteur p50 ms | 63,225 | **19,905** | 57,945 | **26,330** |
| GPU moteur p95 ms | 66,025 | 21,860 | 61,090 | 29,005 |
| Images nouvelles confirmées/s | 34,327 | **45,940** | 36,281 | **45,891** |
| Nouvelles / confirmées | 293,5 / 273 | 367,5 / 366 | 299,5 / 289 | 367 / 366 |
| Visibilité p95 ms | 63,638 | 26,824 | 57,584 | 27,291 |
| Manquées | 77,5 | **2** | 70,5 | **3** |
| Sautées | 18 | 1 | 19 | 1,5 |

**425 3,18× / Lite 2,20×** latence GPU moteur p50, cadence effective proche du plafond du court clip (48 Hz), progrès descriptif local. 425 : A1 était déjà exécuté avec le lecteur strict mais le parseur attendait l'intitulé de log inexistant `moteur RIFE entier` au lieu du vrai `moteur 11×1088×1920`. Rectification mécanique CPU, exact artefact et route, `reader-ab/abba-425-1080-a1-validated-v2.json` ; A1 n'a pas été rejoué. Donc ABBA 425 est **interrompu entre A1 et B1** par arbitrage de banc, la première température/charge potentiellement distincte, aucune prétention contiguë. Lite ABBA séquence complète contiguë. Tous les quatre passages de chaque modèle réels, source identique, native, cue EOF `7966000µs`, caches exacts. Voir `reader-ab/abba-425-1080-v2/summary.json`, `reader-ab/abba-422lite-1080-v1/summary.json`, journaux/TSV/reçus et `prepare-v1.json`. Le Lite plus lent que 4.25 mixed ici n'établit pas une généralité : les deux plans et répartitions de bloc/arène diffèrent. Ce n'est pas encore la chaîne SPAN+RIFE réelle et aucune qualification AMD/Intel/Apple, HDR, autres modes interpolation ou résolution n'est déduite.

## Frontière mouvement nécessaire à SPAN→warp

Le chemin motion séparé E/B0/B1 FP32 est **rouge réel** sur 4.25 1080 stress 2×, 54,589 dB, malgré 1× 57,450 dB et finish/warps exacts sur champs GPU. Voir [motion-private](motion-private/README.md). Ne pas promouvoir. Une seule ablation CPU B2 FP32 supplémentaire donne 70,191 dB (2×) ; candidat séparé matériel 2/2 **vert réel** stress 67,147dB / Nia86,407dB warp2, même garde et B3/B4 inchangés. Voir [motion-b2-private](motion-b2-private/README.md). Pas de Lite motion ou autre variante testés après rouge, pas encore lecteur motion et SPAN réel.
