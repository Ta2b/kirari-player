# RIFE Vulkan dual local — changement de source, de modèle, de mode et génération de ring

## Qualification RTX

**PASS 735 assertions, huit générations, six contrats indépendamment qualifiés**, dans un unique vrai `VulkanBackend`/contexte GPU. Module local exact `6a27953da996e4afdaa40b065256c34e91e34a5103bf584f1855a83e2991cc23` (pas le module combiné catalogue public TFix). Archive et catalogue compute local contrôlés, deux TU de banc recompilées avec le même en-tête ; binaire de test `ccb76ea805904e25dd8875a9050a57684c371faada7142a9fc12c2258f068c1f`. Le premier compile-test manquait seulement `kernels/ref/rife.h`, diagnostic original conservé ; pas de GPU avant compilation valide.

Les cache keys restent strictes : 7 pièces uniques 4.25 (5 communes, B2-FP16 image/B2-FP32 motion distincts), 5 pièces Lite image, un `autotune.tsv` motion exact ; aucune fusion/reconstruction ni relabel d'artefact. `preflight-v1.json` lie les vrais fichiers historique, poids et `.ajpvk` par SHA. Les six captures d'origine étaient comparées à des références CPU indépendantes et avaient passé le plancher 55 dB. Le nouveau test réalise une garde plus forte ici : **chaque octet** des sorties/inputs importés doit correspondre aux captures qualifiées (image/crop/ring ou tail/flow/mask/warp1/warp2/ring1), plus vérification CPU directe du crop/ring et du consommateur de warp direct 1×/2×. Aucune nouvelle ORT nécessaire pour une identité binaire complète aux résultats déjà qualifiés. Première différence éventuelle sauvegardée et arrêt ; aucune différence en réalité.

| Gén. | Modèle/mode | Entrée | Encodages cumulés de l'instance |
|---:|---|---|---:|
| 1 | 4.25 image | stress | 2 |
| 2 | 4.25 image, même instance | Nia | 4 |
| 3 | 4.25 motion, charge distincte | stress | 2 |
| 4 | 4.25 motion, même instance | Nia | 4 |
| 5 | 4.25 image rechargée | stress | 2 |
| 6 | Lite image | stress | 2 |
| 7 | Lite image, même instance | Nia | 4 |
| 8 | 4.25 image rechargée | Nia | 2 |

Les deux clés composites croisées (mauvais B2 pour image/motion) ont été refusées par le vrai chargeur, avant usage. Les hints non consommés restent propres à l'instance abandonnée, et une charge neuve commence avec 0 encodage. À chaque nouvelle génération de ring, même index et nouvelles images/sémaphores ; **sept** écritures tentant la génération périmée sont refusées avec le motif `génération`, l'ancien sémaphore demeure au signal de libération 2 et les anciens pixels sont inchangés. Pour les deux générations motion, deux consommateurs physiques direct-ring supplémentaires à 1× et 2× sont exacts. L'inventaire 12 plans + autotune reste identique (SHA/inode/mtime). Voir `quality-v1.json`, `quality-v1.log`, `quality-v1-telemetry/`.

Le test matérialise des changements de source/mode/modèle et de génération au niveau backend. Il ne prouve pas à lui seul un seek de l'application, une transition réelle de profil/chaîne lecteur, ni le comportement sous saturation de slots, ni la prise en charge d'un mode non qualifié (Lite motion, motion360, cubic). Couche Vulkan de validation indisponible sur ce poste ; les assertions de contrats réels/consommateurs restent actives. Aucun changement production.

## Diagnostic de service resident 1×

Après la qualification, même vrai module et mêmes caches, Nia 4.25 1088×1920→1080×1920, paire fraîche (2 encodages à chaque appel, pas de hint de réutilisation), deux bras résidents, 5 préchauffages chacun. `image` = vraie entrée + moteur image + recadrage + écriture ring ; `motion` = vraie entrée + moteur motion B2 FP32 + warp direct 1× ring. Même résolution consommée, même fixture, chacun à sa garde de fidélité indépendante. Mesure hôte monotone jusqu'au signal ring GPU achevé ; pas de copies/lecture d'image dans l'intervalle, pas de temps de construction ou de chargement, et **pas une mesure de timestamp GPU pur**. Contrôle bit-exact du ring et entrée avant/après les mesures, cache strict inchangé, 503 assertions, 28 échantillons par bras en ABBA puis BAAB (7 par bloc). Bureau actif ; les variations de charge ne sont pas un plafond au repos.

| Route | Service p50 | p95 | p99 |
|---|---:|---:|---:|
| image 1× | 21,084 ms | 24,009 ms | 24,531 ms |
| motion 1× | 25,523 ms | 30,411 ms | 31,529 ms |

Sur ce service frais 1×, image a une médiane 17,4 % inférieure à motion. Ce n'est pas une comparaison de chaînes 2×/SPAN, où la voie motion permet une autre réutilisation et où le consommateur n'est pas équivalent. Aucun choix de route par défaut : ces chiffres sont un diagnostic matériel local, pas une promotion. Reçus et échantillons chronologiques `perf-preflight-v1.json`, `perf-gpu-v1.json`, `perf-gpu-v1.log`, `perf-gpu-v1-telemetry/`.
