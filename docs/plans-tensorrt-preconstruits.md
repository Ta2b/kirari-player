# Plans TensorRT préconstruits

Le moteur public NVIDIA reste TensorRT, avec ses noyaux CUDA spécialisés ; Vulkan reste le moteur
universel. L'import d'un plan ne change ni l'ordre des effets ni la précision choisie. L'ordre est :
cache local historique → plan livré et compatible → construction locale → refus/repli du lecteur.
`--debug --trt-cache-only` interdit la construction TensorRT même quand `trtexec` est installé ; les
chemins CUDA natifs et Vulkan gardent leur comportement. Sans cette option, le constructeur reste autorisé.

Lors d'une construction locale, TensorRT 11 peut sérialiser un plan beaucoup plus grand que ses vrais
poids, surtout si certaines tactiques ne sont pas encore dans le timing cache. Pour la fusion GMFSS
1920 × 1152 t2 identifiée par ses octets, sur la configuration qualifiée RTX 4070 Ti / TensorRT 11.3 /
Linux, le constructeur chauffe donc son cache de travail sous le verrou GPU sans écrire le premier plan,
puis sérialise le moteur avec ce cache.
Il garde le même modèle, le même runtime, les mêmes options et vérifie les rapports de couches quand les deux
sont disponibles. Un échec, une annulation, un changement de modèle ou un plan final disproportionné et presque
entièrement nul n'est pas publié. Le cache persistant antérieur et les plans signés valides restent intacts.
Les plans déjà présents ne sont ni reconstruits ni modifiés. Ce préchauffage est également réservé, sur
Linux / RTX 4070 Ti / TensorRT 11.3 build 99, à deux graphes FP16 RIFE Lite identifiés par leurs octets :
l'encodeur 640 × 384 en plans et le corps d'encodeur 1920 × 1088 (entrée en plans, sortie HWC8).
DistilDRBA entier 4K dispose sur cette même cible d'une recette compacte distincte, décrite ci-dessous ;
elle préfère le cache ou l'import compact, conserve la compatibilité historique, puis construit le compact
uniquement si autorisé. Les autres graphes et configurations conservent la construction historique :
certaines tactiques RIFE peuvent changer entre les deux passages, donc ces contournements ne doivent pas
être généralisés sans qualification propre à chaque cas.

Le nom `kirari-prebuilt-v1-<sha256>.engine` décrit le modèle et ses poids, la forme et la recette,
les formats et réglages de construction, CUDA et TensorRT (dont le build du runtime chargé), le
constructeur attendu et sa version de commande, l'OS/architecture hôte, le nom CUDA exact et le SM.
Contrairement à la clé locale `aji-v3-…`, l'UUID de l'appareil en est exclu. Cela n'élargit pas la classe
à une famille de GPU et ne garantit aucune compatibilité entre versions, OS ou pilotes.

Dans le dossier `prebuilt/` à côté du module TensorRT effectivement ouvert, `plans.toml` et sa
signature Ed25519 portent l'étiquette exacte du lecteur et les noms, tailles et SHA-256 des plans.
Le lecteur emploie les clés de mise à jour encore autorisées par `update.toml`. Un manifeste incorrect,
une clé révoquée ou un état de révocation illisible interdisent l'import, pas le cache local.
Les chemins ne viennent jamais du manifeste. La liste autorisée est transmise à chaque instance
par le point d'entrée optionnel versionné `kirari_backend_create_prebuilt_v1`, après les contrôles
normaux d'ABI et d'empreinte. Le bit cache seul est refusé si ce point d'entrée manque.

La copie sous verrou est limitée à un fichier régulier du paquet, sans liens ni jonctions. Les octets
sont vérifiés, désérialisés avec le runtime réel et contrôlés avant publication atomique à la clé locale.
Les plans entiers doivent notamment présenter les noms ordonnés, types FP16, formes OPT/rangs et
dimensions fixes déclarées de l'ONNX, en plans, y compris les sorties. Un plan de réseau fractionné
peut aussi être importé quand le constructeur fournit le contrôle explicite de son contrat. Chaque
morceau est alors un plan indépendant, identifié pour sa recette et ses dimensions physiques exactes :
une signature du paquet ne rend pas interchangeables les pièces, les formes ou les dispositions.

| Réseau | Contrat de la voie admissible à l'import |
| --- | --- |
| TemporalFix fusionné | Encodeur (un plan) et fenêtre (trois blocs et confiance), rôles et dimensions fixes du manifeste, en plans ; les variantes à demi-résolution et pleine résolution sont distinctes. |
| RIFE fusionné | Encodeur en plans et blocs du manifeste, en plans ou HWC8 selon la recette effectivement choisie. Un corps d'encodeur Lite à sortie HWC8 peut également être demandé sur Ada, en mouvement 1920 × 1088, pour le modèle livré identifié et avec la voie native activée. |
| DistilDRBA fusionné | Encodeur et trois blocs, dimensions fixes du manifeste. Le dernier bloc HWC8 n'est essayé que sur SM89, 1920 × 1088, réduction 4 ; le repli en plans a sa propre identité et son contrôle. |
| GMFSS Union hybride | Paire et flot, fusion et IFNet : deux morceaux par manifeste, empreintes ONNX vérifiées et contrats d'entrée/sortie en plans, fixes et nommés, propres à chaque rôle. La paire emploie la forme d'entrée 1 × 6 × 2h × 2w, la fusion 1 × 3 × h × w. |

Pour TemporalFix, RIFE et DistilDRBA, chaque morceau vérifie son entrée et sa sortie FP16, leurs noms
ONNX, formes fixes et pas de rangement attendus par le consommateur. GMFSS vérifie en outre les
noms, formes et nombre de tenseurs de chaque rôle et leur concordance avec les déclarations ONNX.
Le plan entier compact DistilDRBA 4K a une identité distincte et une garde supplémentaire de tactiques
et de mires : cette recette est limitée à Linux, RTX 4070 Ti, SM89, TRT 11.3 build 99, au graphe
FP16 exact et à la forme 1 × 7 × 2176 × 3840 en plans. Les plans historiques compatibles restent
réutilisables, sans reconstruction autorisée par un refus de la garde compacte.

Sous Linux, le constructeur NVIDIA brut sépare ses clés et ses caches de tactiques de ceux de l'ancien
constructeur. Si son compact est absent, le compact historique local peut être repris sous sa propre clé,
uniquement en lecture de cache avec son reçu SHA-256 et après une nouvelle garde complète des tactiques et des
mires. Il n'est ni copié dans le nouveau cache ni présenté comme un plan produit par le constructeur brut.
Un plan brut refusé n'autorise pas ce détour. Sur une installation neuve, en l'absence d'un compact signé
compatible, la construction locale reste soumise à la même garde ; un cache de tactiques froid peut produire
un plan refusé. Cette voie n'autorise donc pas à elle seule la diffusion d'un plan non qualifié.

Les voies CUDA directes qui n'emploient pas de plan TensorRT ne font pas l'objet de cet import. Pour
RIFE et DistilDRBA, leurs variantes TensorRT gardent le contrat de leur manifeste, pas celui d'un
autre modèle. Un refus `DeviceLost` ou `Cancelled` ne lance aucun constructeur.
La révocation interdit les nouvelles importations, pas les plans déjà publiés dans le cache privé.

## Qualification et livraison

Tous les binaires et plans doivent être qualifiés avec le module et l'empreinte ABI du candidat final.
Les résultats antérieurs sur Ada/Linux avec clé de test ne qualifient pas Windows, un autre modèle de
carte, une autre version ou un autre binaire. Tester le cache froid/chaud et les mêmes octets, le refus
des signatures/plan/forme/classe/révocations invalides et de l'absence de constructeur, le repli Vulkan,
ainsi que l'Inspection TensorRT et les tests de parité/lecture des recettes réelles.
L'admissibilité au contrôle d'import dans le code ne qualifie ni une forme ni une classe matérielle
pour la distribution. L'association `plan portable` n'est journalisée qu'après une construction locale
neuve avec le constructeur attendu et un contrôle d'import disponible ; elle donne une piste de
qualification, pas un certificat. Un plan seulement trouvé dans le cache local ne suffit jamais. La
publication atomique dans ce cache ne désigne pas une publication dans un paquet de release.

Ne publier aucun plan de test ni clé privée. Les scripts de paquets ne joignent des plans que par
autorisation explicite et avec `KIRARI_PREBUILT_BUNDLE_DIR` pointant sur une production qualifiée signée
pour la version exacte. Le constructeur reste dans le paquet de production ; `--trt-cache-only` sert
à qualifier son absence ou son interdiction. Les commandes des bancs ne font pas partie de la release.
