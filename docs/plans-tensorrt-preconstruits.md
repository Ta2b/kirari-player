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
Les plans déjà présents ne sont ni reconstruits ni modifiés. Les autres graphes et configurations conservent
la construction historique : certaines tactiques RIFE peuvent changer entre les deux passages, donc ce
contournement ne doit pas être généralisé sans qualification propre à chaque cas.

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
dimensions fixes déclarées de l'ONNX, en plans, y compris les sorties. Les plans de réseaux fractionnés
restent exclusivement construits localement ou relus dans le cache local : leur vérification historique
de désérialisation n'autorise pas l'import ni l'annonce d'un plan livrable tant que le contrat complet de
chaque morceau n'a pas été vérifié. Un refus `DeviceLost` ou `Cancelled` ne lance aucun constructeur.
La révocation interdit les nouvelles importations, pas les plans déjà publiés dans le cache privé.

## Qualification et livraison

Tous les binaires et plans doivent être qualifiés avec le module et l'empreinte ABI du candidat final.
Les résultats antérieurs sur Ada/Linux avec clé de test ne qualifient pas Windows, un autre modèle de
carte, une autre version ou un autre binaire. Tester le cache froid/chaud et les mêmes octets, le refus
des signatures/plan/forme/classe/révocations invalides et de l'absence de constructeur, le repli Vulkan,
ainsi que l'Inspection TensorRT et les tests de parité/lecture des recettes réelles.

Ne publier aucun plan de test ni clé privée. Les scripts de paquets ne joignent des plans que par
autorisation explicite et avec `KIRARI_PREBUILT_BUNDLE_DIR` pointant sur une production qualifiée signée
pour la version exacte. Le constructeur reste dans le paquet de production ; `--trt-cache-only` sert
à qualifier son absence ou son interdiction. Les commandes des bancs ne font pas partie de la release.
