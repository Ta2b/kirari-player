# Plans TensorRT préconstruits (lot 1 NVIDIA)

Le module TensorRT sait reprendre un plan du paquet installé sans lancer `trtexec`. **L'ordre reste cache
local → plan livré compatible → construction locale si explicitement permise → refus/repli du lecteur.**
Un module ancien, un paquet absent, un plan hors classe ou un échec de vérification ne réactive pas le
constructeur en mode cache seul. Les variantes CUDA natives et Vulkan restent inchangées.

## Identités et confiance

- La clé locale historique `aji-v3-<sha256>.engine` (UUID CUDA compris) ne change pas. Un plan valide déjà
  publié à cette clé n'est ni remplacé ni revérifié pour le paquet.
- La clé livrable `kirari-prebuilt-v1-<sha256>.engine` est calculée dans `prepare::plan_build` : graphe et
  chaque poids externe, source/dérivation, options et profils min/opt/max (dont réglages de recherche et
  E/S HWC8), `TrtRuntime::token()` (TRT major/minor/patch, build des en-têtes, version runtime CUDA),
  build du runtime TensorRT réellement chargé (`getInferLibBuildVersion()`),
  version de ligne de commande de `trtexec`, SHA-256 du constructeur prévu par le module (même absent du
  poste), OS/architecture hôte, nom exact de la carte CUDA et SM. L'UUID producteur n'y entre pas ; le
  pilote, comme dans la clé locale, est relevé pour le diagnostic et testé au chargement. En l'absence de
  l'empreinte du constructeur prévu, aucun plan portable n'est pris. Ce n'est ni un mode de compatibilité
  matérielle TensorRT `kSAME_COMPUTE_CAPABILITY` ni `kAMPERE_PLUS` : ne pas élargir la classe sans banc.
- À côté de **la bibliothèque réellement choisie**, le dossier `prebuilt/` contient `plans.toml`,
  `plans.toml.sig` et les plans nommés par leur clé portable. Le lecteur vérifie la signature Ed25519
  avec les clés des mises à jour compilées moins les clés révoquées dans `update.toml`, et exige
  l'étiquette `v<version du lecteur>` exacte. Un état des révocations illisible, une signature absente,
  fausse ou périmée, un nom non canonique ou en double, une taille hors de [1 octet, 8 Gio]
  ou un SHA-256 mal formé n'autorise aucun import. Aucun pointeur, chemin, URL ou commande n'est tiré
  arbitrairement du manifeste.

Chaque instance du module (y compris probe et construction hors du thread de la fenêtre) reçoit une copie
de sa liste autorisée par le point d'entrée facultatif versionné `kirari_backend_create_prebuilt_v1`, sans
modifier `BackendInit` ni son ABI. La liste est relue et vérifiée à chaque création d'instance ; le module
ancien, sans ce point d'entrée, ne reçoit aucun plan. Il n'y a pas d'index global non signé ni de répertoire
intermédiaire persistant. Au besoin réel d'un plan, sous le verrou de sa clé locale, `produce_once` fait
copier le fichier régulier directement vers son staging ; les liens symboliques et jonctions/reparse points
du dossier `prebuilt` et du fichier sont refusés. La taille attendue et le SHA-256 des octets copiés sont
vérifiés, puis `EngineCheck` désérialise le plan avec le vrai runtime de la carte et valide son contrat
de tenseurs. Seulement après ces contrôles et celui de l'identité du modèle, le renommage atomique publie
le fichier sous l'UUID local, et la vérification du cache historique s'en charge.

La révocation empêche **les nouvelles importations** ; elle ne purge pas les entrées déjà adoptées dans
le cache privé de l'utilisateur, au même titre que les plans construits localement. Le cache utilisateur
et les modules installés restent dans la frontière de confiance historique. Pour retirer aussi un plan
déjà adopté, le propriétaire doit écarter son entrée locale. Les sessions déjà ouvertes conservent leur
liste et leurs plans jusqu'au point de renouvellement de l'instance.

## Banc de qualification locale de l'import (Linux)

Un outil de diagnostic distinct des releases permet d'exercer le vrai lecteur et la vraie désérialisation
avec une clé Ed25519 jetable. Il requiert le build Ninja **Release terminé** (chemins développeur des
backends désactivés), OpenSSL, Python ≥ 3.11 et, pour les passages vidéo, une session de rendu réelle.
Il ne reconfigure pas ni ne réécrit le lecteur normal et n'accède pas au réseau :

```sh
work=$(mktemp -d /tmp/kirari-prebuilt-qualification.XXXXXX)
python3 tools/bench/nvidia_prebuilt_e2e.py prepare \
  --build build/chantier-nvidia/release-nvidia --work "$work"
```

`prepare` ne recompile que `updater.cpp` avec les options de compilation exactes du build, sauf une clé
publique de test seule et un dépôt de releases vide. Il remplace cet objet dans **une copie** de
`libkirari_app.a`, relie un exécutable isolé et y vérifie l'absence des deux clés publiques normales ;
les empreintes des fichiers normaux avant/après doivent rester identiques. Le module TensorRT et le
constructeur sont copiés dans son dossier privé, sans altérer les fichiers d'origine. La clé privée
créée par OpenSSL reste dans ce dossier sous `/tmp`, en mode `0600` (dossier `0700`). Cette commande
ne lance ni le GPU ni le constructeur.

Pour la matrice fonctionnelle, avec un modèle SPAN FP16 et un clip dont la taille de travail vaut 720
lignes (adapter `--height` et la taille de fenêtre si nécessaire) :

```sh
python3 tools/bench/nvidia_prebuilt_e2e.py run --work "$work" \
  --video /chemin/clip.mkv --model /chemin/SPAN-fp16.onnx \
  --height 720 --seconds 3 --present wayland --require-feedback
```

`run` prend lui-même le verrou GPU commun des bancs (ne pas l'imbriquer dans un second verrou). Il crée
des profils isolés par cas et conserve commandes, journaux, stats TSV et `resultats.json` :

1. Construction réelle de référence, dans un cache vierge, avec le constructeur du module et le rapport
   Engine Inspector ; extraction des associations `plan portable` et signature uniquement avec la clé test.
2. Import signé dans un cache vierge : module identique, **sans trtexec dans le paquet**, cache seul,
   validation effective du plan et vérification des octets publiés à la clé locale. Puis lecture à cache
   chaud dans le même profil, qui doit reprendre le plan sans nouvel import.
3. Même manifeste signé mais un octet du plan changé, puis signature altérée, puis clé test révoquée,
   puis paquet absent : profils et caches vierges distincts, toujours sans trtexec, refus du plan avec
   lecture de secours effective et absence de cache local TensorRT publié.

Chaque mesure distingue le temps du processus jusqu'à la première image neuve soumise (`host_us`), et
jusqu'à sa confirmation visible (`visible_us`, si disponible), sur l'horloge monotone Linux. Les cas de
repli ne sont pas comptés comme des performances de la recette TensorRT. Un passage de cette matrice
est une preuve fonctionnelle et un relevé à froid/chaud, pas une qualification statistique ABBA ni une
comparaison à parité vidéo. La clé privée et le binaire de test ne doivent jamais être publiés ou copiés
dans un paquet de release ; conserver seulement les preuves nécessaires (journaux, manifeste, signature
et clé **publique** si utile) hors du dossier temporaire.

Si le producteur a terminé mais que la fabrication locale du bundle a été interrompue **avant toute
importation**, reprendre explicitement sans relancer la construction coûteuse : même commande de
matrice que ci-dessus en remplaçant `run` par `resume`. `resume --validate-only` contrôle en CPU seul
la commande enregistrée, les journaux de fin/trtexec, le banc, les compteurs et retours d'écran, le
rapport Engine Inspector et les octets du plan contre le reçu SHA-256 de son cache local. Le chemin
masqué par le journal (`…/aji-v3-…engine`) est résolu uniquement comme le nom canonique dans ce cache,
jamais comme un chemin relatif arbitraire. Aucun artefact du producteur n'est supprimé ni modifié.
Les nouveaux lancements conservent l'horloge de départ et d'arrivée ; si un producteur antérieur ne
l'avait pas persistée, ses temps depuis le processus restent inconnus et le repère distinct depuis le
premier retour d'écran est indiqué séparément.

On peut également fabriquer le bundle de test à partir d'un autre journal de construction propre et
son cache (le rapport `.layers.json` est exigé), avant de lancer la matrice sur un autre dossier préparé :

```sh
python3 tools/bench/nvidia_prebuilt_e2e.py bundle --work "$work" \
  --log /chemin/construction.log --cache /chemin/cache/engines --out "$work/bundle-manuel"
```

Pour un autre producteur déjà terminé, le nouveau mode `audit` contrôle aussi le journal du constructeur
réussi, le chemin du cache et les horodatages exacts construction/publication : deux caches peuvent contenir
des plans de même nom local mais d'octets et de tactiques différents. `inventory --cache ...` recense les
reçus et rapports présents, sans les certifier ; `audit --log ... --cache ...` rehash et atteste les plans
du producteur, sans signer. Avec une preuve correcte, `bundle --strict-provenance` sélectionne ces octets
exacts et conserve une preuve par paquet dans le dossier de test, sans reconstruction. Pour le paquet
multi-plans TemporalFix strong demi-taille ou le DistilDRBA t2 entier, voir le [pilote consommateur et
l'inventaire local](../reports/nvidia-prebuilt-local-inventory-20261129.md). Le pilote vérifie les plans
effectivement importés en cache seul, leur priorité à chaud, l'altération ciblée, la signature/révocation,
l'absence et une autre forme incompatible. Avant qualification matérielle, son `--validate-only` est CPU seul.
Les autres plans du cache sans association portable ou preuve historique du constructeur exact ne sont pas
des candidats authentifiés, même si leur reçu SHA local est correct.

## Fabrication locale d'un lot de plans, sans publication

1. Construire le binaire Release avec le **même** TensorRT, CUDA, en-têtes, options et `trtexec` que le
   module qui sera installé. Utiliser la copie de `trtexec` prévue par ce module, pas le repli de
   développement. Partir d'un cache local neuf et autoriser ponctuellement la construction locale. Ne
   pas signer un moteur repris d'un cache ancien, même s'il fonctionne.
2. Pour chaque plan réellement construit et publié, le journal `prepare` donne une ligne
   `plan portable : kirari-prebuilt-v1-…engine = /…/aji-v3-…engine` si l'empreinte du constructeur est celle
   prévue. Conserver la commande exacte, le SHA du modèle et ses dérivations, les profils/format d'E/S, le
   GPU/SM, pilote, CUDA/TRT/OS, l'environnement de fabrication et le rapport `<moteur>.layers.json`. Audit
   Engine Inspector, oracle numérique indépendant, tests de lecture et désérialisation à froid sont
   nécessaires avant d'inscrire une classe dans le lot ; ils ne sont pas prouvés par le seul journal.
3. Pour produire le dossier **non signé** à partir de ces associations (Python ≥ 3.11), par exemple :

   ```sh
   python3 tools/release/make_prebuilt_bundle.py create --tag vX.Y.Z --out /chemin/neuf/prebuilt \
     'kirari-prebuilt-v1-<64 hex>.engine=/cache/aji-v3-<64 hex>.engine'
   ```

   L'outil ne recalcule pas lui-même l'identité de classe (elle vient du vrai planner), copie les plans
   dans un dossier neuf et calcule la taille et le SHA-256 des fichiers copiés. Après qualification,
   vérification des droits de redistribution des plans/poids NVIDIA et autorisation explicite de la release,
   le signataire peut utiliser le mécanisme existant `tools/release/sign-file.sh` sur `plans.toml` pour créer
   `plans.toml.sig`. Aucun changement de clé ou de chemin de signature n'est nécessaire. Les tests locaux
   utilisent uniquement une clé publique de fixture connue.
4. Pour le paquet local direct Linux ou Windows, `KIRARI_PREBUILT_BUNDLE_DIR=/chemin/prebuilt` active la
   copie optionnelle par `package-linux.sh` (avec `KIRARI_PACKAGE_NVIDIA=1`) ou `package-windows.ps1` (avec
   `KIRARI_WITH_CUDA=ON`). L'outil `stage` refuse les entrées mal formées, la signature manquante, les
   liens et les octets qui ne correspondent plus au manifeste, puis copie ses texte et signature à
   l'identique. La signature est authentifiée par le lecteur, pas par cet outil de fabrication. Sans cette
   variable, les paquets restent comme avant. La préflight de publication et l'index de release ne sont
   pas automatisés ici : la clé de classe ne dispense pas de choisir le lot qualifié explicitement.

   La version du **lecteur** portée par le manifeste est stricte, y compris les préversions. Une archive
   de module réutilisée d'une release à l'autre (`trt-<empreinte>`) peut encore marcher avec son cache local,
   mais ses plans du manifeste d'une ancienne version ne sont pas repris à neuf. Un futur lot de release
   doit prévoir un paquet/manifest séparé pour la version cible, sans écraser un asset déjà publié.

## Qualification restante et critères

Les tests CPU `kirari_prepare_tests '[prebuilt]'`, `kirari_app_tests '[prebuilt]'` et
`python3 tools/release/test_prebuilt_bundle.py` exercent nom/classe/UUID, OS, signature, manifeste absent,
révocation, types/tailles/empreintes, symlinks, publication et refus en cache seul, repli local et priorité
du cache. La désérialisation CPU des fixtures est un témoin injecté, pas une validation NVIDIA du plan.

Avant promotion d'une recette, rejouer avec les vrais plans et appareils par classe, Linux et Windows
séparément : cache vide et constructeur absent/interdit, première image à froid, cache chaud, plan présent
compatible (désérialisation/format et qualité), plan absent, altéré ou incompatible, changements de source
et profil, repli Vulkan/CUDA natif effectivement exécutable. Mesurer début→première image, descripteurs,
contexte/warm-up/capture et VRAM. Une signature valide n'établit ni la justesse numérique ni le gain de
performance ; aucun plan de release n'est produit ou promu par les tests de ce chapitre.
