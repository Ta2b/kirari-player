# Relink privé RC11 — receipts raw_vendor, préparation CPU

Statut : inventaire confirmé, relink CPU privé **PASS** pour le patch autorisé `ddc984a1852df7581510d1002ac602b1e634ac949f598f7f1854a5cc72c8ca45`. Aucun GPU ni patch produit appliqué. Ce dossier ne dépend d'aucun objet N2/GMFSS expérimental ou Vulkan TemporalFix. Résultat exact en fin de document.

## Base et contrôles

Dans `build/chantier-nvidia/upgrade-11.5-20261130/` :

- Base source RC11 : `rc115-stack-only-candidate/`. Arbre d'origine de CMake : `src/`. Répertoire Release : `build/`. Source de la qualification raw_vendor publiée : `cert-exact-stage/stage` et `stage-proof.json`.
- Comparaison octet à octet refaite : `src` 1292/1292, `tests` 515/515, `cmake` 8/8, `data` 8/8 ; unique divergence `src/gpu/cuda/backend/tensorrt_gmfss_fused.cpp`. **Toujours recompiler cette TU depuis RC11 stock**, même si le patch receipts ne la touche pas. Ne pas recycler les objets/caches candidat GMFSS ou N2.
- Les trois binaires CMake correspondent SHA256 au stage publié ; ceci garantit leur provenance binaire, pas l'identité du contenu de la TU divergente. La référence A exacte est le relink stock RC11 avec cette TU corrigée. Le test A/B futur devra garder ce même correctif stock dans les deux bras.
- 1002/1002 commandes de compilation ont un bloc `ninja -t deps` `VALID`. Les fichiers CMake/ABI restent hors portée de l'inventaire nominal. Aucun rebuild Ninja sur le répertoire historique.
- C++23 Release (`-O3 -DNDEBUG`, visibilité cachée, flags d'avertissement de la commande originale) ; la TU CUDA backend est C++ ordinaire, pas `.cu`, compilée avec `KIRARI_BOUNDARY_HASH=0xf0c8ed2b280f0543ULL`, `KIRARI_TRTEXEC_NO_FALLBACK`, `KIRARI_TRTEXEC_RAW_VENDOR`, SHA épinglé `af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85`. TensorRT 11.5.0.63 et headers CUDA existants. Ne pas changer les defines ni les libs lors du relink. Pas de nouveau code GPU, donc pas de compilation ptxas attendue dans les scénarios actuels.

## Fermeture exacte des dépendances

`cache.h` seul : 10 objets déjà compilés incluent ce header (directement ou transitivement) : builder, cache, cache_purge, player_engines, prepare_helper et cinq objets tests. Une correction de ce header nécessite de remplacer `libkirari_app.a` et `libkirari_prepare.a`, pas seulement builder/cache. `builder.h` seul : 26 objets, dont 18 C++ du module CUDA. `trtexec_command.h` seul : 47 objets, dont 18 C++ du module CUDA.

Piège tests : `tests/unit/prepare/support.h` expose un chemin helper absolu via `KIRARI_PREPARE_HELPER`. 14 tests voient ce header, dont certains sans lien direct avec cache. Recompiler **les 14** avec chemin du `kirari_prepare_helper` privé (sinon le test peut appeler le vieux helper). Le chemin d'output du helper dans le JSON est celui encodé dans la macro. Les autres macros de modèles restent stock ; les tests GPU / tests de modèles lourds ne sont pas exécutés par défaut.

| Scénario | TUs (incl. stock GMFSS et helper privé) | Archives copiées | Liens | Estimation scratch (Mio) |
|---|---:|---|---:|---:|
| builder.cpp + cache.cpp + cache.h | 20 | app, prepare | 6 | 157,1 |
| + builder.h | 38 | app, prepare | 6 | 161,8 |
| cache header, tous consommateurs | 20 | app, prepare | 11 | 207,8 |
| + trtexec_command.h, tous consommateurs | 58 | app, prepare | 11 | 218,4 |

Ce sont des sommes de tailles **stock** des objets, copies privées d'archives et sorties finales, pas une mesure de RSS GCC/ld. Le pic du compilateur et linker n'a pas été mesuré. Viser <500 Mio de fichiers scratch, deux jobs maximum, liens séquentiels. Ne pas copier les archives kernels CUDA ni les >1 Gio de bibliothèques vendor : les relinks utilisent leurs originaux, et le stage privé utilise leurs liens vérifiés.

`libkirari_prepare.a` est liée statiquement dans 11 sorties. Le noyau minimal de test porte app, modules TensorRT et Vulkan, outil Vulkan `kirari_onnx_info`, helper et tests prepare (même si le module Vulkan n'inclut aucun header modifié). Les cinq autres sorties sont app_tests, backend_tensorrt_tests, gpu_ir_tests, vk_backend_tests, fuzz_replay ; planifier aussi leurs relinks avant de les utiliser, via `--all-consumers`. Aucun test n'est lancé par le planificateur.

## Planificateur reproductible

```sh
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer
p=reports/portabilite-kirari-20261130/slang-cubecl/builder-relink-plan
python "$p/plan.py" --output "$p/planned-cache-header.json"
python "$p/plan.py" src/prepare/builder.cpp src/prepare/cache.cpp src/prepare/cache.h \
  src/prepare/builder.h --output "$p/planned-builder-header.json"
python "$p/plan.py" --all-consumers --output "$p/planned-all-consumers.json"
```

Le script est intégralement read-only côté base/build. Pour le patch final, passer **la liste exacte des fichiers changés** (incl. tests/headers), pas la liste supposée ci-dessus. Les reçus JSON contiennent source/objets, causes transitives, commandes argv complètes, hashes stock, chemins d'archives et liens ; `/dev/shm/KIRARI_PRIVATE` est un marqueur à substituer au scratch réel. Un nouveau header est accepté seulement si ses TU appelantes déjà modifiées figurent dans la liste ; auditer ses inclusions nouvelles. Une nouvelle TU `.cpp`/modification CMake est refusée exprès : il faudra ajouter l'objet à l'archive ou au lien à partir d'une commande du même target et vérifier la règle CMake effective ; ne pas omettre cette TU parce qu'elle n'existe pas dans les vieux depfiles. Toute modification hors prepare/tests prepare ou frontière backend nécessite une nouvelle revue d'ABI.

## Protocole d'exécution privé

1. Épingler le SHA du patch, appliquer dans une copie/overlay, vérifier le SHA exact de chaque source changée (ainsi que tous les fichiers supposés stock). Générer le plan et consigner le SHA de ses annexes. Utiliser A et B séparés. A recompilera stock GMFSS (et, au besoin, le helper privé stock). B recompile stock GMFSS + fermeture des modifications. Si A est déjà le relink stock d'une campagne antérieure, vérifier les commandes et le manifeste exacts avant réemploi ; ne jamais réemployer son archive prepare modifiée.
2. Créer un scratch de propriétaire unique avec `mktemp -d /dev/shm/kirari-raw-vendor.XXXXXXXX`; créer `source`, `objects`, `archives`, `linked`, `stage`, `logs`. Pour `source`, utiliser un arbre avec **vrais répertoires** et symlinks de fichiers vers RC11 exact, remplacés par copies du patch attesté uniquement. Inclure `src`, `tests`, `cmake`, `data` et autres fichiers stock vus par les commandes. Ne pas écrire à travers un symlink. Vérifier les SHA et le chemin réel avant compilation. Un simple `-I overlay` n'est PAS suffisant pour les `#include "cache.h"` locaux depuis une TU stock ; la racine de tous les fichiers et inclusions doit être le miroir. Le plan remplace le préfixe historique par le miroir, y compris TOML et `-ffile-prefix-map`, et conserve les headers générés dans `build`.
3. Suivre `compile[].args` après substitution du marqueur, `cwd=build`, max deux jobs. Créer dossiers parents des sorties, logs complets par TU ; ne pas utiliser shell `eval`. Stop sur avertissement traité en erreur (`-Werror` additionnel, à consigner) ou code non nul. Hash de l'objet et du source compilé, journal complet avec argv. Vérifier les `.d` produits en qualification ou `-MMD -MF <scratch>` pour détecter les inclusions accidentelles hors miroir et les nouvelles dépendances. Aucun fallback vers objets stock non reconstruits en cas d'erreur.
4. Pour chaque `archives[]`, vérifier SHA stock, copier dans `copy_to` **sans** hardlink, exécuter `update` (`ar rcs`). Vérifier `ar t` avant/après : membres uniques, même ensemble sauf ajout explicitement attesté. Les fichiers `.o` doivent conserver le basename membre stock ; le chemin relatif complet du plan évite les collisions entre targets. Aucun `ar` sur archive historique. Tous les liens consommateurs utilisent les remplacements d'archive et objets bruts (CUDA plugin). Le paramètre `--dependency-file` du linker est ôté du plan pour éviter une écriture dans Ninja d'origine ; `-Wl,--build-id`, RPATH, bibliothèques et ordre de lien sont conservés.
5. Exécuter `links[].args` dans `cwd=build`, séquentiellement, `-o` privé. Le helper doit être lié avant d'exécuter les tests prepare ; aucune exécution automatique par le lien. Vérifier présence + SHA des sorties. Conserver `readelf -d`, `ldd` et identités ABI/layout. Monter le stage `linked kirari + deux modules relinkés` ensemble, avec symlinks `trtexec`, runtime CUDA/TensorRT, `models` et `luts` exactement depuis `cert-exact-stage/stage`. Reprendre l'environnement du stage stock (notamment `LD_LIBRARY_PATH` pointant vers ce stage exact, pas laisser le RPATH package choisir une autre libnvinfer). Ne pas modifier le stage original ni recopier les bibliothèques lourdes. Vérifier les hashes vendor du `stage-proof.json`.
6. CPU seulement : exécuter tests Catch2 ciblés builder/cache/certified/raw_vendor selon les tags du patch, d'abord lister les noms et vérifier l'usage du helper privé ; chemins temporaires privés, aucune invocation du véritable `trtexec` CUDA. `--version` lecteur et ABI exports purement CPU (`kirari_backend_abi` 66 et `kirari_backend_layout` identique RC11), sans `Backend::create`. Lancer aucun test backend GPU à ce stade. Pinner le résultat de la qualification à la recette et aux preuves du patch final. En cas de doute sur un test, inspecter source avant exécution.

Les scripts précédents ayant démontré la méthode en CPU sont `../tfix-glue/backend-private-reviewed/relink_private.py` (conservation ABI, archives/depfiles privées) et `reports/tfix-window-n2-20261130/candidate/relink/manifest.json` (correction TU GMFSS stock, module CUDA privé). Ce nouveau plan ne lance ni l'un ni l'autre.

## Résultat du relink autorisé : ddc984a1852d

Patch `reports/nvidia-stack-upgrade-20261130/builder-receipts-hardening/rc11-builder-receipts-hardening.patch`, SHA256 complet `ddc984a1852df7581510d1002ac602b1e634ac949f598f7f1854a5cc72c8ca45`, vérifié avant et après. Le parseur `inspector_report.h` est header-only, aucune nouvelle TU ni changement CMake/ABI. Le relink se base sur `relink.py` et les commandes exactes générées dans `relink-ddc984a1852d-attempt3/plan.json` (six fichiers modifiés). Un `git apply --check` et `git apply` ne sont effectués que sur le miroir isolé, avec comparaison SHA à l'overlay de l'auteur de chacun des six fichiers. `-MMD` confirme les headers du miroir, dont `inspector_report.h`. Les deux tentatives RAM préalables ont échoué techniquement (EDQUOT du `/dev/shm` hôte) avant relink ; les reçus rouges sont conservés, les deux scratch RAM incomplets retirés. D'où recours au fallback disque borné, sans changement des flags ou du patch. Reçu vert : `relink-ddc984a1852d-attempt3/receipt.json`.

- **20 TUs** (`-Werror`), 2 archives privées, 6 liens, 165 113 701 octets de scratch hors symlinks. Source `tensorrt_gmfss_fused.cpp` exacte RC11 stock recompilée. Toutes les sources et objets ont leurs SHA et journaux. Tous les liens d'exécutables utilisent les bibliothèques historiques non modifiées, sauf archives explicitement remplacées.
- **5392 assertions, 232 cas PASS** `[prepare]` du binaire relinké ; tous les 14 objets dépendant de `support.h` reconfigurés vers le vrai helper privé de cette campagne. Aucun `trtexec` réel invoqué par ces tests simulés.
- Les deux modules stock et les deux modules relinkés exposent ABI 66 et layout `b7be1118b57903de`. Le lecteur donne `kirari 0.13.0`. `readelf`, `ldd` et SHA vendor vérifiés. Vulkan relinké bit-identique au stock (preuve qu'aucun membre prepare modifié n'a changé son binaire).
- Aucun kernel GPU ni constructeur TensorRT réel lancé. La qualification GPU de la future recette, si nécessaire, reste distincte et réservée par le coordinateur.

Stage privé : `relink-ddc984a1852d-attempt3/artifacts/stage/`. Binaries SHA256 :

| Binaire | SHA256 |
|---|---|
| `kirari` | `4b981eac0709d05a79d2f930172a98f99093e7ab161cd25374c6a838c1f7069b` |
| `kirari_backend_tensorrt.so` | `98586a598e93a4e77e3a20e29da437797cac7cf7e43e9642b4c561bd8362d383` |
| `kirari_backend_vulkan.so` | `47829cb4b2f991ae95f63b2d4daa238ca777bf4cbe7c855d2e9896c5da71336a` |

Replay CPU (sur nouvelle étiquette de preuve, ne pas écraser la campagne ci-dessus) :

```sh
PYTHONDONTWRITEBYTECODE=1 python relink.py \
  --patch /home/ta2b/Documents/Ultimate-Anime-VideoPlayer/reports/nvidia-stack-upgrade-20261130/builder-receipts-hardening/rc11-builder-receipts-hardening.patch \
  --sha256 ddc984a1852df7581510d1002ac602b1e634ac949f598f7f1854a5cc72c8ca45 \
  --attempt 4 --disk-scratch
```
