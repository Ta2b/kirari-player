# Acquisition directe du constructeur NVIDIA — plan d'implémentation

> Pour les agents : tests RED avant le code, revue indépendante, patch isolé par mission. L'intégration et les bancs GPU restent sous contrôle du parent.

**But :** obtenir le constructeur officiel après consentement sans redistribuer son binaire, et sans collision d'identité des plans Linux.

**Architecture :** Windows réutilise une plage deflate du ZIP exact ; Linux ajoute une méthode étroite de fichier vendor pour le `.deb` authentifié, dont le membre régulier est extrait dans le staging existant. Le module et les caches associent explicitement le constructeur Linux brut à son identité attendue, et la production des archives reste fail-closed.

**Tech Stack :** C++23, liblzma Linux (`liblzma.so.5` portable), Curl/download existants, CMake, Catch2, Python3, Bash/PowerShell et CI GitHub.

**Spec :** `reports/nvidia-builder-direct-design-20261129.md`, approuvé explicitement par le propriétaire (« Oui, lance la mise en œuvre »).

## Contraintes globales

- Base b4549681 (le correctif P0 test/docs pourra être intégré avant ces missions, aucun chevauchement prévu). Pas d'édition du worktree géré ni de main par les agents ; patches exacts séparés, pas de push. Pas de GPU ni build lourds concurrents du banc parent.
- TensorRT 11.3.0.99 / CUDA 13.4.3 exact ; aucune nouvelle fonctionnalité de lecture, aucun accès avant consentement, aucun package-manager système, pas d'archive vendor redistribuée dans la release normale.
- Linux `.deb` 805470 octets SHA `7e8ca0e614318edeeda5ac511f0084081fbfed566b5883c2eeaf83d60a41b05f`, membre `./usr/bin/trtexec` taille2446792 SHA `d49f72d015be669c1ba584a3ed3bd02b245414f8b13073841c3d625daab56ac2`. Windows membre offset1174183655 packed436628 size956528 SHA `d32899c4a9fcd254e626092a34ab83631222c1d7904bb61da6a1801feef62139`. URLs exactes de la spec.
- Méthode catalogue retenue : `method = "deb-trtexec"`, `archive_sha256` requis, `data_offset=0`, `packed_size` archive, `size`/`sha256` membre, `arch` vide. Pas de champ de nom de membre contrôlé par l'index. Anciennes méthodes `stored`/`deflate` conservent comportement.
- Les namespaces du timing cache ne doivent jamais fractionner le verrou commun GPU. Ancien cache privé conservé ; pas de clé perçue basée sur le constructeur absent en cache seul. Pas de promotion sans compilation, preuve numérique et CTest.

## Mission A — catalogue et installation Linux (module core/app)

**Fichiers :** `src/core/model_index.{h,cpp}`, `src/app/play/engine_online.cpp`, `engine_vendor.{h,cpp}`, `engine_install.cpp`, `engine_space.cpp`, helper d'extraction ciblé adjacent si nécessaire ; `cmake/Dependencies.cmake`, `src/app/CMakeLists.txt`, `tests/unit/core/model_index_test.cpp`, `tests/unit/app/engine_online_test.cpp`, `engine_install_test.cpp`, autres tests directement concernés par reprise/mode. Ne pas modifier les scripts release/versions ni builder.

**Interface :** le `VendorFile` existant représente `deb-trtexec` et archive SHA ; helper commun d'identité de `.part` (archive SHA pour ce cas, membre SHA ailleurs). Les fonctions existantes `parse`/`fetch_vendor_file`/`reuse_vendor_file` gardent leur interface extérieure. Le constructeur Linux est toujours sans `arch`.

- [ ] RED `Constructeur Linux : archive officielle bornée` : parse une entrée correcte avec les valeurs spécifiées, la conserve et refuse archive SHA absente, offset non-zero, mauvais nom/plateforme/architecture ou taille hors limite. La validité de l'entrée entière doit d'abord échouer sur b454.
- [ ] RED `Catalogue : seules les URL exactes constructeur sont admises` : le catalogue avec membre Windows officiel et Linux officiel est accepté, un domaine/path/nom/méthode modifié est refusé, sans changer l'acceptation pypi. D'abord échec sur admission exacte.
- [ ] RED `Fichier tiers : Debian installe uniquement le constructeur vérifié` : serveur/fixture locale d'une archive ar + tar.xz minuscule, SHA d'archive et membre indépendants, sortie régulière exacte, exécutable ; aucune autre entrée installée. Ajouter cas checksum archive/membre faux, membre absent, lien/duplicate/troncature, limites, annulation/reprise `.part`, staging non publié et reuse sans modifier un hardlink. Réutiliser les tests de réseau local existants ; ne pas faire d'accès NVIDIA dans les tests ordinaires.
- [ ] Exécuter RED core/app ciblé (créneau CPU autorisé par parent), fournir résultats et échec attendu. Si le code de test ne compile pas, corriger le test avant implémentation.
- [ ] GREEN implémenter choix `deb-trtexec`, parse/allowlist exact, extraction AR+tar.xz bornée avec liblzma Linux, hashes avant diverses étapes, mode exécutable et réutilisation, reprise/space/purge cohérentes. Aucun chemin d'extraction arbitraire ou installation système. Ajouter dépendance explicite Linux ; préserver Windows sans liblzma.
- [ ] Rejouer tests de mission, vérifier anciens stored/deflate, `clang-format-20`, puis rapport de patch sans push. Parent exécutera suite intégrée.

## Mission B — acquisition build et identité constructeur Linux

**Fichiers :** `tools/release/versions.env` (propriété unique B), `tools/deps/linux-tensorrt.sh`, `src/gpu/cuda/backend/CMakeLists.txt`, `entry.cpp` et code config backend si nécessaire, `src/prepare/builder.{h,cpp}`, `process.*` seulement si indispensable ; tests `tests/unit/prepare/*builder*`, `*trtexec*` et backend tests config. Aucun fichier core/app/packaging/CI partagé avec A/C.

**Interface fournie à C :** `TENSORRT_LINUX_BUILDER_URL`, `TENSORRT_LINUX_BUILDER_ARCHIVE_SHA256`, `TENSORRT_LINUX_BUILDER_SHA256`, `TENSORRT_WINDOWS_BUILDER_SHA256` ajoutés à `versions.env` ; mode CMake `KIRARI_TRTEXEC_RAW_VENDOR` actif pour Linux release, défaut compatible environnement historique. Le script de dépendances `--trtexec` en mode release acquiert le `.deb` exact et membre brut, sans install système. Déterminer comment distinguer mode explicitement sans changer les autres appels.

- [ ] RED test local plan identity : le changement du constructeur brut entraîne deux clés locales et timing namespaces distincts, le cas historique non activé reste stable ; cache seul utilise l'empreinte attendue même sans fichier. Test du verrou commun par device/runtime indépendamment du suffixe. Préférer comportement observable via chemins/clé produite, pas grep code.
- [ ] RED test processus enfant : spec principale et prewarm reçoivent uniquement le dossier runtime authentifié en mode brut, sans modifier l'environnement parent ; voie historique/fallback reste compatible. Test exact SHA de source builder et refus remplacement/corruption. Vérifier cas Windows hash inchangé.
- [ ] Organiser un RED qui échoue pour le contrat attendu avant le code (si une interface nouvelle doit être exposée, faire le minimum nécessaire pour compiler le test et démontrer l'échec de comportement). Créneau CPU exclusivement parent.
- [ ] GREEN acquisition .deb build et pin archive/membre, non patchelf en mode brut ; SHA compilé et attendu séparé du SHA constaté optionnel, disponible en cache seul. Linux `ProcessSpec.extra_env` par enfant ; namespace local et deux timing caches, verrou commun inchangé. Pas de changement ABI GPU non nécessaire. Conserver plan portable et refus.
- [ ] Tests ciblés verts, compile backend, puis preuve runtime séparée (aucun GPU avant parent). Fournir patch/rapport.

## Mission C — locks, génération et archives release

**Fichiers :** `tools/release/nvidia-vendor/tensorrt-{windows,linux}-x64.lock`, `tools/release/vendor-index.py`, `check-vendor.py`, `check-engine-archive.sh`, `package-linux.sh`, `package-windows.ps1`, `.github/workflows/release-{linux,windows}.yml`, docs distribution et tests scripts. `versions.env` lecture seulement, variables B. Dépendance CI Linux liblzma-dev si non déjà installée à coordonner avec A ; pas de modification CMake core/app ni builder.

**Interface :** nouvelle méthode `deb-trtexec`/`archive_sha256` de A ; pins de B ; candidat ZIP Windows dans report exact. Archive normale sans trtexec vendor ; contrôle explicite SHA/NEEDED source du build, lock constructeur présent et exact, pas de fallback bundle. Toute option privée hors publication est distinguée et ne doit pas passer contrôle de release.

- [ ] RED tests Python locaux avec réponses HTTP simulées/fichier local : `vendor-index` refuse 200, Content-Range faux ou longueur inattendue avant lecture même pour HEAD grand, accepte 206 exact ; aucun transfert massif. Exécuter léger si possible sans perturber le parent. `check-engine-archive` : archive module seule admissible si lock constructeur exacte, archive contenant vendor trtexec refusée, lock absent/incomplet refusé. Tests de scripts observables en exit codes/artefacts.
- [ ] GREEN gardes `vendor-index`/`check-vendor` explicites deux constructeurs, locks signés prêts, scripts package Linux/Windows excluent binaires vendor, fail closed sans lock, vérif SHA + NEEDED avant exclusion ; workflows attendent archive correcte et variables mode brut Linux. Préserver contenu Vulkan/base, licence/consentement et prébuilt optionnel. Vérifier statiquement PowerShell sans prétendre exécution Windows locale.
- [ ] Rejouer tests scripts, format, workflow static ; transmettre patch et logs sans push. Parent exécutera CI complète/paquets sur SHA final.

## Intégration parent et critères de clôture

1. Garder les trois patches tests isolés jusqu'au RED réel ; combiner sans chevauchement, compiler dans scratch après fin des bancs actuels. Puis code et GREEN, revue indépendante du diff combiné.
2. Compiler Release Linux, les contrôles d'identité et téléchargement réel petit paquet (avec consentement de test et staging privé), pas d'installation système. Vérifier licence/empreinte, runtime réellement chargé, aucun fallback silencieux, repli cache seul, plan/Inspector et oracle indépendant. Windows nécessite vraie installation et preuve équivalente, pas seulement CI de compilation.
3. Comparer les coûts et la stabilité des recettes de nouvelle identité sur Ada, requalifier modèles concernés et lecture combinée ; autres GPU/OS/packaging épinglés et CI complète restent des portes. Si la nouvelle route ne passe pas, ne pas promouvoir. Pas de release ou tag non autorisé.
