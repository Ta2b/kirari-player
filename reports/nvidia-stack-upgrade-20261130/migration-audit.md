# Migration pile NVIDIA Kirari — audit 2026-11-30

Base exacte : `2dd6daf016bf4c1408ec22c9b6fc24bdbe0d0d5a` (`release-engine-cleanup`).
Ce document décrit les octets vérifiés et le patch candidat. Ce n'est pas une qualification matérielle ou une autorisation de publication.

## Versions et provenance

- [TensorRT 11.5.0 release notes](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/getting-started/release-notes-11/11.5.0.html) : CUDA 13.5. Le [README du tag v11.5](https://github.com/NVIDIA/TensorRT/blob/v11.5/README.md) donne les archives GA `11.5.0.63`, CUDA 13.5, et les liens exacts. Commit en-têtes `7fe18f085276e1e1dd1f872c5b6568143b31b57d`.
- [CUDA Toolkit Archive](https://developer.nvidia.com/cuda-toolkit-archive/) et [manifest redist 13.5.0](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.0.json) : version publique 13.5.0 ; le manifeste réellement téléchargé a SHA-256 `401529e951b845788177f999c0756c520c4d0db1cd4cd05c0a295e331884b596`. `13.5.1` du README OSS n'a pas de manifeste public (HEAD 404 observé par identité). Le manifeste contient nvcc, crt, libnvvm, cudart et NVRTC 13.5.37, CCCL 13.3.5.0.6, NVTX 13.5.25 sur Linux et Windows x64.
- [TensorRT wheel index](https://pypi.nvidia.com/tensorrt-cu13-libs/) : empreintes SHA-256 des archives annoncées pour Linux `56f4b6764cf86ed22202234b7a89d22a6b817493ab76f0c9d1a8d55d8497efdc`, Windows `d656f2e523e822993915ef8d7b70557afab69182f19315ddc8c326eacef2d645`. [NVRTC wheel index](https://pypi.nvidia.com/nvidia-cuda-nvrtc/) : version 13.5.37, SHA annoncé Linux `86b4d68058807988b7d9af5b44917a0601e9c337f35ccd657bfb3c759ff8d8bc`, Windows `e8e6c10b251385707ae3abd7b4ee118de6736fd7678d0f0f4eab4d759f679c21`.
- Archive SDK Linux officielle : 3 748 232 581 octets, SHA calculé `ebeaadd0e259e461c2c39d21ca8232f6a575241006eb0d93050e38d6b324d7bc` dans le manifeste local candidat du 28/11. ZIP Windows officiel : 1 988 739 155 octets, SHA recalculé en flux par identité `802faa3ca9ca15715b41b5057b8c85a906a26515f64eed410b596b376e2fa9da`. Pas de checksum officiel indépendant trouvé pour ces deux archives SDK.
- [Support matrix TRT11.5](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/getting-started/support-matrix.html) : SM ≥ 7.5, CUDA 13.x branche pilote minimale R580. Seuils existants Kirari 580.65 Linux / 580.88 Windows conservés. Les autres GPU et pilotes ne sont pas matériellement qualifiés ici.

## Constructeurs directs

Linux : `libnvinfer-bin_11.5.0.63-1+cuda13.5_amd64.deb`, 903 518 octets, SHA archive `6f29eaff8bfc658dd917c31701f09991e5fed6593781c32a9c5cbeb07a5289de`; membre `./usr/bin/trtexec`, 2 747 640 octets mode 0755, SHA `af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85`. `readelf -d` : libnvonnxparser.so.11 et SONAME système, aucun RPATH/RUNPATH. Aucun code du paquet exécuté.

Windows : lecture directe `vendor-index.py` du ZIP GA officiel, méthode deflate, offset 277 928 189, packed 458 969, size 1 005 680, SHA `1cedc1738d4af0f3b4a5b517d019476a89a5b37ded0a725f6304395f8df4433f`. Sélection `^trtexec\.exe$`, contrôles HEAD/206/Content-Range/Content-Length, pas de ZIP entier par cette méthode.

## Verrous distribués : octets mesurés, pas RECORD présumé

Script audit `record_locks.py`, exécution `python3 -I record_locks.py --stream --platform windows`, puis Linux. Chaque requête ≤ 8 Mio, décompression ≤ 4 Mio par bloc, SHA-256 de tout membre recalculé, taille ZIP et CRC32 comparés. Aucun gros fichier conservé. 14 entrées exactes par OS (constructeur, 11 TRT, 2 NVRTC). Les fichiers `record-audit-{linux,windows}.json` archivent URL, SHA annoncé de roue, tailles, RECORD SHA, volumes/ranges, digest direct et divergences.

| Plateforme et roue | Octets transférés | Ranges | Membres | RECORD divergent |
|---|---:|---:|---:|---:|
| Windows TRT | 1 958 021 707 | 267 | 11 | 11 |
| Windows NVRTC | 49 220 277 | 17 | 2 | 0 |
| Linux TRT | 2 105 843 041 | 286 | 11 | 0 |
| Linux NVRTC | 58 157 250 | 18 | 2 | 0 |

Les onze DLL TRT Windows ont chacune 10 352 octets supplémentaires par rapport à RECORD, et un SHA différent. Cause possible : signature Authenticode ajoutée après génération de RECORD (hypothèse). Ne jamais réutiliser le RECORD pour sceller ces DLL.

## Patch candidat

`/tmp/kirari-stack115-full.patch` (SHA `58ec0061f1417ec979ff53f8f2f7d3abd42e42a7935b7abcd49ca19f51896d7d`) : 21 fichiers. `cmake/Dependencies.cmake`, `versions.env`, les deux locks, les gardes exacts Python/C++, fixtures, documentation. Nouveau contrôle de version du paquet dans le garde de publication = version TRT épinglée ; évite de ranger un runtime neuf dans un dossier de cache d'une ancienne version. Test de cohérence entre pins et locks, y compris NVRTC. La liste d'architectures reste celle des fichiers proposés par les roues : sm75/80/86/89/90/100/120.

`/tmp/kirari-stack115-from-linux-candidate.patch` (SHA `8d87d530ab5271f211294fa8ae466def18d944af051d12d0137a7705099dbfdc`) s'applique après le patch Linux 2 fichiers. Vérifié par application successive sur copie exacte, puis comparaison octet par octet des 21 fichiers avec le full.

Ne pas remplacer les mentions historiques 11.3 dans les tests de clé/version/cache, les notes de banc ou les observations d'ICE NVCC Windows sans nouvelle preuve. La garde DRBA4K des SHA qualifiés ne doit pas être relâchée ; une nouvelle identité de plan doit repasser son oracle. `trt-fingerprint.sh` inclut versions et locks ; les plans locaux/portables et timing caches restent isolés par runtime et identité builder. CUTLASS vendored inchangé.

## Vérification réalisée (CPU/scripts seulement)

- RED version ancienne avec nouveaux locks acceptée, pin NVRTC manquant ; GREEN après garde/version pin : 12 tests vendor, 7 tests production, suite release scripts complète, 5 tests PowerShell sur Linux. Clang-format 20, bash-n, diff-check et `git apply --check` OK.
- Pas de build C++, GPU, exécution de Windows, tag ou publication par cet audit. Les tests C++ fixtures mis à jour doivent être compilés/exécutés dans la qualification parent. CI Windows de la stable est à diagnostiquer séparément.

## Runtime privé exact Ada

`runtime_exact.py` a installé uniquement les six bibliothèques dans `/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/runtime-exact`, via les mêmes plages et SHA, écriture directement dans staging, sans roue conservée. Deux symlinks locaux authentifiés : libnvrtc-builtins.so.13.5 et trtexec. Tous les 8 membres rehachés après écriture, tailles et SHA égaux au lock, publication atomique. Octets fichiers réguliers attendus : 1 447 103 920 ; libre final 6 462 271 488 octets, réserve contrôlée ≥ 3.5 Gio. Aucun GPU exécuté.

Étapes suivantes : compiler Release sur toolkit exact ; vérifier `ldd`/versions contre ce runtime, constructeur brut réel, parité indépendante RIFE/DRBA/GMFSS/TFix/SPAN aux mêmes réglages, rapports ptxas/Inspector, cadence intégrée et repli ; CTest et CI Linux/Windows exactes, contrôler archives et installation froide/reprise, puis seulement décider promotion. Une précédente campagne 11.5 avec trtexec OSS corrigé et bibliothèques du tar ne qualifie pas les octets du runtime roue.
