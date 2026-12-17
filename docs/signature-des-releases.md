# Publier et signer une release

Le lecteur ne croit un manifeste de mise à jour que s'il porte une signature Ed25519 valide pour la clé publique
compilée dans `KIRARI_UPDATE_PUBKEY` (`src/app/CMakeLists.txt`).

- **Clé publique** : `c09703350d91e8a6ebdb815bf27ec8b662e301c954aed52568da164258d45088` (valeur par défaut de `KIRARI_UPDATE_PUBKEY`), en place depuis le 10 novembre 2026 : l'ancienne clé privée n'a pas été retrouvée.
- **Clé privée** : dans le secret `AJP_UPDATE_KEY` de l'environnement protégé `release` du dépôt des sources (décision
  de Tatoub, 9 novembre 2026). Elle n'est **jamais** dans le dépôt ni dans un message. Une copie de sauvegarde reste
  chez Tatoub, chiffrée.

## Une release, de bout en bout

La CI ne tourne plus d'elle-même (en-tête de `.github/workflows/ci.yml`). Avant l'étiquette, la lancer à la main sur
main, sur le commit à étiqueter : Actions > CI > Run workflow, branche `main`, « Étendue complète » cochée pour une
release finale. Attendre qu'elle soit verte : sans elle, la garde refuse la release.

Une release finale demande aussi les **tests matériels du poste de référence** (noyaux CUDA, NVDEC :
aucune tâche de la CI n'a de carte NVIDIA). Sur le commit à étiqueter, sur le PC Windows 11 et sur CachyOS :
`ctest --preset windows-rtx --output-junit hw.xml` (Windows : tous les tests, rendu et Vulkan de repli sur la vraie
carte compris, que le runner de la CI n'exécute pas ; `windows-rtx-hardware` n'en garde que les tests cachés) ou `ctest --preset linux-prefix-cuda-hardware
--output-junit hw.xml` (Linux), puis `python3 tools/release/hardware_report.py write --platform windows|linux --junit
hw.xml --out hardware-report-<plateforme>.json` et `gh release upload v<VERSION> hardware-report-linux.json
hardware-report-windows.json` (la release de l'étiquette existe après `attach-assets.sh`). La garde vérifie le commit,
l'absence d'échec et le plafond de tests sautés (`tools/release/hardware-skip-ceiling.txt`). Une préversion n'en a pas
besoin.

Quand rien de ce que ces tests jugent n'a bougé depuis une préversion déjà jouée sur le poste de référence, une
**dérogation écrite** les remplace : une ligne `<étiquette> <préversion de référence> <raison>` dans
`tools/release/hardware-waivers.txt`, poussée avant l'étiquette (elle passe par la CI complète comme tout commit). La
garde l'accepte si rien n'a changé entre les deux commits dans `src/gpu`, `src/kernels`, `src/lower`, `src/core`,
`src/onnx`, `src/media`, `src/chain`, la construction (`cmake/`, `CMakeLists.txt`, `CMakePresets.json`) et les
modèles livrés (`fetch-models.sh`, `models-production.txt`, `tools/upscale/models`, `tools/span/models`), et affiche la raison dans le journal de la release ; sinon elle la refuse (`tools/release/hardware-waiver.sh`).

Une release finale a ses notes, `tools/release/notes/v<VERSION>.md`, qui deviennent la description de la page de
release : **en anglais**, comme l'interface, puisque la page est publique (choix de Tatoub, décembre 2026). Sans elles,
la release est refusée (`attach-assets.sh`).

Puis une seule action : pousser l'étiquette `v<VERSION>` (ou `v<VERSION>-rc.N` pour une préversion), où `<VERSION>`
est celle de `project()` dans `CMakeLists.txt`, sur ce même commit. Aucune étiquette ne se pose sans la demande de
Tatoub. Le workflow `release.yml` fait le reste :

1. **Garde** (`release-guard.yml`) : le commit construit est celui de l'étiquette, l'étiquette dit la version de
   `CMakeLists.txt` (`tools/ci/check-version.sh <étiquette>`), et `ci.yml` est vert sur ce commit. Pour une étiquette
   finale (sans suffixe), la garde exige de plus le témoin `ci-verdict` d'un lancement **complet** sur `main`, sans la
   dérogation `allow_arch_red` (le titre « (complète) » du lancement, `run-name`, n'est qu'informatif), les rapports des
   tests matériels ci-dessus, et une **clé de secours compilée** (`tools/ci/check-backup-key.sh`, voir « Clé de
   secours »).
2. **Plateformes**, en parallèle (`release-linux.yml`, `release-windows.yml`, `release-macos.yml`) :
   - Linux et Windows construisent le lecteur avec son **module CUDA** (`KIRARI_WITH_CUDA=ON`, kit CUDA de
     `tools/deps/linux-cuda.sh` ou `windows-cuda.ps1`) et le mettent dans l'archive, à côté du module Vulkan
     (ADR 0018). `check-production-package.py` refuse tout fichier de NVIDIA ; sous Windows,
     `windows/cuda-imports.ps1` refuse toute DLL de NVIDIA importée autre que `nvcuda.dll` du pilote ;
   - avant de joindre quoi que ce soit, chacune **lance son paquet** tel que l'utilisateur le recevra
     (`smoke-linux.sh` : bibliothèques trouvées, `--help`, clip joué en Vulkan logiciel jusqu'à un instantané, AppImage ;
     `smoke-windows.ps1` : zip et installeur, `--help`, désinstallation) ; un échec arrête la release ;
   - chacune joint ses archives à la release de l'étiquette, qui reste une **préversion** pendant ce temps
     (`tools/release/attach-assets.sh`), et sort le SHA-256 de son archive comme sortie de job.
3. **Publier** (job final de `release.yml`, environnement `release`) :
   - `tools/release/check-built-sums.sh` compare les archives téléchargées (le zip, l'archive Linux, l'AppImage et
     l'installeur Windows, ce que les utilisateurs prennent) aux SHA-256 sortis des jobs de construction : on ne
     signe que ce qui a été construit. L'AppImage et l'installeur ont leur section au manifeste (`[linux-appimage]`,
     `[windows-setup]`), que le lecteur ignore ;
   - `tools/release/check-release.sh` vérifie que les archives de Linux et de Windows sont là (celle de macOS, hors
     cible, est facultative) et relit leur inventaire de production : modèles, module Vulkan et module CUDA, rien
     d'autre ;
   - pour une release finale, `tools/release/sign-manifest.sh` écrit et signe `manifest.toml` (canal `stable`),
     `tools/release/verify-download.sh` le revérifie contre chaque archive, et les deux fichiers sont joints ;
   - la release devient finale et « latest », sauf si une release plus récente l'est déjà (relance sur une ancienne
     étiquette). Une préversion reste une préversion, sans manifeste.

Relancer une étiquette : Actions > Release > Run workflow, avec l'étiquette. Une plateforme seule se relance aussi à
la main (son workflow, avec l'étiquette) tant que la release est une préversion ; puis relancer Release pour publier.

Garde à part, dans `veille.yml` : la tâche `manifeste` (chaque lundi) re-signe le manifeste de la « latest » quand il
lui reste moins de 90 jours. Un échec ouvre une issue dans ce dépôt.

## Release rapide (sans tests)

Une seconde voie, au choix de Tatoub (19 novembre 2026), quand tout a déjà été vérifié ailleurs : Actions > **Release
rapide (sans tests)** > Run workflow, sur la branche dont le dernier commit est à publier (main en général), avec
l'étiquette `v<VERSION>` ou `v<VERSION>-rc.N`. Ne pas pousser l'étiquette soi-même : la poussée lancerait la voie
complète ci-dessus.

`release-rapide.yml` vérifie que l'étiquette dit la version de `CMakeLists.txt`, la pose sur ce commit avec le jeton
du workflow (une étiquette posée ainsi ne lance pas de workflow ; une étiquette qui existe déjà doit nommer ce même
commit), puis lance `release.yml` pour l'étiquette avec `sans_tests`, depuis la même branche : un cache GitHub
n'est lu que par sa réf et par main, et sous l'étiquette chaque release recompilait tout. Ce qui tourne alors :

- la **garde légère** : le commit construit est celui de l'étiquette, l'étiquette dit la version. Ni `ci.yml` vert, ni
  témoin complet, ni rapports matériels, ni clé de secours ;
- les **paquets du lecteur**, module CUDA compris, compilés sans les tests unitaires (`KIRARI_BUILD_TESTS=OFF`), l'AppImage et
  l'installeur ;
- la **publication** : pour une étiquette finale, le manifeste signé et la « latest ».

Ce qui ne tourne pas : `rules.yml`, les tests du paquet, la découpe des modèles livrés, la fumée du paquet (Linux et
Windows). La même chose se lance aussi depuis Actions > Release, avec l'étiquette et la case « sans_tests ».

## Réglages du dépôt, une fois

Ce qui suit se fait sur GitHub, sans le PC :

1. **Environnement `release`** (Settings > Environments > New environment) : règle de déploiement « Selected branches
   and tags », avec le motif d'étiquette `v*` et la branche `main` (pour la re-signature hebdomadaire).
2. **Secret `AJP_UPDATE_KEY`** dans cet environnement : la clé privée sur une seule ligne, ce qui ne s'abîme pas au
   collage. Dans Git Bash ou un terminal : `base64 -w0 update-ed25519.pem` (sous Windows, `| clip` la copie), puis
   coller tel quel. Le fichier PEM entier (`-----BEGIN PRIVATE KEY-----` … `-----END PRIVATE KEY-----`) est accepté
   aussi. `tools/release/update-key.sh` lit le secret, accepte ces formes, et vérifie que la clé correspond à
   `KIRARI_UPDATE_PUBKEY` ; en cas d'échec, le journal dit ce qu'il a reçu (longueur, lignes, en-tête) sans afficher la
   clé.
3. **Secret `AJP_RELEASE_TOKEN`** (déjà en place) : un jeton qui peut écrire les releases du dépôt
   `KIRARI_RELEASE_REPO` de `tools/release/versions.env`.
4. **Étiquettes protégées et relecteur requis** (Settings > Rules > Rulesets, puis Environments > `release` > Required
   reviewers) : la création d'une étiquette `v*` est réservée au propriétaire, et le job « publier » (comme la
   re-signature) attend son accord. Le workflow qui s'exécute est celui du commit de l'étiquette : sans cela, tout
   collaborateur qui peut pousser une étiquette peut faire lire `AJP_UPDATE_KEY` à une étape modifiée. La garde de
   release est un contrôle d'intégrité, pas une frontière de sécurité.

Le dépôt des releases est écrit à un seul endroit, `tools/release/versions.env` (`KIRARI_RELEASE_REPO`) : les workflows,
les scripts de paquet et CMake le lisent.

**Expiration.** Le manifeste porte `expires`, 120 jours après sa signature : au-delà, le lecteur le refuse, pour
qu'un ancien manifeste signé ne se rejoue pas. La tâche `manifeste` de `veille.yml` re-signe chaque semaine celui de la
« latest » quand il lui reste moins de 90 jours (signé depuis plus de 30 jours : bien avant les 60 jours après lesquels GitHub arrête les planifications d'un dépôt sans activité) ; il vérifie d'abord les archives contre le manifeste actuel (`resign-manifest.sh`) et se lance aussi à la main. Chaque passage planifié réarme aussi la planification de `veille.yml` (`gh workflow enable`).

## Signer à la main (secours)

Si la CI ne peut pas signer, depuis un poste qui a la clé :

```bash
gh release download v0.11.0 -R Ta2b/kirari-player -D rel -p 'kirari-*'
AJP_UPDATE_KEY=update-ed25519.pem tools/release/sign-manifest.sh 0.11.0 stable rel \
  https://github.com/Ta2b/kirari-player/releases/download/v0.11.0 \
  https://github.com/Ta2b/kirari-player/releases/tag/v0.11.0
gh release upload v0.11.0 -R Ta2b/kirari-player --clobber rel/manifest.toml rel/manifest.toml.sig
```

## Changer ou perdre la clé

- Une nouvelle paire : `openssl genpkey -algorithm ed25519 -out update-ed25519.pem`, puis
  `openssl pkey -in update-ed25519.pem -pubout -outform DER | tail -c 32 | xxd -p -c 64` donne la clé publique à mettre
  dans `KIRARI_UPDATE_PUBKEY`. Les lecteurs déjà installés avec l'ancienne clé ne reconnaîtront plus les manifestes : il faut
  une release manuelle.
- Sauvegarder la clé privée (copie chiffrée chez Tatoub) : sans elle, plus de mise à jour. Une nouvelle clé active
  remplace le secret `AJP_UPDATE_KEY`.

### Clé de secours et révocation

Le lecteur croit deux clés : l'active (`KIRARI_UPDATE_PUBKEY`) et celle de secours (`KIRARI_UPDATE_PUBKEY_BACKUP`, compilée
depuis la 0.11.0). Créer la paire de secours comme ci-dessus, compiler sa clé publique dans
`KIRARI_UPDATE_PUBKEY_BACKUP`, et garder la clé privée **hors ligne**, chez Tatoub, en sauvegarde chiffrée (décision du
9 novembre 2026) : jamais dans la CI, pour qu'un vol du secret `AJP_UPDATE_KEY` reste révocable. Une release finale ne part pas tant
qu'elle est vide : la garde (`tools/ci/check-backup-key.sh`) refuse l'étiquette.

Si l'active est perdue ou volée, depuis le poste qui garde la clé de secours :

```bash
gh release download <étiquette> -R Ta2b/kirari-player -D rel -p 'kirari-*'
UPDATE_KEY="$(cat secours-ed25519.pem)" tools/release/update-key.sh secours.pem   # dit « (secours) »
AJP_UPDATE_KEY=secours.pem tools/release/sign-manifest.sh --revoke <clé publique active> \
  <version> stable rel https://github.com/Ta2b/kirari-player/releases/download/<étiquette> \
  https://github.com/Ta2b/kirari-player/releases/tag/<étiquette>
gh release upload <étiquette> -R Ta2b/kirari-player --clobber rel/manifest.toml rel/manifest.toml.sig
```

`--revoke` écrit `revoked_keys` avant la signature (une ligne ajoutée après coup invaliderait la signature).
`update-key.sh` accepte l'active ou la secours de `src/app/CMakeLists.txt`. Les lecteurs croient ce manifeste,
retiennent la révocation dans `update.toml`, et ne croient plus aucun manifeste signé par l'ancienne clé. Retirer
aussi le secret `AJP_UPDATE_KEY` de GitHub (sinon la tâche `manifeste` de `veille.yml` re-signerait avec la clé volée ;
`resign-manifest.sh` reprend `revoked_keys`, ce manifeste révoque donc sa propre clé et le lecteur le refuse : plus
de mise à jour), puis préparer la release suivante avec une nouvelle active et une nouvelle secours.
`tools/release/test-signing.sh` (CI, `rules.yml`) rejoue cette procédure avec deux paires jetables.

Tant que `KIRARI_UPDATE_PUBKEY_BACKUP` est vide, aucun lecteur livré ne connaît de clé de secours et cette procédure
ne protège personne : la créer avant la prochaine release.

Une clé ne révoque que celles qui la précèdent dans la liste « active, secours » (B26-02) : un manifeste signé par
l'active qui révoquerait la clé de secours est cru pour le reste, mais cette révocation-là est ignorée ; une clé qui se
révoque elle-même est refusée. Sans cela, qui tiendrait l'active pourrait neutraliser le secours. Le manifeste ne sert
que de ce qu'il porte (`version`, `expires`, `notes_url`, `revoked_keys`) : ses sections d'archive sont ignorées par le
lecteur.

## Pas de canal Préversions

Le canal Préversions est retiré (décision de Tatoub, 9 novembre 2026) : une préversion se publie sans manifeste, et
le lecteur ne lit que `https://github.com/<dépôt>/releases/latest/download/manifest.toml`. GitHub appelle « latest » la
dernière release qui n'est pas une préversion.

## Signature des exécutables et des archives (P7.1)

Les workflows de release savent signer ; rien ne change tant que les comptes n'existent pas (un avis
« signature ad hoc » ou « non signés » dans le journal de la CI). Décision de Tatoub pour la 0.10 : aucun compte
acheté pour l'instant ; les releases restent non signées sous Windows et macOS.

### Linux : vérifier une archive, sans compte

Le manifeste signé porte le SHA-256 et la taille de chaque archive : il sert de signature aux archives, sans
outil de plus. Pour vérifier un téléchargement :

```bash
tools/release/verify-download.sh manifest.toml manifest.toml.sig kirari-linux-x64.tar.gz
```

Le script vérifie la signature Ed25519 du manifeste pour la clé publique des releases, puis l'empreinte de
l'archive. Il ne demande qu'`openssl` et `sha256sum`.

### Windows : SignPath Foundation (gratuit pour un projet libre), la voie à prendre

Azure Trusted Signing, renommé Artifact Signing, n'ouvre son profil « Public Trust » aux particuliers qu'aux
États-Unis et au Canada : la voie ci-dessous ne s'ouvre pas depuis la France (Q14 de l'audit). SignPath
Foundation signe gratuitement les projets libres avec son propre certificat (lu sur signpath.org/terms et
docs.signpath.io, décembre 2026) :

- conditions : licence OSI pour tous les composants, aucun composant propriétaire livré (les bibliothèques du
  système, comme `nvcuda.dll` du pilote, ne comptent pas), projet déjà publié et documenté, MFA pour tous les
  membres, une page « Code signing policy » (rôles : auteurs, relecteurs, approbateurs ; vie privée) ;
- point à régler avant la demande : les LUT de `data/luts` partent sans licence (Q3) ; il faut l'autorisation de
  l'auteur ou les retirer du paquet, sinon le projet ne remplit pas la condition « aucun composant non libre » ;
- à demander au support : les modèles téléchargés au premier lancement, et les requêtes en ligne facultatives
  (AniList, AniSkip, AnimeThemes, éteintes par défaut) au regard de leur règle de vie privée ;
- intégration : chaque binaire à signer part d'un runner hébergé par GitHub ; `actions/upload-artifact` puis
  `signpath/github-action-submit-signing-request@v3` (entrées `api-token`, `organization-id`, `project-slug`,
  `signing-policy-slug`, `github-artifact-id`, `wait-for-completion`, `output-artifact-directory`), et chaque
  demande est approuvée à la main par un approbateur. `sign.ps1` reste pour Trusted Signing ; la tâche SignPath
  s'ajoutera à `release-windows.yml` une fois le projet accepté.

### Windows : Azure Trusted Signing (environ 10 $ par mois, États-Unis et Canada seulement)

`tools/release/windows/sign.ps1` signe `kirari.exe` et ses DLL avant le zip, puis l'installeur. Pour l'activer :

1. Créer un compte Trusted Signing et un profil de certificat « Public Trust » (validation d'identité par
   Microsoft, quelques jours).
2. Créer une application Entra ID avec un secret, et lui donner le rôle « Trusted Signing Certificate Profile
   Signer » sur le profil.
3. Dans les réglages du dépôt :
   - variables `AJP_TS_ENDPOINT` (`https://<région>.codesigning.azure.net`), `AJP_TS_ACCOUNT` et `AJP_TS_PROFILE` ;
   - secrets `AJP_AZURE_TENANT_ID`, `AJP_AZURE_CLIENT_ID` et `AJP_AZURE_CLIENT_SECRET`.

La signature est horodatée : elle reste valide après l'expiration du certificat.

### macOS : Developer ID et notarisation (99 $ par an)

`tools/release/package-macos.sh` signe avec le runtime durci, notarise l'app et l'image disque, puis y agrafe
le ticket. Pour l'activer, avec un compte Apple Developer :

1. Créer un certificat « Developer ID Application » et l'exporter en `.p12` avec un mot de passe.
2. Créer une clé d'API App Store Connect (rôle Developer) et télécharger son fichier `.p8`.
3. Créer ces secrets du dépôt :
   - `AJP_MACOS_CERT_P12` (le `.p12` en base64) et `AJP_MACOS_CERT_PASSWORD` ;
   - `AJP_MACOS_IDENTITY` (« Developer ID Application: Nom (ÉQUIPE) ») ;
   - `AJP_NOTARY_KEY_P8` (le contenu du `.p8`), `AJP_NOTARY_KEY_ID` et `AJP_NOTARY_ISSUER`.

Sans les trois derniers, l'app est signée mais pas notarisée : Gatekeeper demande encore une confirmation.
