# Durcissement des reçus TensorRT — candidat CPU isolé RC11

Base : `build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate` intacte. Patch
`rc11-builder-receipts-hardening.patch`, SHA-256 `ddc984a1852df7581510d1002ac602b1e634ac949f598f7f1854a5cc72c8ca45` ;
`git apply --check` réussi sur cette base. Les changements sont uniquement dans `overlay/` et n'ont
été ni promus ni exécutés sur GPU ici.

## Défaillance observée

Le vrai lecteur RC11 a chargé Strong Full 1080p, mais le cinquième plan (confiance, 960×540) avait
146132 octets, un journal tronqué à 24576 octets, un Inspector vide et aucun `.sha256`. La première
tentative `BuilderFailed` a été relancée sans timing cache ; la deuxième a réussi malgré le journal
incomplet, puis le cache a publié un moteur sans son reçu. Le cache ordinaire actuel peut même
récréer le SHA au prochain hit verrouillé. Le manque de place temporaire est une forte hypothèse,
pas une mesure instantanée. Le froid reste rouge ; aucun warm/certificat n'a été fabriqué.

## Contrat corrigé

- Seul le nouveau constructeur local `config.raw_vendor` doit désormais ouvrir, vider et fermer son
  journal sans erreur ; une sortie successful doit contenir la version `RUNNING` et `PASSED`.
  Le succès incomplet devient un refus `FileUnwritable`, exclu de la relance sur erreur constructeur.
  Annulation et perte de périphérique restent prioritaires si les erreurs se cumulent.
- Avant une reprise constructeur, les quatre restes du stage sont retirés avec vérification de
  chaque erreur : timing cache, plan, rapport normal, rapport de préchauffage.
- Pour un nouveau build brut, le rapport doit être un JSON entier borné à 64 Mio et 64 niveaux,
  contenant les deux listes d'objets non vides `Layers`/`I/O Tensors`, chaque `LayerType` et `Name`
  respectivement non vide, au niveau direct. Lecture à taille fixe + EOF + publication du rapport
  obligatoire. Le scanner est autonome, sans nouvelle dépendance JSON ou exigence Windows.
  La garde de désérialisation/contrat existante reste inchangée.
- Le nouveau booléen `CacheEntry::require_digest_presence` impose un reçu existant et valide,
  sans forcer le hachage complet à chaque hit : le cache ordinaire garde l'estampille taille/date.
  Le mode certifié conserve son rehash intégral. Sous verrou de clé, un ancien reçu est écarté
  avant le remplacement du plan ; un obstacle non régulier est refusé intact. Si l'écriture du
  nouveau reçu échoue, la production échoue même si le fichier moteur a déjà été renommé. Une
  reprise sans constructeur n'invente aucun reçu ; elle peut importer uniquement un plan signé
  déjà autorisé via la voie import existante et sa garde propre.
- Les anciens constructeurs gardent la politique historique best-effort diagnostic, et le cache
  générique peut encore attester un vrai plan historique sans SHA. Aucun changement de namespace.

## Résultats reproductibles CPU

Le script `qualify_cpu.py` reprend les lignes de compilation Release du build RC11, compile les TU
modifiées et tous les consommateurs directs du header CacheEntry à l'intérieur de prepare et de ses
tests ; les autres objets de tests préparés antérieurement sont réutilisés. Les sources de base des
TU re-compilées sont comparées aux sources du build historique. Le test fake builder est un vrai
processus distinct, les caches/renommages/sidecars sont réels dans un dossier de test privé.

- RED avant changement de production : `out/red/tests-valid-volume.log`, exit 42, 5 cas dont 4 rouges,
  41 assertions rouges ; le seul cas déjà vert est l'import autorisé. Le premier essai de test
  `out/red/tests.log` est conservé mais le petit `/tmp` masquait une partie des retries sous
  `InsufficientSpace`. La répétition RED sur une partition avec >512 Mio a isolé la vraie régression.
- GREEN initial : `out/green/tests.log`, 230 cas, 5376 assertions.
- GREEN final : `out/green-v2/tests.log`, exit 0, **232 cas, 5392 assertions**, compilation ciblée
  Release `-Werror` (logs `out/green-v2/*.compile.log`), format clang-format-20 vérifié.
- Les défauts sont testés sur de vrais fichiers : ouverture de journal refusée par répertoire,
  écritures refusées par `/dev/full` sous Linux, annulation prioritaire, sortie sans version/PASSED,
  Inspector absent/vide/tronqué/liste vide/non publiable, résidus des deux tentatives, SHA absent et
  obstacle de publication, refoulement cache seul puis vraie reconstruction ; imports et legacy.
- Le scanner exact a traité 28/28 rapports TensorRT authentiques RC11 1080p, DRBA4K et GMFSS,
  et rejeté chacune des 28 troncatures à mi-fichier (`out/inspector-corpus.log`). Il couvre aussi
  les chaînes échappées, objets imbriqués, faux champs directs et syntaxes invalides.
- Test isolé complémentaire `late_receipt_failure.cpp` : 2/2 cas verts (`out/late-receipt-failure.log`).
  Un enfant seul impose `RLIMIT_FSIZE=1` après l'écriture d'un plan neuf d'un octet, ce qui autorise
  le vrai renommage mais fait échouer l'écriture finale du SHA. Sans ancien reçu et avec ancien
  reçu invalide, la publication est refusée `FileUnwritable`, le plan neuf existe mais aucun reçu,
  et la reprise cache seul refuse `FieldMissing` sans auto-attestation. Limites du parent vérifiées
  inchangées. Le test ne change pas le patch de production ni son SHA.

Relance (nouveau label, résultats précédents conservés) :

```sh
python -B reports/nvidia-stack-upgrade-20261130/builder-receipts-hardening/qualify_cpu.py green --label green-reprise
```

## Limites et suite

### Candidat reporté sur `origin/main` à `6a7fe551`

Le défaut du constructeur TensorRT brut est reproductible sur cette révision. Cinq des huit cas du banc ciblé échouent sur les sources d'origine. Le patch adapté garde les règles d'import et la garde de désérialisation de `main`. Il exige la présence d'un reçu pour les plans bruts et garde la vérification accélérée par estampille. [Reproduction CPU](../../portabilite-kirari-20261130/diagnostic-nvidia-x4/tfix-s3-full-receipts/production-6a7fe551.md)

Le [patch pour `6a7fe551`](main-6a7fe551-receipts-hardening.patch) porte le SHA-256 `19d9f6bdb3774611392e7f647d10910e93a7d154ec896c1f5d1dd548e462270a`. Il s'applique sans approximation de contexte à une archive exacte du commit. Le build CMake Release utilise les avertissements en erreurs et désactive CUDA pour cette suite CPU. Les huit cas ciblés passent avec 92 assertions. L'ensemble du module `prepare` passe 221 cas et 5 238 assertions avec les vrais graphes RIFE, GMFSS, DistilDRBA et TemporalFix. Les deux échecs d'écriture tardifs injectés sont traités correctement, avec reçu ancien ou absent. [Suite complète](../../../build/chantier-nvidia/upgrade-11.5-20261130/builder-hardening-main-6a7fe551-GDKved/prepare-tests-models.log) · [Injection d'erreur](../../../build/chantier-nvidia/upgrade-11.5-20261130/builder-hardening-main-6a7fe551-GDKved/late-verdict.log)

La qualification matérielle ci-dessous concerne le candidat privé de RC11. La lecture HDR ×4 et le contrôle de paquet Windows restent à exécuter pour cette version du patch.

### Qualification matérielle privée terminée (30/11 10:02)

Relink exact du patch `ddc984a1852d…ca45` : 20 TU Release, 6 liens, tests prepare rerun 232/5392,
ABI66/layout inchangés, module Vulkan bit-identique. App SHA `4b981eac…069b`, module NVIDIA
`98586a59…d383`. [Reçus du relink](../../portabilite-kirari-20261130/slang-cubecl/builder-relink-plan/relink-ddc984a1852d-attempt3/receipt.json).

Dans un clone distinct de l'essai Strong full, les trois portes ont été franchies :

1. Cache seul, constructeur absent : conf non attesté explicitement refusé (`FieldMissing`), aucun SHA
   fabriqué, repli sans TFix et 26 plans/reçus inchangés, sortie normale.
2. Reconstruction unique du conf, 73,4 s, même SHA `d202b103…95e8d3` (146132 octets) que le plan
   suspect mais véritable journal complet 13735 octets, Inspector 8507 octets, 6 couches/2 I/O et
   SHA sidecar 93 octets. Les 25 autres plans/reçus restent exacts. Lecture Strong pleine taille :
   271/270 fraîches/confirmées, 0 manque/perte. Le validateur initial s'est arrêté sur la résolution
   du lien trtexec déjà retiré ; correction mécanique CPU et validation des preuves, sans second
   build ni reconstitution du lien.
3. Reprise chaude unique, constructeur de nouveau physiquement absent : 271/270, 0 manque/perte,
   153/5/159 fenêtres/bords/encodages, 150 rejeux/3 captures, tous les 26 plans et leurs reçus strictement
   inchangés. Original intact au contrôle final.

Reçus séparés conservés : [`result.json`](qualification-reader/results-v1/result.json) (arrêt mécanique),
[`phase02-validation-v2.json`](qualification-reader/results-v1/phase02-validation-v2.json) (CPU),
[`result-resume-v2.json`](qualification-reader/results-v1/result-resume-v2.json) (`completed`, SHA
`ddd85d8fc98f1957344c7e7eaa9666d1678ed771f64841a96bca7105dac82462`). Aucun push de production.

Ce correctif ne prétend pas certifier les anciens plans raw porteurs d'un SHA mais d'un Inspector
absent : la présence de ce dernier n'est imposée qu'aux nouvelles productions locales. Un hit et
un import signé légitime restent distingués uniquement par leur contrat actuel, sans certificat
local unifié. L'estampille ordinaire reste une optimisation anti-corruption non adversariale, pas
une preuve anti-TOCTOU : le cache certifié a toujours sa propre vérification d'octets intégrale.
La transaction des chronos n'a pas été refondue : un rapport valide et une garde réussie peuvent
donner lieu à une mise à jour du timing cache avant l'écriture finale du SHA, même si celle-ci échoue.
Le plan sans reçu reste néanmoins refusé et non auto-attestable.

Qualification restante avant intégration stable : revue du candidat dans la branche de livraison,
couverture du chemin historique Windows sur son système cible et des autres classes de GPU, sans
extrapolation du reçu Ada/Linux. Aucun noyau CUDA modifié dans ce patch, dont le relink et les trois
portes matérielles locales sont documentés ci-dessus. Pas de promotion de la pile 11.5/GMFSS sur ce
seul résultat de robustesse du constructeur.
