# Correctif reçus TensorRT — qualification lecteur Strong pleine taille

Prévol **CPU uniquement**, sans modifier ni cloner le profil public de la sonde d'origine. `preflight-v1.json` atteste à nouveau exactement les 21 plans du `full-contract.json`, les quatre autres nouveaux plans via leurs `.sha256`, journaux et Inspector archivés, soit 25 plans conformes. Les 26 noms, octets et sidecars présents sont inventoriés individuellement. Conf est resté le suspect : `d202b103a29716ae099a29e61ef77f0c9e99ddc7f51626a6829eaca23495e8d3`, 146 132 octets, pas de `.sha256`, journal 24 576 octets SHA `f6ce2088…`, Inspector 0 octet. La source vidéo, les modèles dérivés (cinq pièces Strong full et deux manifestes), tous les autres dérivés du cache, les actifs vendor, les réglages Strong/plein/SRD grade OFF et le timing cache original sont hachés en lecture seule. Le prévol réel a terminé exit0 et **n'a créé aucun profil ni plan**.

**Résultat final 10:02 : `completed`.** Phase01 refus exact sans auto-attestation ; phase02 unique
construction conf avec journal complet, SHA et Inspector 6/2, plan bit-identique au suspect, 25
autres intacts ; phase03 reprise sans constructeur, 271/270 nouvelles/confirmées, zéro perte/manque,
26 plans et leurs reçus inchangés, original intact. Fenêtre Strong plein format chaude 9,77 ms p50,
10,95 ms p95 sous bureau actif, pas de comparatif de performance. Reçu [`result-resume-v2.json`](results-v1/result-resume-v2.json)
SHA `ddd85d8f…82462`, réunit par référence le premier reçu d'arrêt mécanique et la validation CPU
phase02 (aucun cold reroll). Les commandes ci-dessous sont archivées, ne pas les relancer pour
obtenir un meilleur score.

## Trois phases futures, une fois exécutables patchés disponibles

Le harnais `qualify.py` accepte `--app`, `--module` et leurs SHA-256 explicites, sans changement produit. Il vérifiera les identités de nouveau, puis copiera exclusivement dans `/dev/shm/kirari-builder-receipts-reader-v1` (cap initial 512 Mio, au moins 2 Gio libres avant), les exécutables patchés, les 26 plans/reçus, les modèles dérivés, le cache shaders et les réglages. Les autres actifs publics authentifiés sont liés en lecture seule ; le profil cache/settings du lecteur ne pointe jamais vers l'original. L'unique champ de réglage changé est `install_dir` vers le profil privé. XDG/TMP privés, pas d'installation système. Le timing cache est **volontairement omis du clone** (original intact) pour garantir une seule tentative constructeur conf, sans retry automatique du cache. Il ne s'agit pas d'un comparatif de latence de construction. Les deux verrous habituels sont acquis avant toute requête GPU, identifiant RTX vérifié, aucune concurrence kirari/trtexec/nvcc acceptée.

1. **Cache seul, constructeur physiquement absent** : le suspect est bien présent. Vérifier le refus `FieldMissing` du rôle conf spécifiquement, les quatre autres rôles Strong en cache, le repli TFix explicite (lecture peut finir exit0), aucune reconstruction, aucun SHA fabriqué, tous les 26 plans/sidecars strictement inchangés.
2. **Reconstruction unique conf** : créer uniquement dans le profil privé un lien vers le constructeur officiel authentifié. Même vidéo, même PTS 220 s, mêmes 6 s, SPAN Balanced natif, RIFE 4.25 ×2, SDR, Strong full. Exiger rôle conf seul, aucun retry, pas de repli. Valider le journal complet (`RUNNING` et `PASSED` uniques, b63/TRT11.5, même argv, fin code0, source ONNX exacte), Inspector JSON `Layers` et I/O non vides, sidecar SHA cohérent et 25 autres plans/sidecars inchangés. Si la construction nouvelle est déterministe et résultat SHA identique au suspect, ce n'est pas un échec : les journaux et la construction attestée distinguent un vrai nouveau reçu d'une auto-attestation. Vérifier vraie route Strong full et encodeur/fenêtre exécutés, sortie/presentation PTS, aucun chrono comparatif. Au premier refus/timeout/rôle étranger, arrêter et conserver toutes les traces ; pas de reroll.
3. **Cache seul exact** : enlever le lien privé constructeur, aucune autre modification. Même route, aucun builder, mêmes 26 SHA et trois sidecars par plan. Vérifier que le profil original est toujours conforme au prévol.

Commande CPU déjà effectuée :

```sh
D=reports/nvidia-stack-upgrade-20261130/builder-receipts-hardening/qualification-reader
python -B "$D/qualify.py" --prepare
```

Commande future seulement après réservation explicite RTX et autorisation propriétaire, avec les chemins et SHA réels du relink CPU :

```sh
python -B "$D/qualify.py" --execute-local-authorized \
  --app /chemin/vers/kirari --app-sha SHA_APP \
  --module /chemin/vers/kirari_backend_tensorrt.so --module-sha SHA_MODULE \
  --out "$D/results-v1"
```

Bornes : 90 s cache seul, 240 s reconstruction conf (le témoin échoué prenait ~70 s par essai), surveillance des refus et des constructions étrangères, arrêt du groupe lecteur en cas d'anomalie. Le script refuse écrasement de résultat ou scratch existant, enregistre les commandes, codes de retour, journaux, reports et sidecars nouvellement créés. Une permission ou un verrou refusé arrête l'expérience. La validation du patch CPU appartient à l'autre harnais; ce banc ne la remplace pas et ne valide pas Windows ni un autre GPU.

## Résultat v1 et correction de validation CPU, sans nouvelle construction

Les phases 01 et 02 ont été exécutées une seule fois dans leur créneau. La phase01 est verte : rôle conf seul `FieldMissing`, lecture sans TFix, les 26 plans et reçus inchangés, aucun SHA auto-attesté. La phase02, constructeur officiel 11.5 b63, construit seulement conf en 73,4 s (une tentative), puis termine la lecture Strong full exit0 : 271 fraîches/270 confirmées, zéro perte/manque, 153 passes/5 bords/159 encodages. Conf **reconstruit bit-identique** au suspect `d202b103…`, mais avec un nouveau sidecar de 93 octets, un journal complet 13 735 octets et un Inspector valide de 8 507 octets (6 couches, 2 I/O). Les 25 autres plans et sidecars sont exactement inchangés.

Le premier harnais a produit `results-v1/result.json` arrêté sur `builder inattendu` (SHA `c8117fb7c847956aae8560e667a421e8e949769f326e7db26477c2c7834c0be4`, conservé). Cause du **validateur**, non du builder : `finally` avait correctement retiré le lien `bin/trtexec` privé avant `build_record()`, qui tentait ensuite de résoudre et hacher ce lien désormais absent. La correction n'a recréé ni lien, ni cache, ni plan, ni calcul GPU : vérifier le chemin lexical exact journalisé dans les deux marqueurs RUNNING/PASSED, l'état `builder_present` de la commande phase02, la procédure de création exacte du lien et la cible officielle existante SHA `af9ed937…`. Le CPU a revalidé l'original et le clone, les deux binaires, tous les reçus et la présentation. Les trois nouveaux reçus ont été archivés `conf-new.{sha256,build.log,layers.json}` ; `phase02-validation-v2.json` SHA `8289ccfe93a9a75c7ee935165556e22619f4c2cdfe9f887956799d4f75cb5a33` porte la décision, l'identité des 26 plans et les preuves des deux phases. Exit0 de cette validation CPU, aucun reroll du froid.

Reprise **uniquement phase03** après autorisation et nouveau créneau RTX exclusif :

```sh
D=reports/nvidia-stack-upgrade-20261130/builder-receipts-hardening/qualification-reader
python -B "$D/qualify.py" --resume-only-warm --out "$D/results-v1"
```

Le mode exige l'arrêt v1 exact, le nouveau reçu CPU, l'absence physique du constructeur et les 26 identités actuelles, réauthentifie les binaires et le GPU/pilote, puis lance une seule lecture cache-only. Il n'appelle ni clone ni code de construction froide. `result-resume-v2.json` sera distinct du résultat original et préservera tout état négatif. Une autre erreur arrête sans relance.
