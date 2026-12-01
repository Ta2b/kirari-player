# RC11 public — couvertures TemporalFix Normal/Strong demi-1080p

Le Light/S1 du paquet public RC11 a déjà ses preuves. Ce banc complémentaire n'ajoute aucune recette
produit, aucun modèle externe ni plan préconstruit de S2/S3. Il utilise les actifs officiels 11.5.0.63
et le même profil du paquet RC11 public authentifié que `run_rc11_public_motion1080.py`.

Script `run_rc11_public_tfix_levels1080.py` SHA
`325cfa4bf237307bc966a119c29ba69287404c7cfee44bd510cd3a4554cae136`.
Prévol CPU effectif `build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-tfix-levels1080-v1`,
`tfix-contract.json` SHA `47a84af0c86d9f70d62424c338bfc46f133fc89f96eaa8cd7b0b683fbfc6a076`.
11 plans historiques RIFE425 (six) + S1 (cinq), 44 021 180 octets, chaque sidecar taille/SHA vérifié.
Le prévol ne copie pas de profil. Une seule copie privée des onze plans, modèles statiques et shaders
pour les deux niveaux successifs ; aucun plan S2/S3 importé.

## Résultat matériel exact (30/11, 09:27)

Le harnais a terminé exit 0, quatre passages obtenus sans relance. Les dix plans locaux sont tous
attribués aux cinq rôles attendus de chaque preset, dérivation ONNX SHA exacte, reçus constructeur
officiel 110500/b63 et Inspector complets, deux reformats par plan (10/9/13/14/5 couches par rôle).
Les onze plans témoins et tous les plans précédemment construits demeurent identiques : 11→16→16→21→21.

| Mode, phase | Fraîches / confirmées | Manques / pertes | Encodeur p50/p95 ms | Fenêtre p50/p95 ms | Passes / bords / encodages |
|---|---:|---:|---:|---:|---:|
| Normal froid | 270 / 269 | 1 / 1 | .125 / .151 | 2.292 / 3.177 | 153 / 5 / 159 |
| Normal chaud | 271 / 270 | 0 / 0 | .125 / .154 | 2.294 / 3.186 | 157 / 6 / 163 |
| Strong froid | 271 / 270 | 0 / 0 | .126 / .215 | 2.325 / 3.072 | 154 / 5 / 160 |
| Strong chaud | 271 / 269 | 0 / 0 | .125 / .148 | 2.527 / 3.068 | 157 / 6 / 163 |

Les quatre compteurs graphes CUDA rapportent quatre captures et 148/152/149/152 rejeux, zéro refus
de capture/réexécution et zéro direct faute de place. Fenêtres et entrées réellement traitées.
Normal : ~102 s entre première construction et chargement ; Strong : ~17,6 s dans le même profil
ensuite, sans plan S3 préexistant. Ne pas interpréter l'écart comme un avantage intrinsèque : état
du timing cache, poids et ordre différents. Les deux reprises cache seul réussissent après la première
construction, aucune construction à chaud. Reçus `normal-*`, `strong-*` et leurs dix Inspector/sidecars
dans [le dossier du banc](../../build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-tfix-levels1080-v1/).
Les trois préréglages Light/Normal/Strong demi-taille ont maintenant un témoin fonctionnel réel sur
Ada/Linux public RC11 ; aucune comparaison artistique, pleine taille ou qualification matérielle d'un autre OS.

**Strong pleine taille 09:38 — lecture réussie, qualification de publication refusée.** L'exécution
publique froide avec cinq nouveaux plans (21→26) est sortie naturellement exit0, 271/270 images
fraîches/confirmées, aucune perte ni manque, PTS média 219,970→225,976 s,
153 passes/5 bords/159 encodages, 3 captures/150 rejeux et aucun refus. Encodeur p50/p95 .43/.48ms,
fenêtre 9,54/10,78ms (diagnostic sous bureau actif). Mais le constructeur du rôle conf 960×540 a
produit deux journaux incomplets, déclenchant une reprise automatique sans timing cache ; le dernier
plan `aji-v3-2e0353e7…engine` (146132 octets, SHA `d202b103a29716ae099a29e61ef77f0c9e99ddc7f51626a6829eaca23495e8d3`)
a été chargé avec `.build.log` tronqué à 24576 octets, `.layers.json` de 0 octet et `.sha256` absent.
Le harnais s'est donc arrêté exit1 avant chaud. Ni reçu fabriqué, ni nouvelle construction, ni
réutilisation de ce plan. Espace libre après coup ~4,8GiB tmpfs et ~1,9GiB disque ; cause E/S exacte
non observée au moment de l'échec. [Reçus froid](../../build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-tfix-full1080-v1/).
Le comportement de RC11 ordinaire est volontairement tolérant envers les reçus historiques ; ici il
rend un nouveau plan local non qualifiable. Correction privée ciblée en préparation pour le namespace
constructeur officiel moderne, sans changement produit ni promotion de Strong plein format.

Conservation indépendante du journal tronqué (`f6ce2088d730cce7e118206a04a0b936bbb612f36ba40f2005f2caebf32c873`,
dernière ligne coupée au milieu) et rapport vide sous `failure-artifacts/observed-conf.*` du dossier du banc.
Les compteurs cgroup hôte lus ultérieurement n'indiquent ni OOM ni limite mémoire/swap configurée ; le
tmpfs garde ~4,7 Gio libres après l'essai, `ulimit -f` est illimité. Ces observations a posteriori n'établissent
pas l'errno des deux écritures pendant la construction. Aucune création de `.sha256` dans le cache suspect.

Contrôle de reprise CPU : les 21 plans du contrat et les quatre autres plans du Strong plein format
dont le harnais avait archivé les reçus correspondent tous à la fois au SHA de leurs octets et au
SHA du sidecar encore présent (25/25). Inventaire total 26, une seule exception identifiée `2e0353e7…`.
Le correctif ne justifie donc pas une reconstruction des quatre plans déjà conformes. La prochaine
qualification éventuelle devra cloner un profil privé, montrer le refus du plan non attesté en cache
seul (aucune auto-attestation), puis ne reconstruire que le rôle conf avec le constructeur officiel et
vérifier la reprise exacte ; pas de nouvelle tentative sur le profil original ni de reçu fabriqué.

**Complément 10:02, candidat privé durci :** les trois portes de cette qualification ont maintenant
passé. Refus cache seul du plan conf sans SHA, reconstruction unique conf en 73,4 s (octets
bit-identiques mais journal/Inspector et SHA véritables), puis cache seul 271/270 fraîches/confirmées,
0 manque/perte, fenêtre 9,77ms p50, 26 plans/reçus inchangés, original intact. Le paquet public RC11
n'est pas modifié. [Patch, relink et reçus](builder-receipts-hardening/README.md).

| Identité | SHA256 |
|---|---|
| Module TensorRT public exact | `ee5e29eed0c78935472e545ee270247c9a856b1e81f2a8f7bd85d435c288672e` |
| Constructeur officiel local 11.5.0.63 | `af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85` |
| Source SNK | `ddc246d71ef9b54dddce34414fd92d06797f930137bef7064bbb949bc4f2ec38` |
| RIFE 4.25 | `de0fb71ae50fe082eb3903fd5cf752063dea5e9fd61e8bbf3c4577e11b877c9c` |
| SPAN Balanced | `b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c` |
| TemporalFix Normal/S2 | `9d6c7f6f3d63ebe5b4db0d715f9760c949d7dc1fe8142fce48ccfedcca62a477` |
| TemporalFix Strong/S3 | `671aa090c89fa048dd3051551fe34f081291a902713831afedafa17fb7dda333` |

Les deux manifestes et les cinq pièces ONNX de chaque niveau sont comparés aux dérivés stock
authentifiés de l'ancien banc CPU portable (`tfix_portable_import.manifests`). Pour chaque froid,
le journal `[prepare]` doit identifier précisément les cinq formes (encode 960×540, bloc0 120×68,
bloc1 240×135, bloc2 et conf 480×270) et les cinq nouveaux noms `.engine`. Vérification de taille,
SHA, sidecar, argv du constructeur officiel b63 et de son `--onnx` exact ; Engine Inspector
détaillé conservé pour chaque plan. Les cinq plans du même niveau doivent rester exacts à chaud,
aucun nouveau plan ni construction sous `--trt-cache-only`, et aucun des onze anciens modifié.

Recette identique aux témoins : véritable lecture du SNK en PTS220, 1080p×2 pendant 6s, RIFE425
fusionné, SPAN Balanced FP16 natif, HDR/grade OFF, aucun flux de scène. Vérifications des logs
normal/strong et réseau demi-taille effectif, du runtime NVIDIA exact, des profils encodeur/fenêtre,
des compteurs de passes/encodes, des graphes CUDA et des présentations Wayland (≥90% des fraîches
confirmées via `presentation_evidence`, règle existante). Pas d'interprétation de débit stable sous
bureau actif, pas de retrait de garde si un passage refuse. Froid plafonné 480s, chaud 90s ; stop
du seul groupe lecteur lancé si route Vulkan ou refus TemporalFix, pas de reroll.

Prévol déjà passé :

```sh
python -B reports/nvidia-stack-upgrade-20261130/run_rc11_public_tfix_levels1080.py --prepare-only \
  --out "$PWD/build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-tfix-levels1080-v1"
```

Exécution GPU réservée au parent (ne pas lancer en concurrence) :

```sh
python -B reports/nvidia-stack-upgrade-20261130/run_rc11_public_tfix_levels1080.py --local-authorized \
  --out "$PWD/build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-tfix-levels1080-v1"
```

`--case normal` ou `--case strong` permettent la même campagne en deux créneaux. `--resume-warm`
permet de reprendre uniquement un froid déjà **admis** sans recréer ses plans, avec `--case` unique.
Toute exécution partielle/rouge est conservée et refuse le reroll.

Relecture CPU du premier S2 en cours par le parent : les deux manifestes et cinq pièces dérivés
sont déjà SHA-identiques aux références indépendantes. Trois premiers plans avaient constructeur
officiel et source `--onnx` exacts, Inspector non vide, reçus taille/SHA valides. Le test de parser
CPU accepte les cinq rôles S2/S3 et refuse doublon, mauvaise forme et construction étrangère.
Ce constat intermédiaire n'est pas la validation du froid ni du cache chaud ; leurs reçus
`normal-cold.result.json`, `normal-warm.result.json`, `strong-cold.result.json`, `strong-warm.result.json`
seront établis uniquement par le banc parent à ses étapes terminales.

## Dernier delta : Strong pleine taille 1080p

Les quatre passages demi sont terminés et admis. Le script distinct
`run_rc11_public_tfix_full1080.py` (SHA-256 `1522bad6841f1fb91332a2057a763c5f9260eaad25de7255c31c5eb10b129924`)
réutilise le profil RAM privé désormais à 21 plans authentifiés, sans copier de plans du profil utilisateur.
Seul `temporal_fix_full` change : Strong, RIFE 4.25, SPAN Balanced, grade OFF, même lecture ×2, PTS220, 6s.

Prévol CPU passé avant réservation RTX : référence source S3 SHA-256
`671aa090c89fa048dd3051551fe34f081291a902713831afedafa17fb7dda333`, deux manifestes indépendants
`half 0`, cinq pièces dérivées authentifiées en lecture seule, vérification des entrées F16 par
`kirari_onnx_info --no-passes`. Les formes réelles NCHW sont :

| Rôle | Entrée |
|---|---|
| encode | 1×3×1080×1920 |
| bloc0 | 6×15×135×240 |
| bloc1 | 6×26×270×480 |
| bloc2 | 6×26×540×960 |
| conf | 6×25×540×960 |

Le reçu `build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-tfix-full1080-v1/full-contract.json`
conserve toutes les empreintes, tailles et les 21 reçus initiaux. Les pièces full sont absentes du
profil avant le banc, et devront être dérivées à nouveau localement. Froid borné 480s : 21→26 plans,
construction officielle 11.5 b63, preuve du vecteur `--onnx`, Inspector non vide, correspondance
des pièces locales à la référence indépendante ; chaud borné 90s, `--trt-cache-only`, 26 plans inchangés.
Les contrôles de la chaîne, des compteurs/cache, PTS et feedback écran sont conservés.

Exécution réservée au parent :

```sh
python -B reports/nvidia-stack-upgrade-20261130/run_rc11_public_tfix_full1080.py --local-authorized \
  --out "$PWD/build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-tfix-full1080-v1"
```

Le CPU prévol ne constitue pas une qualification GPU full ; les deux reçus terminaux restent nécessaires.
