# Qualification SPAN FP8 — blocage du lot Linux SM89 b4549681

## Faits mesurés avant modification (RED)

Le CTest du commit `b4549681` échoue à `span_derive_test.cpp:164`, `CHECK(verdict.passed)`, après 247,77 s. Le résultat est archivé dans `build/chantier-nvidia/qualification-b4549681-linux-sm89/ctest.log`. 771/772 assertions passées ; le contrôle échelles /4 et le banc de débit ne sont pas en échec.

L'appelant donne six PPM dans l'ordre `a,b,Nia,c,d,e`. Le code historique découpe 12 images de 1920×1088 et met les indices 2, 5, 8, 11 en validation. Les deux images Nia et deux images e sont donc toutes les quatre hors calibration :

| Validation (index, image, origine x,y) | PSNR dB | SSIM | p99,9 codes /255 | sombre codes /255 |
|---|---:|---:|---:|---:|
| 2, Nia, 640,352 | 45,7215 | 0,996710 | 14,9414 | 8,77808 |
| 5, e, 320,176 | 53,1777 | 0,997608 | 3,45520 | 3,50189 |
| 8, Nia, 0,352 | 45,5319 | 0,996921 | 15,0659 | 10,1788 |
| 11, e, 640,352 | 53,7102 | 0,997733 | 3,14392 | 2,70813 |

PSNR moyen 49,5353, pire 45,5319 ; SSIM pire 0,99671. Les seuils de `gpu/span_fp8/derive.h` (42 dB moyen, 38 dB pire, 0,985 SSIM, 10/255 p99,9, 4,5/255 sombre) décident uniquement sur validation réelle. À eux seuls, les deux centiles dépassés font le verdict négatif. Le cas synthétique dur à 21,2424 dB / 0,775305 SSIM / 78,1311 codes est un diagnostic distinct depuis `618639b8`, pas une cause mécanique du refus (`judge_hardened`).

Le contrôle /4 descend à 42,4994 dB moyen et reste refusé. Le paquet brut, chargé par le banc de recherche historique malgré ce refus, a mesuré 9,65208 ms contre 15,6417 ms FP16 (-38,29 %) ; ce chiffre ne qualifie en rien le FP8 sur ce corpus. Le backend mesure par rapport à sa référence CUTLASS FP16 ; aucune nouvelle parité FP32 indépendante n'est démontrée ici.

Dans le même lot, `kirari_app_tests span_prepare` (vrai clip) est passé en 22,60 s et `span_prepare_reject` (Nia seule) est passé en 19,65 s. Ce dernier exige refus, package absent, reçu contenant seulement une taille refusée, aucun choix disponible à la relecture.

## Périmètre stable

Le commit `c028ac7d` a réservé le SPAN quantifié à la qualification explicite ; il n'est plus choisi en lecture ni en export (documentation `docs/span-fp8-cutlass.md`). `chain_setup.cpp:465` ramène Performance à Balanced, et refuse un `.span8` direct hors les quatre options de recherche explicites. `tests/unit/app/settings_test.cpp` et `options_test.cpp` vérifient ces protections. Les garde-fous et le refus applicatif `span_derive.cpp:147-151, 265-312` restent intacts.

Le test backend historique a été créé en `24bdc739`, enrichi par `519c296f` ; sa dernière modification était un renommage. Il mélange une attente historique de réussite, un corpus désormais volontairement négatif et un microbanc de recherche. Il n'est pas une preuve que le produit stable utilise le mauvais réseau. Corriger cette ambiguïté est légitime, sans déplacer les garde-fous.

## Contrats du patch test-only

- `[.span_derive]` exige un corpus positif préqualifié, fourni soit par l'ancien `KIRARI_SPAN_DERIVE_IMAGES`, soit par le `KIRARI_SPAN_DERIVE_VIDEO` positif : exactement `media::extract_stills`, les paramètres sans réduction de la préparation applicative et le split 8/4. Il exige toute la porte, y compris `judge_peaks` (omis anciennement), et conserve le chargement du candidat et le gain minimum de 25 % contre TensorRT FP16.
- `[.span_derive_reject]` exige un corpus **distinct** `KIRARI_SPAN_DERIVE_REJECT_IMAGES` : non seulement refus, mais scores globaux verts et les deux centiles réels rouges ; la métrique seule doit refuser même avant `judge_peaks`. Ne lance pas le banc comparatif et n'écrit/charge pas de paquet. Charger un paquet brut directement en backend ne teste pas l'admissibilité de la lecture ; seul le niveau applicatif connaît le reçu et exige son rejet. Le backend demeure capable de charger le paquet brut dans le banc explicitement demandé.
- Les deux gardent la vérification portée par les échelles /4 : refus par la porte qualité seule puis avec les peaks et baisse PSNR. Vérification des nombres de scores de validation et synthétiques ajoutée. Aucune garde ni aucun seuil changé. Le code applicatif et les tests de préparation positif/négatif ne sont pas modifiés.
- Les deux tests sont enregistrés séparément sous le label CTest `nvidia`. Les fixtures sont explicites dans le cache. Pour qualifier la release, aucun de ces quatre tests ciblés ne doit se sauter.

## Fixtures figées de la campagne

Modèle `2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx`, SHA-256 `b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c`.

Positif : `/home/ta2b/ajp-work/rendus-pause/clip-960.mkv`, réellement 1920×1080, SHA-256 `898a797dc499335603ae31392c10f6ebe69b03b1078b2c4ec4e238115e7955dc`. Le reçu contemporain `/tmp/kirari-rife-verdict-v3.9Xrwaa/derived/*.toml` indique `passed=true`, taille 1920×1080, calibration 8/validation 4, corpus SHA-256 `b3fa28c4ea5a9a484b512b0bdfbd64b5d95d0eea6766e2267d77d6d3bb939efd`, PSNR 50,6269 dB / pire 49,1504, SSIM 0,9965, p99,9=0,031738 (8,093 codes), sombre=0,009766 (2,490 codes), 0 tenseurs écrêtés, variante acc16 choisie (donc f32 aussi passée selon `keep_acc16`), temps f32 10,0625 ms. Le nouveau test journalise le hash de calibration et doit reproduire exactement ce hash (sinon enquêter). Le débit du nouveau test, la validation /4 et le succès de sa porte sont à confirmer sur le GPU.

Négatif, dans cet ordre exact :

| Chemin | SHA-256 |
|---|---|
| `/tmp/kirari-stable-release-fixtures/span-diverse/a.ppm` | `9b5c511c34261e678330167b38834124afbb8227535fb2ffe7c0f0f32cf803a6` |
| `/tmp/kirari-stable-release-fixtures/span-diverse/b.ppm` | `635a60dcdfec45bdafab2a16cea187a27803ea99164254972e295c30f4f04d60` |
| `/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/source-endpoints-20261128/off-001.ppm` | `42ec72e3c8d06d7fc57fbaf55d3990a72825673d7c48cecc741de031bfbfb98d` |
| `/tmp/kirari-stable-release-fixtures/span-diverse/c.ppm` | `f03b5c511098d7cf9233595371a7b7a49d05d8e026bb53dd16d1f0540a9c0511` |
| `/tmp/kirari-stable-release-fixtures/span-diverse/d.ppm` | `3952f2a82723284d88be1c9b71c557e198511d4e75a7d0478a98554b0d81f578` |
| `/tmp/kirari-stable-release-fixtures/span-diverse/e.ppm` | `418015ad305ace19ee053240a49d987b214f704384463c1490b022211d7cb084` |

## RED/GREEN reproductible

RED est le CTest matériel ci-dessus avec le mélange passé comme corpus positif. Son message d'échec et ses scores sont archivés. Le patch est isolé sous `/tmp`, sans édition du produit ; `git apply --check --whitespace=error` sur la worktree propre b4549681 et `clang-format-20 --dry-run --Werror` sur le C++ modifié sont verts. Aucun test GPU ni compilation du patch n'a été exécuté par l'auteur du diagnostic.

GREEN : appliquer ce patch test-only dans le scratch source, puis reconfigurer le build existant avec les fixtures séparées (l'ancien cache modèle et vidéo sont conservés) :

```bash
cmake -S /tmp/kirari-rife-verdict-v3.9Xrwaa/src -B /tmp/kirari-rife-verdict-v3.9Xrwaa/build \
  -DKIRARI_SPAN_DERIVE_IMAGES:STRING= \
  -DKIRARI_SPAN_DERIVE_VIDEO:FILEPATH=/home/ta2b/ajp-work/rendus-pause/clip-960.mkv \
  -DKIRARI_SPAN_DERIVE_REJECT_IMAGES:STRING='/tmp/kirari-stable-release-fixtures/span-diverse/a.ppm,/tmp/kirari-stable-release-fixtures/span-diverse/b.ppm,/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/source-endpoints-20261128/off-001.ppm,/tmp/kirari-stable-release-fixtures/span-diverse/c.ppm,/tmp/kirari-stable-release-fixtures/span-diverse/d.ppm,/tmp/kirari-stable-release-fixtures/span-diverse/e.ppm'
cmake --build /tmp/kirari-rife-verdict-v3.9Xrwaa/build --target kirari_backend_tensorrt_tests -j2
ctest --test-dir /tmp/kirari-rife-verdict-v3.9Xrwaa/build \
  -R '^nvidia: kirari_(backend_tensorrt_tests span_derive(_reject)?|app_tests span_prepare(_reject)?)$' \
  --output-on-failure -V
```

Vérifier que quatre tests ont réellement passé (aucun SKIP), que le positif reproduit taille et hash du reçu, que le négatif reproduit la défaillance des centiles et que le positif satisfait toujours le seuil de débit. Ne pas réutiliser l'attestation matérielle de b4549681 échouée pour une nouvelle révision ; le lot final doit être qualifié sur son commit exact.

## Décision et alternative

Ne pas réhabiliter le FP8 stable : le mélange démontre un défaut réel de fidélité locale, confirmé malgré une moyenne favorable. Réparer la quantification serait une recherche séparée, avec l'alternative crédible d'une précision mixte ou d'un modèle quantifié différemment, une référence FP32 indépendante, des scènes sombres, des mesures visuelles et une validation par GPU. Un succès sur ces six PPM ne qualifie pas les vidéos suivantes.

L'objection forte à la séparation est qu'un test positif jadis unique pourrait devenir vert en déclarant ses échecs négatifs. C'est pourquoi les deux groupes restent obligatoires dans le lot de référence, le positif reproduit un corpus déjà attesté, le négatif exige la cause *spécifique* et l'application vérifie absence de paquet. Permuter les fixtures doit faire échouer au moins un groupe ; une implémentation qui ignore les centiles échoue au négatif même si `judge_peaks` refuse encore. Le patch n'est pas matériellement vert tant que les deux cas n'ont pas été rejoués.

## Reprise après revue indépendante (29/11)

Le patch revu `reviewed-corpora.patch` ajoute la documentation des fixtures et le contrôle explicite de l'écrêtage du témoin `/4`. Le patch documentaire séparé `reports/nvidia-prebuilt-doc-b4549681-20261129.patch` est également appliqué au scratch. Aucun fichier produit ne diffère de b4549681, uniquement ces deux sources de test et deux documents. Les premiers tests de compilation du patch original étaient verts ; la retouche finale reste à reconstruire. Vérifications `git apply --check`, inverse, format clang-format20 et syntaxe du script : vertes.

La commande reproductible **à ne lancer qu'après le feu vert de l'utilisateur pour le GPU local** est :

```sh
bash reports/span-fp8-qualification-corpora-20261129/run-targeted.sh --local-authorized \
  /home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/qualification-span-corpora-strict-20261129
```

Elle vérifie les huit SHA de `fixtures.sha256`, le SHA de base, le contenu exact du scratch, les deux verrous, le garde de lecture, reconfigure les tests stricts, construit la cible et exige quatre cas JUnit réellement exécutés, sans échec ni saut, et le SHA de calibration positif. Ce n'est pas un rapport matériel complet du futur commit : cela clôt uniquement la décision ciblée et permet ensuite la qualification exacte et la CI complète.

## GREEN matériel ciblé — 29/11, 22:14

`run-targeted.sh` session 18433 a terminé exit 0 : 4/4 tests stricts, aucun saut, JUnit `build/chantier-nvidia/qualification-span-corpora-strict-20261129/targeted.xml`, calibration positive SHA exact `b3fa28c4…`, huit fixtures SHA vérifiées. Compile ciblée finale réussie. Le produit et ses seuils restent inchangés.

| Cas | Verdict / résultats |
|---|---|
| app `span_prepare` | 7 assertions, succès, 22,79 s |
| app `span_prepare_reject` | 25 assertions, succès, 19,53 s |
| backend `span_derive` positif | 763 assertions, succès, 237,66 s (inclut construction TRT) ; 1920×1080, PSNR moy50,6845/pire49,1968, SSIM .99657, p99,9 8,21777/255, sombre 2,45911/255 et 0 écrêtage, tous sous seuils ; /4 refusé, 25 écrêtés ; débit recherche FP8 11,6855 vs TensorRT FP16 18,5983 ms (−37,17 %), seulement ce corpus/format et non produit par défaut |
| backend `span_derive_reject` | 42 assertions, succès, 28,21 s ; PSNR 49,5353/45,5319, SSIM .99671, p99,9 15,0659/255 et sombre 10,1788/255 au-dessus de 10/4,5 ; qualité seule refusée, 22 écrêtés, /4 également refusé (25), aucun chargement/chrono de paquet rejeté |

La première campagne RED reste conservée. La suite complète de régression du scratch et le rapport du futur SHA restent à effectuer avant promotion ; le succès ciblé n'est pas une qualification globale du FP8 ni un rapport de release.

## Régression complète et main (29/11)

Session 71037 terminal exit0 : 17 groupes matériels, 15 exécutés/2 sauts historiques `span_compat`/0 échec ; 2 649 tests ordinaires, 2 643 exécutés/6 sauts/0 échec. `qualification-span-corpora-full-20261129/{hw.xml,ordinary.xml}`. Les contrôles statiques locaux sont verts après reprise de l'environnement Python lizard épinglé (le premier essai avait utilisé python3.14 sans ce module) ; PowerShell et 59 shaders également verts. Le GCC shader local est 16.2, pas celui de CI.

Les hashes SHA-256 du lecteur `8aaf33cb…`, TensorRT `2692e956…` et Vulkan `47829cb4…` sont bit-identiques à b4549681. Les quatre fichiers source exacts testés ont été portés sur le worktree, comparaison scratch complète vide après commit. Commit **eb0e41a2d12220a45054d9055537e9763e2d8e28** directement poussé sur `main` (remote vérifié) ; rapport matériel exact `hardware-report-linux.json` contrôlé exit0 (17 cas, 2 sauts sous plafond20). Pas de tag ni release. Le lot P0 local est clos ; la CI complète/finale et la qualification externe restent ouvertes.
