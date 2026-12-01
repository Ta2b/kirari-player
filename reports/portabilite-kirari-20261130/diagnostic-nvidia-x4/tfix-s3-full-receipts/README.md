# TemporalFix Strong pleine taille — contrôle des reçus et des liaisons

Le RC11 public a réellement lu Strong pleine taille en 1080p. Le rôle `conf` a produit un plan de 146 132 octets après une reprise constructeur, avec un journal tronqué à 24 576 octets, un Inspector vide et aucun reçu SHA. Le code de cette version l'a chargé et l'audit l'a refusé avant la reprise cache seul. Les données disponibles ne donnent pas l'erreur E/S précise survenue pendant la construction.

Le candidat privé `builder-receipts-hardening` avait déjà passé l'essai minimal sur RTX 4070 Ti. Le cache seul a refusé le plan `conf` sans reçu. Avec le constructeur officiel TensorRT 11.5.0.63, le lecteur a reconstruit uniquement `conf` en 73,4 s, à octets moteur identiques. Le journal complet de 13 735 octets, le reçu SHA de 93 octets et l'Inspector de 8 507 octets ont cette fois été publiés. Après retrait du constructeur, la reprise cache seul a confirmé 270 des 271 images fraîches, zéro manque/perte, 153 fenêtres, 5 bords et 159 encodages. Les 26 plans et reçus sont restés intacts. Le relink privé et le RC11 public conservent leurs identités distinctes. [Qualification matérielle existante](../../../../reports/nvidia-stack-upgrade-20261130/builder-receipts-hardening/README.md)

## Contrôle CPU supplémentaire

Les deux manifestes et les cinq ONNX ont été authentifiés. Une inférence de formes ONNX avec propagation des constantes a retrouvé les sorties attendues, y compris le `Resize` de l'encodeur dont la sortie est dépourvue de forme dans le fichier brut. Les cinq Inspector donnent les mêmes noms, dimensions et types de tenseurs. Toutes les E/S sont FP16 `kLINEAR` sur appareil, avec une seule forme d'entrée par moteur. Les trois reçus de chaque rôle et les lignes `RUNNING`/`PASSED` b63 concordent avec les preuves de construction.

| Rôle | Entrée NCHW | Sortie NCHW |
|---|---|---|
| Encodeur | 1×3×1080×1920 | 1×4×1080×1920 |
| Bloc 0 | 6×15×135×240 | 6×11×34×60 |
| Bloc 1 | 6×26×270×480 | 6×11×68×120 |
| Bloc 2 | 6×26×540×960 | 6×11×135×240 |
| Confiance | 6×25×540×960 | 6×1×540×960 |

```bash
job=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/tfix-s3-full-receipts
/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python -B "$job/check.py"
```

Cette relecture n'a chargé aucun plan ni moteur GPU. Elle rapporte les SHA des plans indiqués par les reçus historiques. Le profil RAM initial et celui du candidat ne sont plus présents. Les deux binaires durcis restent authentifiables. [Résultat CPU](../../../../build/chantier-nvidia/upgrade-11.5-20261130/tfix-s3-full-receipts-cpu-v1/result.json)

## Preuve matérielle suivante

La recette minimale historique était SDR et RIFE ×2, sur le pilote 620.70.06. Pour le prochain candidat de livraison, le passage utile est Strong plein format avec SPAN Balanced, RIFE 4.25 ×4 et grade HDR actif sur la configuration utilisateur. Le contrôle doit affirmer le calcul plein format, les reçus 11.5 stricts, la lecture chaude sans constructeur et la cadence visible. Les reçus conservés seuls ne permettent pas de semer les 25 plans d'un nouveau froid partiel. Il faut retrouver et authentifier les plans ou qualifier les cinq rôles depuis un cache S3 pleine taille neuf avec le constructeur durci.

Le prévol a isolé les onze plans témoins et leurs reçus, les binaires durcis, le runtime officiel et une copie du profil HDR ×4 avec Show FPS actif. Les cinq rôles S3 pleine taille sont absents de ce clone. Les cinq constructions attendues sont l'encodeur, les trois blocs de fenêtre et la confiance. Le cache de l'utilisateur sert uniquement à relire les empreintes des ONNX dérivés pour authentifier les contrats. Le lecteur reçoit des répertoires privés pour son profil, ses données, ses caches et ses fichiers temporaires.

Les deux lectures de six secondes emploient la même grille vidéo à 23,976 i/s, les mêmes modèles et le même grade avant warp. Le constructeur officiel est disponible pendant le froid. Après son retrait, la reprise cache seul doit retrouver les seize plans et les trois reçus de chacun à l'identique. La première lecture refusée arrête la séquence. Le reçu sépare latence, couverture de la grille PTS, retours de présentation et pertes.

Le profil préparé occupe environ 154 Mio. Les réserves au moment du lancement sont 2 Gio sur le disque et 4 Gio de VRAM libre sous les deux verrous GPU. Dans les preuves historiques, le lecteur signale 1644 Mio et le constructeur culmine à 695 Mio dans le compteur des allocateurs TensorRT. Ce sont deux relevés distincts. Le passage public des cinq rôles avait pris 225,8 s, avec reprise de la confiance. Prévoir trois à cinq minutes pour le froid actuel, avec un plafond de 420 s, puis au plus 90 s pour le chaud.

```bash
job=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/tfix-s3-full-receipts
python_kirari=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
"$python_kirari" -B "$job/run_hdr.py" --prepare
# Après coordination des essais RTX, depuis le prévol préparé.
"$python_kirari" -B "$job/run_hdr.py" --local-authorized
```

Le prévol `--prepare` doit créer un nouveau dossier. Pour reprendre après un essai refusé, choisir un autre dossier avec `--out` sous `build/chantier-nvidia/upgrade-11.5-20261130`. La recette complète HDR ×4 reste à mesurer sur le pilote 620.73.04. [Prévol CPU](../../../../build/chantier-nvidia/upgrade-11.5-20261130/tfix-s3-full-hdr-x4-durci-v1/preflight.json)

## Candidat issu de origin/main

Le prévol précédent prépare le binôme du RC11 durci. Le nouveau candidat dérive de `6a7fe551`, avec le patch de durcissement des reçus et la mise à jour TensorRT 11.5 superposés dans une archive distincte. Il possède son propre prévol et son propre reçu.

Le reçu JSON de compilation doit donner `source_revision`, `patch_sha256`, `stack_patch_sha256`, `cmake_cache_sha256`, `compile_commands_sha256`, `versions_sha256`, `app_sha256` et `module_sha256`. Le lanceur retrouve les deux binaires dans le même `build-release`. Il vérifie le constructeur officiel b63, les en-têtes et les options de compilation réelles, puis contrôle la résolution des dépendances après copie dans le stage.

```bash
"$python_kirari" -B "$job/run_hdr.py" --prepare \
  --candidate-receipt "$kirari_candidate_receipt" --candidate-receipt-sha256 "$kirari_candidate_sha"
# Après coordination des essais RTX, depuis le prévol du nouveau candidat.
"$python_kirari" -B "$job/run_hdr.py" --local-authorized \
  --candidate-receipt "$kirari_candidate_receipt" --candidate-receipt-sha256 "$kirari_candidate_sha"
```

Le même reçu épinglé est exigé aux deux étapes. Un échange de lecteur ou de module, le mode de construction sans `RAW_VENDOR`, ou un prévol associé à un autre binôme échoue avant l'accès GPU. Le résultat final consigne les SHA des deux binaires. [Contrôle CPU du verrouillage d'identité](../../../../build/chantier-nvidia/upgrade-11.5-20261130/tfix-s3-full-hdr-x4-main-candidate-identity-test-v1.json)
