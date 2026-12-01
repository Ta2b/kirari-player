# Lot 1 — extension locale des plans signés, sans reconstruction

État de l'inventaire CPU du 29/11/2026, sur RTX 4070 Ti Ada SM89 **locale seulement**. Aucun constructeur, lancement matériel, signature ni publication pendant cet audit. Le premier lot signé SPAN Balanced 720p a déjà sa matrice réelle dans `build/chantier-nvidia/lot1-prebuilt-signed-e2e-20261128/`.

## Plans avec preuve portable déjà disponible

Sept octets-plan identifiés et effectivement rehashés contre reçus : un SPAN déjà qualifié et **six plans supplémentaires**, regroupés en deux recettes complètes. Le constructeur archive rapporte `TensorRT v110300 [b99]`, le nom exact `NVIDIA GeForce RTX 4070 Ti`, SM `8.9`, UUID producteur `GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31`. Linux x64 ; le SDK local est TensorRT 11.3.0.99 et la bibliothèque CUDA installée est `libcudart.so.13.5.37` (ce nom/entête n'est pas une mesure nouvelle du runtime en cours). Le SHA du `trtexec` prévu par le module Release est resté `5dc30d83cddf13cf09d1b3093e1912f2edbed77930bf00a78002f5617f7f49f8`. La comparaison **effective** du hash portable à l'import, pas le numéro apparent seul, imposera la classe complète (runtime build, CUDA, modèle/poids externes, profil, formats, build environment et OS).

| Recette / rôle | octets | SHA-256 réel vérifié | préfixe clé portable (complète dans le journal) |
|---|---:|---|---|
| SPAN Balanced 1280×720 → 2560×1440 | 2 330 660 | `0c44237651b8e3a5e38b48676e9fd8e158ed31db8f5f9fc15bfb1a8ccdb627ac` | `603efb9c…` |
| TFix S3 demi, encodeur 960×540 | 114 364 | `980a443dc6801a9c8c8ebc4640f948fbb34ac43cf415fc01bfe367e5a65f989a` | `e022b0d5…` |
| TFix S3 bloc 0, 120×68 | 954 404 | `14191a0fcf60662693a7f32b40e5b6981770ce58e48f4bd99139318142380865` | `03f63713…` |
| TFix S3 bloc 1, 240×135 | 446 820 | `a729d67f02561a0cfb59ad443e65f5473267ba9cc3ff22353453939ae41d13ed` | `640d813d…` |
| TFix S3 bloc 2, 480×270 | 262 468 | `4698f6da56a001b640634fca9a332509d77c36283df256d284a72826e643dee3` | `9922f998…` |
| TFix S3 tête confidence, 480×270 | 233 044 | `882ebcf343a2b3210477f055371fa120caab2af99b7339a0eacc7d01c0c74c13` | `7225de5e…` |
| DistilDRBA v2 lite entier t=.5, 1920×1088 | 64 479 212 | `149dde872f77b3d1b72f0308df2bc5a47fadd0252ba38470b04a62ce18a17bf4` | `1ea86dc4…` |

TFix strong S3 fusionné demi-taille : **5 plans, 2 011 100 octets**, chaîne de source 1920×1080. Journal de production 00:59:44–01:00:23, extrait sans vidéo ni données personnelles conservé dans `reports/nvidia-prebuilt-tfix-s3-producer-20261129.log` ; SHA de l'extrait `4e3cd6429f56d079dd398b6d1961e91cba6e5a2b0e59555ce4deb3c939e95143`, source intégrale `/tmp/kirari-test/kirari.log` SHA `f083b345f92d14e4b5b57db8b6d76a479275c766c2bf9a20bf8f04ecea0f600c` à l'instant de lecture. Cache exact `/home/ta2b/.cache/kirari/engines`. ONNX source du paquet courant SHA `671aa090c89fa048dd3051551fe34f081291a902713831afedafa17fb7dda333`, conforme au préfixe des dérivés. Le cache utilisateur n'a subi aucune écriture.

DRBA entier t2 : `build/chantier-nvidia/lot2-combine-export-20261128/drba-with-t2-plan/trt.log`, SHA `a00a7607a90aecbf43a1ea2bc51b229ac01a8b9d99397e3a585aac72e8aed603`. La construction publiée à 22:16:38 appartient **au cache** `build/chantier-nvidia/nvof-nia7-1265-20261128/profil/.cache/kirari/engines`, plan mtime 22:16:37, `trtexec` réussi à 22:16:37, local `aji-v3-f8f929922dbdd97708b9521fb90c02e1ef209288e5ca4909267763fc0cea75f1.engine`. Le même nom dans `lot2-drba-reprise-20261128/profil/.cache/kirari/engines` est un **autre plan** construit à 18:07, 180 145 340 octets, SHA `ab84382164c46b110c5a0036d3ca7f6175d797fd12ebf3d2f55f9441551dff07`. Reçu local valide mais **pas la construction du journal** : le nouveau `audit` le refuse précisément pour cette raison. Le modèle d'origine `distil_drba_v2_lite.onnx` du paquet courant a SHA `40bda3486348dd1ad33f728eeb669f5178e73051bd64ea10c767e0ab8cd17a50`. Le RIFE 4.22 lite utilisé seulement comme chemin de secours a SHA `8b30b93ef8ab0b3cd1bb8905ad8b911eb887ff4b2900558eb1914d99568e2ca5`.

## Inventaire des caches sans preuve de construction portable

Cache principal : **113** fichiers `aji-v3-*.engine`, 113 reçus SHA/taille et 113 rapports Inspector présents ; lecture des commandes de construction, des tailles et des reçus, **pas** rehash exhaustif des gigaoctets legacy. Les 5 TFix S3 ci-dessus font partie de ces 113. La liste exacte des noms locaux, SHA indiqués par reçus (champ explicitement `receipt_sha256_unverified`), commandes ONNX/optShapes et formats est reproductible en CPU :

```sh
PYTHONDONTWRITEBYTECODE=1 python3 tools/bench/nvidia_prebuilt_e2e.py inventory --cache /home/ta2b/.cache/kirari/engines
```

| Famille | Plans physiques (cache principal) | Formes et variantes réelles utiles |
|---|---:|---|
| TemporalFix | 32 / 234,4 Mio | S1 full 1920×1080 (5), S2 full 1920×1080 (2), full 1280×720 (5), S2 demi 960×540 (5), S3 full 1920×1080 (5), S3 demi 960×540 (10, deux options/cache keys). Le profil `nvof-nia7-1265` comporte en plus S1 demi 5 plans (utilisés en vraie lecture light), sans association portable retrouvée. |
| RIFE | 45 / 1 593 Mio | 4.22 lite fusion 1920×1088 (12, variantes de formats/settings, corps encodeur hybride), 4.25 fusion 1920×1088 (12), 1280×768 (12), 640×384 (6), entiers 4.22 lite 640×384 / 1280×768 et 4.25 1920×1088 (3). |
| DistilDRBA | 15 / 212,3 Mio | fusion 1920×1088 (14, variantes de source/format), entier t2 1280×768 (1), plus le t2 entier 1920×1088 attesté dans un profil distinct. |
| GMFSS Union | 20 / 5 913,8 Mio | 640×384 (4), 1024×640 (2), 1280×768 (4), 1920×1152 (10) : paire et fusion entières, sous-plans flow/IFNet du natif. Forme 1920×1152 est le padding pour le vrai 1080p, IFNet 960×576. |
| SPAN | 1 / 2,2 Mio | Sharp1 Balanced FP16 1920×1080, local `a2857e73…`, reçu `8cd23f98…`. Balanced FP16 1920×1080 `e9d879f9…` dans `lot2-drba-reprise`, reçu `3081191a…`; Balanced 720p du lot 1 déjà attesté. |

Les journaux de lecture `lot2-rife422-hdr-60-120-20261129` confirment le RIFE4.22 lite 1920×1088 : encoder `416d6421…`, B0 `a5369ae3…`, B1 `03871462…`, B2 `98a1341f…`, B3 `60077e7a…`, encoder-body hybride `d1e0a6b4…`. Le RIFE4.25 1920×1088 de `/tmp/kirari-test/kirari.log` reprend `55558997…/24221a43…/9fb3a961…/8b803063…/35ff579f…/2ef123ff…` (encode puis B0–B4). GMFSS entier du banc export local utilise paire `6910bf13…` et fusion `ecc934ab…`; hybride ajoute flow `1206ef13…`, IFNet `bea66ef4…`. Ces chemins ont servi à des bancs réels mais **aucune association portable de leur construction neuve n'a été retrouvée** dans les journaux d'archive examinés. Les plans autonomes TensorRT 11.5 des expérimentations M1/M3 ou RIFE hors planner ne sont pas des candidats de la classe Release 11.3.

Le nom local ne couvre pas le SHA du constructeur historique ; deux plans de même nom peuvent différer par tactiques (le cas DRBA l'illustre). Ne pas inventer la clé portable à partir du cache ou du SHA actuel d'un exécutable à un ancien chemin. Une récupération sans reconstruction, **si** les artefacts historiques existent, consiste à rejouer le vrai `prepare::plan_build` en CPU avec graphe/poids exacts, profil, formats, réglages/tuning, runtime CUDA/TRT exact et UUID producteurs, confirmer `engine_file` et le `prebuilt_file` attendu, et produire **la preuve historique de l'empreinte trtexec au moment de construire** (archive SHA, pas seulement `trtexec` current). Sans cette pièce ou la ligne portable, ne pas signer ; au besoin construire uniquement les plans manquants d'une recette représentative en profil privé, sous verrou, pas les 113. Proposition prochaine : RIFE fusion 640×384 puis 1920×1088, et GMFSS 1080p entier (2 plans) puis hybride (les 2 petits sous-plans supplémentaires), en gardant les vrais profils/routes. Aucune promotion de modèle ou de classe GPU dans ce rapport.

## Protocole minimal consommateur signé, sans constructeur

Nouveau `audit` strict : vérifie le SHA réel et la taille, `.layers.json`, `.build.log` RUNNING/PASSED et code0, chemin de staging **dans le cache exact**, classe GPU/TRT et horodatages du constructeur correspondant à `construction de` + Inspector + `plan portable` du producteur (résolution seconde, écart de départ ≤3 s, publication ≤5 s). Ce contrôle de provenance locale n'est pas une signature cryptographique d'un journal. Les échecs ne sont pas compensés par un ancien doublon. Règles CPU : **10 tests du pilote et 4 tests de fabrication de bundle verts** ; audit réel des 5 TFix + DRBA et du SPAN original réussi, contre-audit du vieux doublon DRBA correctement refusé. Le script `inventory` seul ne donne jamais un droit de signer.

Une fois le build Release groupé terminé (mode `Release`, `KIRARI_DEV_BACKEND_PATHS=OFF`), préparer **une nouvelle** clé/binaire de test privé, et utiliser les deux preuves ci-dessus. Rien de cette commande n'utilise les clés de production. La variable `work` désigne uniquement le répertoire temporaire de l'essai :

```sh
work=$(mktemp -d /tmp/kirari-prebuilt-extended.XXXXXX)
python3 tools/bench/nvidia_prebuilt_e2e.py prepare --build build/chantier-nvidia/release-nvidia --work "$work"
python3 tools/bench/nvidia_prebuilt_e2e.py bundle --strict-provenance --work "$work" \
  --log reports/nvidia-prebuilt-tfix-s3-producer-20261129.log \
  --cache /home/ta2b/.cache/kirari/engines --out "$work/prebuilt-tfix"
python3 tools/bench/nvidia_prebuilt_e2e.py bundle --strict-provenance --work "$work" \
  --log build/chantier-nvidia/lot2-combine-export-20261128/drba-with-t2-plan/trt.log \
  --cache build/chantier-nvidia/nvof-nia7-1265-20261128/profil/.cache/kirari/engines \
  --out "$work/prebuilt-drba"
```

Le mode strict écrit des preuves séparées `prebuilt-tfix.provenance.json`, `.associations.json` (idem DRBA) sans écraser la preuve d'un lot précédent. Le binaire privé et les SHA du module/trtexec sont contrôlés contre `qualification.json`. Ne jamais transporter la clé privée de test hors de ce dossier. Le script consommateur `nvidia_prebuilt_reuse.py` a deux recettes explicites (`tfix-strong-half`, `drba-t2-whole`) : aucune construction/qualification GPU n'a été exécutée pour ce nouveau pilote. Il crée les profils consommateurs isolés et lie les modèles sources livrés en lecture, vérifie leur SHA avant/après (et son préfixe contre celui de la dérivation attestée), et exige les seuls plans de la recette. Source 1920×1080 : le clip FFV1 du lot2 a 1,001 s et 24000/1001 i/s, suffisant pour une sonde de démarrage ; préférable un extrait équivalent plus long pour TFix. Première validation CPU préalable (manifeste, octets, classe, sources et signature présente ; authentification réelle par le lecteur) :

```sh
models="$PWD/build/chantier-nvidia/release-nvidia/src/app/models"
video="$PWD/build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv"
python3 tools/bench/nvidia_prebuilt_reuse.py --work "$work" --bundle "$work/prebuilt-tfix" \
  --recipe tfix-strong-half --models "$models" --video "$video" \
  --seconds 1 --present wayland --require-feedback --validate-only
python3 tools/bench/nvidia_prebuilt_reuse.py --work "$work" --bundle "$work/prebuilt-drba" \
  --recipe drba-t2-whole --models "$models" --video "$video" \
  --span-native-package "$PWD/build/chantier-nvidia/nvof-nia7-1265-20261128/profil/.cache/kirari/modeles/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-fp16c-b308e93c3dda3c4f.span8" \
  --seconds 1 --present wayland --require-feedback --validate-only
```

Seul le propriétaire du GPU enlève `--validate-only` après arrêt des autres bancs (le pilote prend le verrou commun, ne pas l'imbriquer). Un passage est une qualification fonctionnelle, pas une mesure ABBA. Critères avant lancement :

- Signé froid : cache vide et pas de `trtexec` dans le dossier du module, `--trt-cache-only` attesté, toutes les clés requises validées/importées, noms locaux et SHA **et reçus** identiques. TFix : les cinq plans, journal strong fusionné demi, nombre d'exécutions encodeur et fenêtre >0. DRBA : plan entier exact, rôle interpolation exécuté et pas de repli RIFE. Première soumission et confirmation écran par horloge MONOTONIC, jamais confondues avec présentation volontaire.
- Chaud : même profil, aucune nouvelle importation, aucun octet/cache changé, route effective identique. Cela ne prétend pas que le reader entier a zéro coût de démarrage.
- Plan altéré (dernière pièce conf pour TFix) à taille constante : SHA refusé, cible jamais publiée. Les pièces valides importées **avant** ce refus peuvent légitimement rester dans le cache, mais aucun plan étranger/altéré. Le TFix complet doit se replier sans stabilisation. DRBA mono-plan : cache vide, repli sans lui et sans constructeur.
- Signature fausse, révocation, paquet absent : zéro nouveau plan ; repli logué et lecture réelle. Classe de forme différente : même paquet signé mais demande 720p, aucun plan 1080p ne s'importe. Pour DRBA, RIFE de secours n'a aucun plan livré dans ce dossier, son absence doit rester un refus/repli cache-only, pas une reconstruction.
- Si le témoin positif ne choisit pas la route attendue, le pilote échoue et conserve les logs. TFix seul utilise `--no-upscale`. Pour DRBA mouvement, `build_drba` exige `upscale && warp_after_span` : modèle SPAN Balanced natif, `span_order=after`, sans plan TensorRT de soutien. Le pilote copie seulement les poids natifs `.span8` exacts du producteur (1 950 540 octets, SHA `fa58b219d45abd96f9c8ef66bbb4950b7f67b8ff402d2daec06075a68575280f` ; ONNX source SHA `b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c`), vérifie leur identité, impose la demande mouvement à la bonne forme dans tous les cas et garde le cache **plans TRT** vierge. `--attempt mouvement` permet un nouveau dossier et résultat après un échec, sans écraser l'ancien. Aucun comparatif qualité avec la chaîne export d'origine.

Chaque recette écrit `reuse-<recette>.json` et les journaux/commandes/TSV/TOML de sept cas (froid, chaud, altéré, signature, révocation, absent, mauvaise forme). La clé de test et les clés de release restent isolées par le mécanisme existant ; aucun changement d'ABI ou de confiance du lecteur normal. Une qualification complète des classes et de la redistribution dépend de parité vidéo/Inspector, de la vraie désérialisation, du pilote/GPU cible et des autorisations NVIDIA. **Aucune prétention Ampere/Blackwell/Windows, aucune publication.**

## Rejeu 29/11, 02:37–02:39

Clé/binaire de test privés préparés depuis le Release 98b35985 (module 948236d6), dossier `/tmp/kirari-prebuilt-extended.g7i997`. Les deux bundles stricts et les validations CPU ont réussi, sans modification du lecteur normal ni copie de la clé privée hors du dossier. **TFix Strong demi, 7/7 cas GPU fonctionnels verts** : les cinq plans froids et chauds exacts, quatre pièces intactes seules publiées si cible altérée, zéro plan publié pour signature fausse/révoquée/absent/mauvaise forme. Positifs 24 images neuves et 23 confirmées, toutes les négatives conservent 24 images neuves par repli (18–23 confirmations) ; ce sont des démarrages fonctionnels, non chronos comparatifs. Première image visible 1285,558 ms froid / 921,509 ms chaud (une observation seulement).

**DRBA premier cas refusé** avant import : recette consommateur no-upscale choisissait `distil_drba_v2_lite-1920x1088-t2` (image), tandis que le producteur signé exact est `distil_drba_v2_lite-mouvement-t2-…-1920x1088-t2-80c4ce339003ee3e` (warp après SPAN). Pas de faux rejet de signature ni de qualification de cette autre recette. Le correctif de banc doit choisir explicitement la route producteur et attester le SPAN natif, sans livrer un plan TRT non inclus ni abaisser les gardes. Preuves privées reprises en compact **sans clé privée** dans `build/chantier-nvidia/lot1-prebuilt-extended-20261129/`, y compris reçus de provenance, résultats TFix et premier refus DRBA. Le dossier privé conserve les journaux et bundles complets (aucune clé de production).

**Rejeu DRBA corrigé 02:44 : 7/7 cas verts.** `--attempt mouvement` crée des profils neufs, `SPAN Balanced` natif explicite, paquet de poids `.span8` exact vérifié (aucun plan TensorRT préensemencé), warp après SPAN sélectionne la même dérivation mouvement que le producteur. Le plan entier signé est importé froid (1 plan), cache chaud (1 plan), et jamais publié dans les cinq cas négatifs. Froid/chaud : 35 images neuves, respectivement 31/28 confirmées ; les négatifs 24 sources neuves et 7–13 confirmations par repli. Aucun changement de la clé, du bundle ni de la politique de refus. Le premier échec reste tracé. `reuse-drba-t2-whole-mouvement.json` et logs/commandes/TSV locaux archivés dans le même dossier compact. Les 41 copies de plans consommateurs (443,6 Mio) ont été compressées dans `consumer-plan-copies.tar.zst` (12 Mio), contrôlées avec `tar --zstd -df` + SHA-256 pour chaque copie, puis retirées seulement des caches/runs temporaires ; restaurables dans le dossier privé, bundles sources et clé de test intacts. Aucun transfert ni publication.
