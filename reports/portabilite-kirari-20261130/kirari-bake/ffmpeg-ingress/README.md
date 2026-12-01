# Ingestion vidéo Vulkan vers Slang et NCNN emprunté

Cette sonde privée suit deux images H.264 High NV12 192×144 à 5 Hz. Le décodeur Vulkan Video de Kirari utilise un `AVHWDeviceContext` créé par FFmpeg. `VkContext` et NCNN empruntent ce même `VkDevice` avec les callbacks de verrouillage de file de FFmpeg. Le test vérifie l'UUID de la RTX 4070 Ti et l'identité de l'appareil dans les deux `AVFrame`. Les PTS attendus sont 0 et 200 000 µs.

1. `FrameData::begin_vulkan_access` prend le verrou FFmpeg et fournit le sémaphore, sa valeur et la disposition courante de l'image. Le test exige une NV12 multiplan utilisable en transfert. Il refuse une image détenue exclusivement par une famille étrangère.
2. Une soumission Vulkan attend la vraie timeline de l'image, passe l'image en `GENERAL`, copie ses deux plans vers une vue du tampon NCNN, signale la valeur de retour de l'image et le point de disponibilité du tampon. Le code rend ensuite le verrou du frame à FFmpeg. En cas d'échec de soumission, le protocole laisse son état intact.
3. `VkCompute::submit_async` attend le point de disponibilité sur GPU. Un dispatch Slang produit trois plans FP32 à partir des octets NV12. Le ReLU NCNN les consomme dans le même enregistreur sur une vue de sortie indépendante. Les images, le tampon et l'enregistrement natif restent vivants pendant l'exécution.
4. Après le signal de fin NCNN, la sonde relit ses deux sorties et compare exactement chaque code Y, U et V aux deux images décodées par FFmpeg logiciel. Le test recentre les codes sur 128 et répète les échantillons UV en 2×2 pour vérifier les deux plans. Ce calcul sert à la sonde de transfert, sans conversion colorimétrique.

Compilation et préparation de l'oracle depuis la racine du dépôt.

```bash
r="$PWD/reports/portabilite-kirari-20261130/kirari-bake/ffmpeg-ingress"
b="$PWD/build/kirari-bake/ffmpeg-ingress"
bash "$r/build.sh" /tmp/kirari-async-verify.81uW1j/test   /tmp/kirari-ncnn-adopt-src/portable-install "$PWD/build/linux-prefix-cuda-release"   /home/ta2b/ajp-deps-main "$PWD/build/rd-slang/usr/bin/slangc" "$b"
```

Sous les verrous GPU Kirari, sur l'UUID choisi dans `native.cpp`.

```bash
"$b/ffmpeg_ingress" "$b/fixture.mkv" "$b/oracle.nv12" "$b/nv12.spv"
```

Vérifications hors GPU effectuées avec compilation C++ `-Werror`, Slang, `spirv-val` et réflexion du SDK NCNN. Le précontrôle renvoie `preflight=1 images=2 nv12_octets=82944 abi=storage:2,push:3`.

Le rejeu sous les verrous Kirari a réussi sur RTX 4070 Ti, pilote 620.73.04, Vulkan 1.3. Les timelines FFmpeg ont avancé de 3 à 4 et de 2 à 3 pour les deux PTS attendus. Les 165 888 codes planaires concordent exactement à la sortie Slang, et autant après le ReLU NCNN. Voir [le journal de rejeu](rejeu-rtx-4070ti.txt).

La sonde couvre FFmpeg propriétaire du périphérique, une copie image→tampon sur GPU par image, puis l'inférence de vérification. La présentation, le décodage sur un appareil créé par le renderer, les autres formats et la performance restent hors périmètre.

## Périphérique libplacebo, décodage partagé et rendu hors écran

Le mode `--placebo` inverse la propriété du périphérique. Le `PlaceboProbe` crée l’instance et le périphérique libplacebo avec les files et extensions Vulkan Video. Le chemin de production `VulkanShare::create` livre la référence à `VideoDecoder`. La sonde vérifie que l’instance, le périphérique physique et le `VkDevice` des `AVFrame` sont exactement ceux du renderer. Le code de copie Kirari et NCNN utilisent la file et le verrou annoncés par le renderer. L’objet renderer reste vivant jusqu’à la libération des vues, des enregistreurs NCNN et des références FFmpeg.

Les deux images gardent leurs sémaphores de décodage FFmpeg. Après la copie NV12 GPU et le ReLU NCNN, `ring_rgb.slang` écrit une vue FP16 RGB planaire dense. Les valeurs sont les trois codes YUV positifs recentrés, divisés par 128. Ce sont des codes de diagnostic pour le rendu, sans transformation colorimétrique. NCNN publie directement la timeline du renderer. Le shader Kirari `ring_store_f16` la rejoint avec la disponibilité du slot `PlaceboRing`, libplacebo acquiert le slot, le rend en RGBA16 hors écran puis le restitue. Les deux images passent par le même slot. Le premier transfert vers l’hôte est la lecture du rendu pour l’oracle. Le test vérifie ensuite les vues planaires originales.

Au premier rendu, l’épilogue avait écrit un tampon RGB FP16 intercalé. Le shader du ring lit trois plans. Le dump RGBA16 correspond exactement à la simulation de cette lecture, ce qui explique les 59 040 codes déplacés et l’écart maximal de 60 927. L’épilogue actuel adresse trois plans contigus et conserve le contrat de production. [Journal du premier rendu](rejeu-placebo-v2-echec-layout.txt).

L’oracle logiciel indépendant vérifie tous les codes planaires exactement et l’alpha RGBA16 à 65535. Pour RGB, un écart d’au plus un code UNORM couvre l’arrondi du stockage et de l’échantillonnage. Le script de compilation et le précontrôle SPIR-V des deux shaders passent hors GPU. Les deux cas emploient la fixture H.264 High NV12 192×144.

```bash
r="$PWD/reports/portabilite-kirari-20261130/kirari-bake/ffmpeg-ingress"
b="$PWD/build/kirari-bake/ffmpeg-placebo-ring"
ring="$PWD/build/lecteur-zml/src/gpu/vulkan/backend/kirari_vk_backend_spirv/ring_store_f16.spv"
bash "$r/build.sh" /tmp/kirari-async-verify.81uW1j/test   /tmp/kirari-ncnn-adopt-src/portable-install "$PWD/build/linux-prefix-cuda-release"   /home/ta2b/ajp-deps-main "$PWD/build/rd-slang/usr/bin/slangc" "$b" placebo
```

Sous les verrous GPU Kirari, avec un répertoire de résultats neuf.

```bash
timeout -k 5s 45s "$b/ffmpeg_ingress" --placebo "$b/fixture.mkv" "$b/oracle.nv12"   "$b/nv12.spv" "$b/ring_rgb.spv" "$ring" "$b/gpu-v1"
```

Le rejeu corrigé a réussi sur RTX 4070 Ti, pilote 620.73.04, Vulkan 1.3. Les PTS sont 0 et 200 000 µs, les valeurs FFmpeg avancent de 3 à 4 et de 2 à 3, et le même slot est utilisé deux fois. Les 221 184 codes RGBA16 sont exacts, ainsi que les 165 888 codes planaires avant le ReLU et autant après. Le compteur de la file partagée enregistre huit soumissions. [Journal GPU](rejeu-placebo-v3-rtx-4070ti.txt).

Le rendu hors écran exerce la propriété, la réutilisation et le rendu du slot. Une swapchain, les PTS de présentation confirmés, le débit et les codecs supplémentaires restent à qualifier.

## Témoin suivant HEVC Main10 P010 BT.2020/PQ

La préparation CPU utilise quatre images 1080p du clip d’essai de Kirari, autour d’une coupe et de mouvements. `zscale` convertit explicitement BT.709 SDR vers BT.2020 non constant et PQ, puis x265 produit un HEVC Main10. Le clip conserve la plage vidéo et son oracle P010 logiciel contient deux images distinctes aux PTS de 0 et 200 000 µs, soit 12 441 600 octets. Les six bits bas des mots P010 sont tous nuls. Les codes actifs vont de 64 à 551. Le témoin est une dérivation SDR utile pour le contrôle des formats et du transport HDR. Un extrait HDR natif et son oracle de conversion sont nécessaires pour qualifier la fidélité du rendu HDR. [Métadonnées](p010-metadata.json), [contrôle CPU](p010-preparation.txt).

```bash
bash "$r/make-p010-fixture.sh" \
  "$PWD/build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv" \
  "$PWD/build/kirari-bake/ffmpeg-p010-fixture"
```

Le mode `--placebo-p010` demande une file HEVC et vérifie `P010`, `Bt2020Ncl`, `Limited`, `Pq` et les primaires `Bt2020` dans `DecodedFrame`. Il contrôle le format Vulkan multiplan `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16` et la disposition de l'image avant soumission. La copie GPU garde les tailles des plans en texels. Les deux pas de ligne sont de 3 840 octets et UV commence à 4 147 200 octets. Chaque tampon brut contient 6 220 800 octets. Le shader extrait les dix bits hauts de chaque conteneur 16 bits dans un tampon `uint32` et recentre les codes sur 512 avant le ReLU NCNN. La projection de diagnostic divise les codes positifs par 512, avec un arrondi FP16 exact à cette précision.

La lecture d'oracle vérifie exactement les codes planaires avant et après le ReLU. Elle compare indépendamment le rendu RGBA16 des deux images au même oracle FFmpeg logiciel, avec une tolérance d'un code UNORM sur les canaux diagnostiques et un alpha opaque exact. L'ordre des soumissions et les durées de vie sont ceux du chemin NV12. Les deux pipelines P010 et les interfaces NCNN ont passé la compilation et le précontrôle hors GPU.

```bash
b="$PWD/build/kirari-bake/ffmpeg-placebo-ring-p010"
f="$PWD/build/kirari-bake/ffmpeg-p010-fixture"
bash "$r/build.sh" /tmp/kirari-async-verify.81uW1j/test \
  /tmp/kirari-ncnn-adopt-src/portable-install "$PWD/build/linux-prefix-cuda-release" \
  /home/ta2b/ajp-deps-main "$PWD/build/rd-slang/usr/bin/slangc" "$b" placebo
"$b/ffmpeg_ingress" --p010-preflight "$f/oracle.p010le" "$b/p010.spv" "$b/ring_rgb_p010.spv"
```

Sous les verrous GPU Kirari, avec une sortie neuve.

```bash
timeout -k 5s 45s "$b/ffmpeg_ingress" --placebo-p010 "$f/main10-pq.mkv" "$f/oracle.p010le" \
  "$b/p010.spv" "$b/ring_rgb_p010.spv" "$ring" "$b/gpu-v1"
```

Sur RTX 4070 Ti, pilote 620.73.04, les deux images HEVC Main10 ont été décodées par Vulkan Video sur le périphérique libplacebo aux PTS attendus. Les 12 441 600 codes planaires concordent exactement avant le ReLU, et autant après. Les 16 588 800 codes RGBA16 du ring concordent exactement, alpha compris. Un second oracle décode en `yuv420p10le`, compare les 6 220 800 codes bruts avec le P010 dépaqueté et reconstruit indépendamment les deux résultats RGBA16. Il confirme l'identité des deux sorties GPU. [Journal GPU](rejeu-placebo-p010-rtx-4070ti.txt), [oracle indépendant](p010-oracle-independent.json).

```bash
"$HOME/.local/share/kirari-modelopt/venv/bin/python" -B "$r/verify-p010-ring.py" \
  "$f/main10-pq.mkv" "$f/oracle.p010le" --gpu "$b/gpu-v1"
```

La qualification de fidélité HDR exige encore la conversion BT.2020/PQ, le choix du codage de sortie, les métadonnées du slot et le rendu colorimétrique contre l’oracle Kirari HDR.

## Conversion RGB de production vers un tampon NCNN

`Native::ingest_rgb(slot, frame, BufferRange)` accepte une `DecodedFrame` Vulkan délivrée par le décodeur de l'appelant, sur le `VulkanShare` qui a servi à créer `Native(render, source)`. Les deux slots de la sonde sont à usage unique. La variante sans argument `frame` lit les deux images gardées par le constructeur de la sonde. L'appelant fournit le `VkBuffer`, l'offset de sa sous-allocation et les octets disponibles. La sortie est FP16 NCHW serrée, avec trois plans de mêmes dimensions. Le tampon reste vivant jusqu'au dernier consommateur. La sonde retient l'image décodée et ses références FFmpeg jusqu'au retrait de l’enregistrement.

Le même enregistrement copie les plans de l'image vers une vue YUV GPU, avec les pas et alignements de `tight_layout`, puis appelle `KernelRunner::ingest` avec les shaders GLSL de production déjà intégrés dans `libkirari_vk_compute.a`. Les valeurs de matrice, plage et siting viennent de `DecodedFrame.color`, et la chroma emploie Spline36. Le retour `RgbIngress.ready` expose la timeline Vulkan attendue directement par NCNN. La soumission rend aussi la timeline FFmpeg. Pour la preuve isolée, `RgbIngress.done` sert au signal de la copie NCNN GPU→GPU. Le seul téléchargement est celui de la vue consommée, pour `kernels::ref::yuv_to_rgb`. Ce parcours comprend une copie GPU image→tampon. L'étape suivante pourrait appeler la variante `YuvPlanes` lorsque les usages et formats de vues Vulkan autorisent la lecture échantillonnée en place.

Le témoin NV12 impose des métadonnées H.264 BT.709 et laisse les codes 8 bits du clip inchangés. Le témoin HEVC P010 utilise BT.2020 non constant et PQ. Les deux contrôles exigent plage limitée et siting gauche. Le rejet suit `kRgbF16 = 1/1024` en écart absolu à la référence FP32 indépendante, et les divergences au bit près après arrondi CPU sont rapportées séparément. La conversion porte sur R′G′B′ dans la fonction de transfert de la source. Pour le PQ, le grade HDR et la restitution colorimétrique restent à qualifier.

```bash
b="$PWD/build/kirari-bake/ffmpeg-production-rgb"
f="$PWD/build/kirari-bake/ffmpeg-p010-fixture"
bash "$r/build.sh" /tmp/kirari-async-verify.81uW1j/test   /tmp/kirari-ncnn-adopt-src/portable-install "$PWD/build/linux-prefix-cuda-release"   /home/ta2b/ajp-deps-main "$PWD/build/rd-slang/usr/bin/slangc" "$b" placebo
"$b/ffmpeg_ingress" --rgb-p010-preflight "$f/oracle.p010le"
```

Sous les verrous GPU Kirari, avec le shader du ring déjà construit pour initialiser `PlaceboProbe`.

```bash
timeout -k 5s 45s "$b/ffmpeg_ingress" --rgb "$b/fixture-bt709.mkv" "$b/oracle.nv12" "$ring"
timeout -k 5s 45s "$b/ffmpeg_ingress" --rgb-p010 "$f/main10-pq.mkv" "$f/oracle.p010le" "$ring"
```

Les deux contrôles GPU ont passé la borne RGB sur RTX 4070 Ti. Sur les deux images NV12, l’écart FP32 maximal vaut 0,0004884 et 77 mots FP16 diffèrent de l’oracle arrondi. Pour P010, la première image est exacte au mot FP16 et la seconde diffère sur 478 mots sur 6 220 800, avec un écart FP32 maximal de 0,000244141. Ces écarts font partie de la comparaison aval avec un témoin issu de l’oracle CPU. Les quatre sorties ont été écrites à l’offset 256 du tampon NCNN. [NV12](rejeu-production-rgb-nv12-rtx-4070ti.txt), [P010](rejeu-production-rgb-p010-rtx-4070ti.txt).

## Témoins RIFE 4.25 issus de l’oracle RGB P010

Le générateur CPU prend les deux images de l’oracle FFmpeg logiciel, applique `kernels::ref::yuv_to_rgb` avec BT.2020 NCL, plage limitée, siting gauche et Spline36, puis arrondit en FP16 au pair. Les vues `A.f16` et `B.f16` sont NCHW `[3,1080,1920]`. Il les emballe dans `[11,1088,1920]` FP16 little-endian avec la fenêtre active `[0,4,1920,1080]`, quatre lignes noires de chaque côté, maillage aligné sur les coins et pas `2/(1920−1)` et `2/(1088−1)`. Le contrôle NumPy reconstruit le maillage indépendamment et vérifie chaque mot hors RGB, la fenêtre et les bords.

| Fichier | Images | PTS source (µs) | Instant |
|---|---|---|---:|
| `both.f16` | A → B | 0 → 200 000 | 0,5 |
| `times.f16` | A → B | 0 → 200 000 | 0,75 |
| `next.f16` | B → A | 200 000 → 0 | 0,5 |

`times` change un seul mot à l’origine du plan 6, comme le rejeu de mouvement qui lit l’instant scalaire. Un graphe ONNX complet requiert de diffuser cet instant sur le plan avant son appel. `next` inverse la paire pour tester une réutilisation exacte du second RGB au premier emplacement. Ce cas synthétique reste séparé de l’ordre des PTS du décodage. Le fichier `inputs.json` suit le format attendu par l’oracle mouvement et porte les empreintes des entrées. [Reçu du témoin indépendant](p010-rife-inputs.json).

```bash
r="$PWD/reports/portabilite-kirari-20261130/kirari-bake/ffmpeg-ingress"
f="$PWD/build/kirari-bake/ffmpeg-p010-fixture"
p="$PWD/build/kirari-bake/ffmpeg-p010-rife"
mkdir -p "$p"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -ffp-contract=off -I "$PWD/src" "$r/p010_rife_fixture.cpp" \
  "$PWD/build/linux-prefix-cuda-release/src/kernels/libkirari_kernels.a" -o "$p/p010_rife_fixture"
"$p/p010_rife_fixture" "$f/oracle.p010le" "$p/fixtures"
"$HOME/.local/share/kirari-modelopt/venv/bin/python" -B "$r/check-p010-rife-fixture.py" \
  "$f/main10-pq.mkv" "$f/oracle.p010le" "$p/fixtures" > "$p/fixtures/inputs.json"
```
