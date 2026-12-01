# RC11 — TensorRT 11.5 sous Windows et Linux

Le ZIP Windows RC11 et son module TensorRT **11.5.0.63** ont été construits puis publiés. Le prévol a téléchargé et contrôlé les octets publics. Le ZIP pèse 118 911 344 octets, SHA `6e3e00f2…`. L’archive du module pèse 49 062 563 octets, SHA `4f4147de…`. Son entrée figure dans l’index Ed25519 vérifié. Le catalogue Windows embarqué est exactement celui de `trt-win-60effdd40c25`. Le module et le lecteur sont PE x86-64. Le module importe `nvinfer_11.dll` et `spdlog.dll`, fourni par le ZIP, et expose les cinq points d’entrée de la RC11. L’archive ne contient que le module. Les 14 ressources NVIDIA viennent du catalogue distinct, dont le constructeur GA `trtexec.exe` et NVRTC 13.5.37. Les 16 ONNX ont les mêmes empreintes que le paquet Linux contrôlé sur RTX.

## Preuves de lecture et de cache

| Bloc | Linux Ada avec TensorRT 11.5 | Windows TensorRT 11.5 |
|---|---|---|
| SPAN Balanced | Construction et reprise de la chaîne avec SPAN natif dans le stage local exact. Lecture publique cache seul attestée. Performance C48 possède en plus un froid public distinct. | Poids exacts dans le ZIP. Exécution du moteur et première construction à vérifier. |
| RIFE 4.22 Lite | Six plans froids construits par le constructeur officiel puis repris avec le paquet public. | Poids exacts. Six plans froids et reprise à vérifier. |
| RIFE 4.25 | Construction à froid dans le stage local exact et lectures publiques à chaud, y compris SDR et HDR. | Poids exacts. Construction et reprise à vérifier. |
| DistilDRBA v2 Lite | Quatre plans froids et chauds en 1080p public. Quatre plans locaux à froid en 4K, repris avec le paquet public. | Poids exacts. Construction et reprise 1080p et 4K à vérifier. |
| TemporalFix | Light en chaîne exacte locale puis lecture publique à chaud. Normal et Strong demi-taille construits à froid avec Inspector, puis repris en public. Strong pleine taille stock RC11 reste refusé par l’audit de publication des reçus. | Trois poids exacts. Construction, reçus et reprise à vérifier. |
| GMFSS Fortuna Union pur | Quatre plans de lecture publique à chaud. Repli public sur RIFE 4.25 quand la fusion manque, 68 interpolations et 133/134 présentations confirmées. La construction froide robuste de la voie publique reste à qualifier. Les variantes privées sont des preuves distinctes. | Poids exacts. Lecture, repli et première construction de la voie retenue à vérifier. |

Sources Linux [publication RC11](../../../../reports/nvidia-stack-upgrade-20261130/RC11-LINUX-PUBLICATION.md), [stage local](../../../../build/chantier-nvidia/upgrade-11.5-20261130/combined-11.5/), [DistilDRBA 4K](../../../../build/chantier-nvidia/upgrade-11.5-20261130/drba4k-fused-local-reader/) et [repli GMFSS](../../../../build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-gmfss-missing-fusion-v2/result.json).

## Reproduire le prévol CPU

```bash
python -B reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/rc11-windows-distribution/check.py
```

Le script lit les deux archives dans `build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-recovery-assets` et réutilise la vérification Ed25519 du dépôt. Une copie des archives et des reçus peut être passée avec `--assets` et `--receipts`. Il utilise Python, OpenSSL et `llvm-readobj`, sans lancer les exécutables PE. Les [résultats CPU](/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/rc11-windows-distribution-cpu-v1/result.json) recensent les empreintes des binaires et les imports/exports observés. L’installeur EXE reste couvert par la fumée CI et ses sommes publiées, distinctes de ce contrôle du ZIP.

Sur un poste RTX Windows, les options `--vendor-dir <dossier>` répétables et `--sm 89` pour une Ada contrôlent les octets installés des DLL et du constructeur auprès du même index. La fumée de démarrage du ZIP et de l’installeur existe déjà dans `tools/release/smoke-windows.ps1`. La porte matérielle suivante exige un poste Windows RTX autorisé. Le lecteur doit y charger réellement les DLL vérifiées contre le catalogue signé, construire les plans depuis un profil vide avec le constructeur officiel, produire les reçus SHA et Inspector, puis rejouer en `--trt-cache-only`. Cette porte couvre aussi le refus d’un fichier manquant et le repli Vulkan. La CI du dépôt ne fournit pas de RTX Windows.
