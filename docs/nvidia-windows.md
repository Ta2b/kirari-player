# TensorRT sous Windows (poste NVIDIA)

Même principe que sous Linux (`docs/nvidia-linux.md`) : le paquet du moteur ne porte que **notre module**
(`kirari_backend_tensorrt.dll`) ; le constructeur `trtexec.exe` et les bibliothèques de NVIDIA (`nvinfer`, `nvonnxparser`, NVRTC, les ressources
par architecture) se tirent de chez NVIDIA par lien direct (entrées `[[vendor_file]]` de
`tools/release/nvidia-vendor/tensorrt-windows-x64.lock`), après l'acceptation de la licence à l'écran du lecteur, et sont
vérifiées par leur SHA-256.

Le paquet est construit contre CUDA 13.5.0 et TensorRT 11.5.0.63 (`tools/release/versions.env`) ; le
constructeur et les bibliothèques obtenus chez NVIDIA correspondent à ces mêmes versions.

## Construire et joindre (sur le poste Windows NVIDIA)

```powershell
$env:VCPKG_ROOT = "C:\vcpkg"
$env:KIRARI_WITH_CUDA = "ON"
$env:KIRARI_TENSORRT_ROOT = "C:\deps\TensorRT"        # tools/deps/windows-tensorrt.ps1 le prépare (accepte les licences NVIDIA)
$env:KIRARI_RELEASE_REPO = "Ta2b/kirari-player"
$env:KIRARI_RELEASE_TAG = "v0.5.0"
pwsh tools/release/package-windows.ps1 C:\kirari-package
pwsh tools/release/attach-nvidia-windows.ps1 C:\kirari-package v0.5.0            # contrôle
pwsh tools/release/attach-nvidia-windows.ps1 C:\kirari-package v0.5.0 -Publish   # joint à la release
git tag v0.5.0; git push origin v0.5.0                                        # la CI Windows fusionne engines-nvidia.lock
```

Le contrôle refuse une archive qui contient un fichier de NVIDIA, un index qui ne nomme pas cette archive (adresse, SHA-256,
taille) ou sans l'entrée `[[vendor_file]]` exacte du constructeur. Le constructeur de build doit posséder le même SHA-256
que le membre ZIP acquis directement par le lecteur. La CI (`release-windows.yml`) télécharge `engines-nvidia.lock` de la release de
l'étiquette, s'il existe, et en reprend les moteurs dans l'`engines.lock` qu'elle joint.

## Essayer le SPAN FP16 natif

Depuis une invite MSVC x64 avec CUDA, TensorRT et `VCPKG_ROOT` configurés, construire le moteur dans un dossier dédié.

```powershell
cmake --preset windows-rtx -B build/windows-span-fp16 "-DKIRARI_TENSORRT_ROOT=$env:KIRARI_TENSORRT_ROOT" -DKIRARI_WITH_SPAN_FP8=OFF -DKIRARI_WITH_SPAN_FP16=ON
cmake --build build/windows-span-fp16 --target kirari_backend_tensorrt
```

Le FP16 natif est disponible sur Ada et Blackwell grand public. Au cran Équilibre, le lecteur reprend le modèle
TensorRT FP16 si la variante native est refusée. Le défaut `KIRARI_WITH_SPAN_FP16=AUTO` suit
`KIRARI_WITH_SPAN_FP8`, désactivé dans le paquet Windows publié.

Le workflow « Release Windows » permet aussi un artefact de qualification : sans étiquette, cocher
`tensorrt` et `span_fp16` mais laisser `span_fp8` décoché. Son empreinte TensorRT distincte
(`trt-fingerprint.sh --windows --span-fp16`) ne peut pas être publiée comme paquet standard.

## Sans poste Windows : par la CI

C'est le chemin normal. `release.yml` (une étiquette poussée) lance `release-windows.yml`, qui construit le paquet
TensorRT Windows sur le runner s'il manque pour l'empreinte de ses entrées (`tools/release/trt-fingerprint.sh
--windows`), le contrôle comme `attach-nvidia-windows.ps1` et le publie dans la release fixe `trt-win-<empreinte>`.
Le paquet du lecteur de la même exécution reprend ensuite son index dans l'`engines.lock` du zip. Une release finale
sans TensorRT Windows échoue. Pousser l'étiquette, c'est accepter les licences du kit CUDA et de TensorRT de NVIDIA
pour cette construction. Lancé à la main sans étiquette, la case `tensorrt` construit le paquet en artefact seulement.

## Horloges pendant la lecture

À 24 i/s, le GPU dort entre deux paires et le pilote baisse ses horloges (1790 MHz relevés en lecture contre 2825
MHz au banc) : une paire à mouvement fort qui suit une scène calme démarre à bas régime (piste N1 de la deuxième
passe TensorRT). Sous Windows, le réglage se pose pour le lecteur seul, sans droits d'administrateur : Panneau de
configuration NVIDIA > Gérer les paramètres 3D > Paramètres de programme > `kirari.exe` > Mode de gestion de
l'alimentation > « Préférer les performances maximales ». La consommation monte pendant la lecture seulement.
À mesurer : la même lecture avec et sans, images en retard et manquées de la ligne « fin », et la ligne « GPU … »
de fin de lecture pour les horloges.

## À essayer sur le poste Windows (non fait : aucune machine Windows côté développement)

1. `package-windows.ps1` sort `kirari-engine-tensorrt-windows-x64.tar.gz` avec `kirari_backend_tensorrt.dll`, sans `trtexec.exe`.
2. Installer le moteur depuis l'écran des moteurs : licence, téléchargement des fichiers NVIDIA par plage HTTP, SHA-256 vérifiés.
3. Lire une vidéo ×3 avec SPAN + RIFE : le moteur se construit (trtexec.exe) la première fois, puis la lecture tient.
4. RTX HDR : le lecteur charge le pont `aji_rtx.dll` (pas de `rtx_video_api.dll`, qui n'existe pas dans le SDK). Importer un dossier qui contient `aji_rtx.dll`, `nvngx_truehdr.dll`, `nvngx_vsr.dll` et `cudart64_12.dll` ; vérifier que le SDK s'importe (version lue sur `nvngx_truehdr.dll`) et qu'une image HDR sort. Chargeur non exécuté sur Windows (rc.4).
