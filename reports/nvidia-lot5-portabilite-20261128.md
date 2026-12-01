# Lot 5 — Qualification NVIDIA sur une nouvelle machine

**Documentation et vérifications CPU synthétiques, aucune expérience matérielle exécutée.** Ce dossier ne qualifie aucune nouvelle carte. Un
GPU cloud peut aider à l'oracle CPU ou à un moteur isolé si c'est réellement la bonne architecture ; il
ne remplace pas une machine Windows avec écran, le pilote, NVDEC, le ring Vulkan/CUDA ni les retours de
présentation. Pas de publication, clé de production ni distribution des bibliothèques NVIDIA.

## 1. Classe et binaire à figer

Une campagne par **nom exact de carte + SM + OS/architecture**, pilote, CUDA, TensorRT et SHA du
constructeur. La clé portable du produit exclut l'UUID mais inclut cette classe et le runtime/build
exact ; l'UUID reste nécessaire à la clé locale et à l'attribution de la mesure. Ne pas importer un plan
Ada sur Ampere, RTX 50 sur une autre RTX 50, Linux sur Windows, ou 11.3 sur 11.5. Le mode compatibilité
TRT `kAMPERE_PLUS` ne fait pas partie du contrat actuel. L'absence de refus à la désérialisation n'est
pas la preuve de parité.

| Cible à mesurer | Chemin utile sans modifier les gardes |
|---|---|
| RTX 30 grand public Ampere, SM 8.6 | TRT SPAN FP16/chemins de mouvement compatibles, Vulkan ; `span_fp16_cutlass` n'est pas annoncé par la capacité actuelle, ne pas forcer le natif absent |
| RTX 50 grand public Blackwell, SM 12.0 | SPAN FP16 natif annoncé, contre TRT à vraie parité ; FP8 CUTLASS **non autorisé** par `supported_device` (seulement 8.9) |
| RTX 40 Ada, SM 8.9 | Témoin de non-régression mais nouvelles mesures par OS, notamment Windows laptop |

Les puces 8.0/10.x ou toute autre variante ne se confondent pas avec 8.6/12.0 : étendre le périmètre et
les flags seulement après lecture des capacités/compilation. Le code actuel est
`src/gpu/cuda/backend/span_fp8_net.cu` et `tensorrt_backend.cpp` ; les commentaires de mesure ancienne
ne supplantent pas ces gardes. En cas de voie indisponible, la noter comme telle (non qualifiée) et
qualifier le **vrai repli**, sans introduire une autorisation fictive dans la capacité.

Linux : préfixe local des dépendances, SDK NVIDIA accepté par son propriétaire, même version que
le module testé. Exemple future machine Ampere (adapter `86-real` à la carte réellement lue) :

```sh
export KIRARI_DEPS_PREFIX=/chemin/deps
export KIRARI_TENSORRT_ROOT=/chemin/TensorRT
cmake --preset linux-release -DKIRARI_WITH_CUDA=ON -DKIRARI_CUDA_ARCHITECTURES=86-real \
  -DKIRARI_HARDWARE_TESTS=ON -DKIRARI_HARDWARE_TESTS_STRICT=ON -DKIRARI_DEV_BACKEND_PATHS=OFF
cmake --build --preset linux-release
ctest --test-dir build/linux-release -L 'nvidia|gpu|models' --output-on-failure \
  --output-junit /chemin/campagne/hardware.junit.xml
```

Windows natif : shell développeur VS avec MSVC/clang-cl disponibles, vcpkg complet et dépendances
du dépôt, SDK NVIDIA correspondant (cf. `docs/nvidia-windows.md`). Exemple Blackwell ; aucune opération
de release, seulement build local :

```powershell
$env:VCPKG_ROOT = 'C:\vcpkg'
$env:KIRARI_TENSORRT_ROOT = 'C:\deps\TensorRT'
cmake --preset windows-rtx -DKIRARI_CUDA_ARCHITECTURES=120-real -DKIRARI_DEV_BACKEND_PATHS=OFF
cmake --build --preset windows-rtx
ctest --preset windows-rtx-hardware --output-junit C:/campagne/hardware.junit.xml
```

Tester le `kirari[.exe]` Release et le module `kirari_backend_tensorrt.so/.dll` **effectivement
choisi**, placés comme dans le paquet, pas un binaire Debug ou un chemin de repli de développement.
Conserver le module Vulkan, `trtexec` prévu par le module, CMakeCache, compile_commands/link command
(dont `cudart_static`, le SDK CUDA est actuellement lié ainsi), commit, dirty diff, SHA256 des binaires
et bibliothèques chargées, `nvidia-smi -q`, version `nvcc`, `trtexec --help`, et tests complets CTest.
Utiliser aussi `tools/release/hardware_report.py write/check` avec le JUnit et le commit, pas un simple
nombre de tests ; un cas sauté ne qualifie pas une voie. Ne pas réduire le nombre de tests matériels
attendus pour atteindre le plafond provisoire de la CI.

Le numéro `CUDA Version` de `nvidia-smi` vaut capacité du pilote et **non** le runtime du lecteur.
Relever `cudaRuntimeGetVersion`/`cudaDriverGetVersion`, `getInferLibVersion`/`getInferLibBuildVersion`
et `NV_TENSORRT_BUILD` (valeurs du contrat `TrtRuntime::token()` dans `prepare/identity.h`), avec le
runtime réellement lié : preuve du jeton du vrai planner si journal disponible, sinon petit diagnostic
de versions construit avec la même archive CUDA statique, les mêmes en-têtes et bibliothèque TensorRT,
et concordance avec le log réel du lecteur. Les hashes du runtime et chemins chargés sont indispensables
(Linux comparer liste des modules du processus ; Windows `Get-Process -Id PID -Module` et FileVersion).
Un SDK installé mais non employé n'atteste rien. Prévoir un reçu distinguant « compilé », « chargé »
et « inféré » ; en cas de valeur réellement inaccessible, la laisser inconnue et ne pas signer la classe.

## 2. Construire les preuves cache/paquet, puis celles d'image

La matrice du produit est `docs/plans-tensorrt-preconstruits.md`. Pour Linux, utiliser directement le
banc existant, qui prend lui-même le verrou GPU seulement pour `run` :

```sh
work=$(mktemp -d /tmp/kirari-prebuilt-qualification.XXXXXX)
python3 tools/bench/nvidia_prebuilt_e2e.py prepare --build build/linux-release --work "$work"
python3 tools/bench/nvidia_prebuilt_e2e.py run --work "$work" \
  --video /chemin/clip.mkv --model /chemin/SPAN-fp16.onnx \
  --height 720 --seconds 3 --present wayland --require-feedback
```

`prepare` est Linux/Ninja, **ne pas** prétendre qu'il fonctionne sous Windows. Sur Windows monter
la même matrice avec un deuxième binaire Release explicitement isolé, clés publiques factices de test,
répertoire de moteurs/cache neuf par cas, aucune clé privée de release. Conserver empreintes et preuve
que le binaire/module normal et le paquet ne sont pas modifiés. Compiler une configuration de test
exacte via `KIRARI_UPDATE_PUBKEY`/`KIRARI_UPDATE_PUBKEY_BACKUP` avec annexe clé publique de fixture,
comme fait le banc Linux ; aucun secret dans l'index. Niveau de preuve en l'absence de date Windows :
fonctionnel seulement, pas le délai de première image visible.

Cas, chaque profil distinct hors cas chaud explicitement partagé :

| Cas | Preuve minimale |
|---|---|
| `local-build` cache vierge | construction autorisée ponctuellement, journal `plan portable`, Inspector détaillé, contrat et SHA du local ; vrai constructeur prévu |
| `signed-cold` cache vierge | fichier régulier et manifeste tag exact + signature valide, absence physique `trtexec`, `--trt-cache-only`, import, désérialisation, SHA local identique |
| `warm` même profil | plan local prioritaire, pas de nouvel import ni de construction, octets stables |
| `absent` | paquet absent, cache neuf, constructeur absent/interdit, refus observable, lecture de secours, aucun plan publié |
| `altered-plan`, `bad-signature`, `revoked` | refus spécifique ; chacun cache vierge, aucun moteur non autorisé adopté |
| `wrong-class`, `wrong-os` | plan authentiquement signé d'une autre classe/OS essayé sur cache neuf, pas de faux rematch ; ne modifier ni son nom portable ni bits de compatibilité |
| `vulkan-recovery`, `seek-profile` | repli Vulkan / natif approprié réellement lancé, sans plan invalide ; seek/coupe/profil/EOF et ring, reprises et erreurs |

Le paquet peut être construit localement via `tools/release/make_prebuilt_bundle.py create --tag vX.Y.Z
--out ... portable.engine=local.engine` (identité issue du réel planner, pas recalculée à la main).
Le signataire de test produit `plans.toml.sig` (Ed25519 hex, clé jetable), puis le montage local Linux
`KIRARI_PREBUILT_BUNDLE_DIR=... KIRARI_PACKAGE_NVIDIA=1 ... package-linux.sh` ou Windows
`KIRARI_PREBUILT_BUNDLE_DIR` et `KIRARI_WITH_CUDA=ON` avec `package-windows.ps1`. Respecter les
préconditions des scripts ; ils peuvent aller chercher les modèles/licences si absents, donc préparer
les dépendances localement et ne les lancer qu'après autorisation. Vérifier ce que le paquet contient ;
le module et constructeur Kirari seulement, pas les bibliothèques NVIDIA. Aucun `attach -Publish`, tag
ou `git push` dans ce lot. La signature seule ne prouve ni la parité, ni la classe, ni la vitesse.

## 3. Portes de qualité et de cadence (sans abaisser les références)

Figer les fichiers source modèle/poids externes, dérivations et SHA, dimensions/padding, dtype,
conventions de flot et rôles HWC8/LINEAR, clip et PTS exacts. Employer les mêmes entrées physiques
pour témoin/challenger, vraie paire/fenêtre prélevée et mire, oracle ORT CPU FP32 indépendant. Échec
NaN/Inf = refus. Égalité des bits attendue si calcul/ordre inchangés. Les seuils suivants sont ceux des
campagnes concernées ; ils ne suffisent pas à la qualité temporelle de toute la chaîne.

| Modèle / portée | Porte isolée et preuve à conserver |
|---|---|
| SPAN Balanced FP16 b8f64, 720/1080 et impair | oracle FP32 crête 1, PSNR ≥55 dB par image, comparer RGB séparément ; M1 et autres optimisations ne doivent pas dégrader >0,5 dB par canal, max/p99 +10 % avec planchers .002/.0002 ; vrai clip + traits/aplats/isoluma ; `span_native/qualify_trt.py` et `span_concat_m1.py` après test |
| TemporalFix Light demi/full, fenêtre ≥ vrai | oracle sous-graphe FP32 min batch 45 dB (pic historique max(1,abs(ref))) et garde relative .5 dB / max+p99 +10 % mêmes planchers ; garder indices fenêtre/coupes et résultat RGB ; validation historique du fusionné contre graphe entier distincte (≥52 dB) |
| RIFE 4.25 et 4.22 Lite | rôles flot 0–15, masque 16–19 et features 20–51, min 50 dB pic historique par rôle, mêmes garde relative/max/p99, vérification encodages/réemploi ; chaîne fusionnée ≥50 dB versus graphe entier (témoin utile mais non indépendant), vrai .25/.75 et facteurs réellement utilisés, coupes/occlusions |
| DistilDRBA v2 Lite | bloc 2, SNR des 20 utilisés ≥50 dB, max flot/masque ≤0,0625 selon banc actuel + p99/NaN/Inf ; chaîne fusionnée ≥50 dB contre graphe entier des deux côtés du milieu, compléter FP32 indépendant et RGB en vraie séquence |
| GMFSS Union | garde native actuelle ≥45 dB pire sortie contre TensorRT (pas indépendant) ; oracle indépendant PyTorch/ORT CPU (`tools/gmfss/emul_pair_native.py`, `emul_mix_native.py`, `tools/bench/qualite/gmfss_instants.py`), vraies poses/occlusions et splats ; pas d'abaissement de garde ni promotion d'un nouveau chemin sans métrique/critère fixé avant essai |

Sources des seuils : `docs/span-native16.md`, `docs/rife-fusionne.md`, `docs/drba-fusionne.md`,
`docs/temporalfix.md` ; manifestes `lot3-tfix-bloc2-tuner`, `lot3-drba-bloc2-tuner`, `lot3-rife425...` ;
`reports/lot4-gmfss-qualification-guide.md`. Les mires et le corpus vidéo complet de
`tools/bench/qualite/seuils.json` appartiennent à une autre portée (ne pas substituer aux seuils des
blocs ni les relâcher). Export sans perte FFV1, PTS/format/couleur FFprobe, comparaison de chaque image
et captures exactes aux PTS communs, scintillement, netteté, panoramique, grand mouvement, draws tenus,
coupes, seek, HDR/SDR et dimensions impaires. Inspecter le GPU réel aussi avec Compute Sanitizer
(memcheck, race/sync/init selon noyau), compiler en conservant ptxas pour une nouvelle variante et
garder attestation ABI, formats, tactiques, appuis et pics VRAM. Un refus mérite son rapport.

Mesures : un seul essai ou builder TRT sur la carte à la fois ; mêmes paramètres de puissance,
résolution, écran/Hz, modèle et chemin (vérifié dans le journal), deux chauffes puis au moins trois
ABBA (6 par côté), intervalles p50/p95/p99, GPU isolé → consommateur → lecture complète. Mesure de
première image à froid séparée, cache chaud pour cadence. Arrêt si route ou précision différente,
PTS de séquence non concordants, retour écran incomplet ou garde de qualité refusée. Pour répéter
Lot 2 sous Linux, `tools/bench/nvidia_ablation_e2e.py` est dédié à Wayland ; sous Windows reprendre
ses commandes et facteurs, pas son assertion du sidecar Wayland. Préparer les mêmes `play.toml` et
`settings.toml` isolés (moteur préféré CUDA ou TRT selon cas), debug + cache-only, sorties SDR fixes
ou HDR dans une autre matrice. Exemple de **commande de mesure**, paramètres à remplir des chemins
du clip et modèle de la recette réelle et profil chaud (même A/B) :

```text
kirari[.exe] play CLIP --debug --mute --no-resume --data-dir=REGLAGES_ISOLES
    --start=220 --seconds=45 --window=1280x720 --work-height=1080 --model=SPAN.onnx
    --rife=7 --motion=rife --rife-model=RIFE425.onnx --trt-cache-only --sdr
    --present=auto --stats=PASS.tsv --bench-out=PASS.toml
```

Pour GMFSS/TFix/DRBA utiliser les options documentées et réglages propres de leurs bancs, jamais
changer toute la recette en une fois. Garder commande exacte, returncode, logs et TSV bruts par passage.

### Retour réel Windows, pas `present()`

Le niveau effectif est le journal et colonne `level`, pas `--present=auto` demandé (`present_level.h`,
`placebo_feedback.cpp`, `present_stats.cpp`).

- Wayland : joindre `stats.tsv.present_id` des `fresh=1` à `stats.screen.tsv.seq`, date positive
  `presented_us`. Écartés/datation absente sont distincts ; refresh_ns=0 ne prouve pas de fréquence.
- `timing` / `timing-absolute` (Vulkan si disponible, notamment Windows) : joindre **`feedback_id`**
  aux anciens `present_id` des lignes neuves, date `visible_us>0`, dédupliquer. Le retour de la ligne
  actuelle concerne souvent une autre présentation ; ne pas le compter comme son PTS. Le code date
  le premier pixel visible si offert, sinon le premier pixel **sorti** : préciser lequel dans le log
  des capacités, ne pas écrire « photons effectivement vus ». Couverture des retours ≥90 %, dates et
  PTS de la fenêtre souhaitée, intervalle entre dates réellement confirmées ; les retours multiples
  entre deux lectures du TSV peuvent être perdus dans ce format, donc la couverture est une borne.
- `wait`: `vkWaitForPresent2KHR(... timeout=0)` confirme l'achèvement, mais `visible_us` **date le
  sondage hôte** (`accept(..., false)`). Compter confirmations identifiées, ne pas qualifier p95/p99
  de présentation ni débit réellement visible à partir de leur espacement.
- `open`: zéro retour, `host_us`/`interval_us` décrivent la soumission, pas la présence. Si Windows
  ne permet pas le niveau daté, garder la mesure fonctionnelle/submit, marquer cadence visible inconnue.
  Une trace indépendante de présentation (ETW/DWM/outil local autorisé) ne peut être utilisée que si
  elle relie exactement les identifiants ou événements aux PTS et distingue les abandons ; sinon elle
  confirme au mieux un débit agrégé non attribué. Pas de remplacement par le taux de rafraîchissement.

Le même débit/PTS est évalué aux deux variantes (bounds ±100ms entre passages, recouvrement exact
≥90 % du plus petit ensemble de PTS confirmés, Hz réel documenté). Dans `wait/open` conserver le
témoignage de secours et l'absence de qualité de mesure, jamais considérer une soumission comme une
confirmation. Aucun résultat Windows ou Ampere/Blackwell déduit de l'Ada Linux.

## 4. Inventaire local et index des preuves

`tools/bench/nvidia_portable_evidence.py` (Python 3.11+) ne joue pas de séquence,
ne construit pas de plan, ne publie rien ; il relève aussi `kirari --version` (sortie CLI avant
l'ouverture du lecteur). Exemple **après** feu vert, depuis le vrai poste (scope réduit
si seulement SPAN est étudié, autres modèles restent non qualifiés) :

```sh
python tools/bench/nvidia_portable_evidence.py inventory --os linux --sm 86 --gpu-index 0 \
  --out CAMPAGNE/inventory.json --scope span-balanced \
  --file reader=.../kirari --file backend=.../kirari_backend_tensorrt.so \
  --file trtexec=.../trtexec --file cmake-cache=.../CMakeCache.txt \
  --file nvinfer=.../libnvinfer.so --file cuda-runtime=.../libcudart_static.a \
  --file model.span-balanced=.../SPAN.onnx --file clip=.../clip.mkv
```

Sous Windows : `--os windows --sm 120`, mêmes rôles avec `.exe/.dll`, archive `cudart_static.lib` qui
correspond à CMakeCache. Ajouter autant de `--file` que nécessaire (poids externes, dérivations, parser
ONNX, module Vulkan…). `inventory` écrit les commandes et codes de retour, GPU index/name/SM/UUID,
OS, CMake Release, versions, SHA et liste explicite des problèmes. Une erreur (absence de GPU, toolkit,
runtime, build ou fichier) retourne 1, pas un rapport favorable. Créer le dossier de sortie avant usage.

Placer dans CAMPAGNE uniquement journaux, rapports, reçus et artefacts partageables autorisés, sans
poids/vidéos volumineux non nécessaires, sans la clé privée de test ; ne rien envoyer à un service.
Pour figer les empreintes des preuves transférables, `seal` enregistre tous les fichiers explicitement
fournis (pas de devinette par nom, chemins relatifs au dossier). Exemples de rôles :

```sh
python tools/bench/nvidia_portable_evidence.py seal --bundle CAMPAGNE \
  --proof hardware.junit=hardware.junit.xml --proof runtime.loaded=lecture.log \
  --proof presentation.stats=passes/abba-a1.tsv \
  --proof presentation.log=passes/abba-a1.log \
  --proof presentation.screen=passes/abba-a1.screen.tsv \
  --proof cache.signed-cold=caches/signed.log \
  --proof cache.signed-cold=caches/signed.tsv \
  --proof cache.signed-cold=caches/signed.receipt.json \
  --proof cache.manifest=signed/plans.toml --proof cache.manifest=signed/plans.toml.sig \
  --proof quality.span-balanced.oracle=span/parity.json
python tools/bench/nvidia_portable_evidence.py check --bundle CAMPAGNE --out CAMPAGNE/check.json
```

L'exemple partiel échoue intentionnellement. Répéter `--proof` pour chaque fichier et chaque passage :
`hardware.junit`, `runtime.loaded`, `runtime.versions`, `display.mode`, `presentation.stats`, `presentation.log`, `presentation.screen` si
Wayland, `chain.abba`, `chain.lossless-export`, `chain.telemetry`, `interop.sanitizer`, `cache.manifest`,
`cache.<cas>` (noms du tableau), `quality.<modèle>.oracle`, `.inspector`, `.abba`. Pour chacun garder
commandes, exit codes, logs et résultats bruts. Un même fichier ne peut servir de preuve à deux rôles.
`seal` et `check` n'écrasent pas un ancien index. Le check vérifie SHA/taille, marqueurs de chargement
GPU/TRT, refus/import/reprise réels du cache, JUnit non vide et association IDs/PTS du retour réel ;
`wait/open` ou moins de 90 % de retour daté ne clôt pas la cadence. Tout résultat absent devient un
problème explicite, scope non exécuté reste non qualifié. Même un index complet vaut uniquement
`preuves-indexees-a-relire` et `qualified=false` : relire l'oracle et l'ABBA avant toute conclusion.
Ranger les TSV d'une même recette/clip/Hz dans le même répertoire, sans mélanger les groupes :
le contrôle compare leurs PTS confirmés deux à deux, déduplique les retours portant la même date et
distingue compte d'identifiants, débit et p50/p95/p99 **datés**. Il laisse ces derniers inconnus pour
`wait`/`open`. Le journal de même nom atteste le GPU et le niveau, le groupe formel exige au
moins 12 passages mesurés (trois ABBA) de niveau identique. Cela ne prouve pas à lui seul l'ordre ABBA.

Le reçu `runtime.versions` est un JSON séparé de la trace brute dont il est tiré. Champs numériques
`cuda_runtime`, `cuda_driver`, `trt_version`, `trt_build`, `headers_build` ; hash du fichier runtime
`library_sha256`, hash de l'archive cudart statique `cudart_sha256`, et `provenance` indiquant commande
exacte, journal et méthode. Ne pas les remplir par estimation. Le check compare versions à celles
du vrai CLI et hash au relevé ; conserver les sorties brutes et commandes dans le même rôle sous
forme annexe (indexer le JSON de reçu dans `runtime.versions` et les traces en `runtime.loaded`).

Chaque `cache.<cas>` doit aussi fournir son propre TSV de lecture (au moins deux PTS neufs), journal et
reçu JSON du banc, par exemple :

```json
{
  "case": "signed-cold",
  "completed": true,
  "builder_invocations": 0,
  "before": {},
  "after": {"aji-v3-<64 hex>.engine": "<SHA256 exact du plan local>"}
}
```

`before` et `after` sont les inventaires réels par nom local canonique et SHA-256 avant/après (ne pas
remplacer par une assertion manuelle de réussite) ; le compteur du constructeur est tiré du journal
et des fichiers de construction. Pour `wrong-class` et `wrong-os`, ajouter `plan_class` avec `name`,
`sm` (entier, ex. 86) et `os` du plan producteur, justifiés par la véritable source du paquet négatif.
Les cas négatifs doivent prouver un repli et zéro adoption. Le témoin local neuf, import et cache chaud
doivent contenir exactement les mêmes noms et octets. Le manifeste positif doit porter le tag exact du
lecteur, une signature hex de taille correcte et les mêmes SHA de plans ; cette vérification de forme
ne se substitue pas à l'authentification cryptographique par le lecteur.

**Vérifications CPU de l'outil** : `python -m unittest discover -s tools/bench -p test_nvidia_portable_evidence.py` (20 tests verts).
Les fixtures synthétiques interceptent tous les appels à la machine ; cas positifs (sans jamais
déclarer `qualified=true`) et négatifs de datation, cache, SHA, manifeste/tag, SM/OS, JUnit, reçus et
ABBA. Aucun de ces tests ne qualifie un vrai pilote ou GPU.

Fin de parcours : soumettre aux propriétaires uniquement la classe réellement qualifiée, les rapports
intermédiaires et les inconnues, puis refaire les contrôles de droits et de signature avant l'éventuel
lot distribué. Aucun nouveau défaut, repli supprimé ou plan signé de production à cette étape.
