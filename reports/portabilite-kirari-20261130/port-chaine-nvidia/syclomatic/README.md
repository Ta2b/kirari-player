# Convolutions isolées avec SYCLomatic

Sur les 624 nœuds ONNX à formes fixes, une référence CUDA scalaire NCHW a été écrite pour les opérateurs Conv et ConvTranspose. SYCLomatic 21.0.0 en a émis le SYCL. La sortie brute a compilé sous DPC++ 2026.2.0. AdaptiveCpp a compilé et exécuté la même arithmétique après deux changements d’interface, la suppression d’un en-tête DPCT inutilisé et le remplacement de son alias de file par `sycl::queue*`.

| Vérification | Mesure |
|---|---:|
| Nœuds, avec poids et biais ONNX vérifiés par SHA-256 | 624 |
| Conv / ConvTranspose | 593 / 31 |
| Signatures fixes distinctes | 134 |
| Valeurs sur les formes originales, avec entrées synthétiques générées à la lecture | 4 992 |
| Valeurs intégrales sur deux petits cas synthétiques, avec une entrée contiguë | 1 632 |
| Différences bit à bit / valeurs non finies | 0 / 0 |

L’oracle NumPy énumère indépendamment les indices des taps. Pour ConvTranspose, il énumère les contributions dans le sens entrée→sortie. La transformation travaille en FP32, avec arrondi final FP16 là où le graphe le demande. Cette mesure CPU échantillonne chaque nœud et ne couvre pas toutes les sorties à la résolution de lecture. La compilation NVCC du CUDA de référence pour sm_89 déclare 40 registres, aucun spill et aucun octet de stack. [Reçu CPU](reference/cpu-receipt.json), [journal ptxas](reference/nvcc.log).

Le même programme AdaptiveCpp compilé a livré son image LLVM embarquée au démarrage CPU. Le traducteur hors ligne AdaptiveCpp a produit [le SPIR-V Vulkan BDA](reference/convolution.vulkan.spv). L’IR préparé par le traducteur, repassé à clspv sans mémoire physique, a aussi donné [le SPIR-V Vulkan par descripteurs](reference/convolution.logical-main.spv) à entrée unique `main`. Les deux passent `spirv-val --target-env vulkan1.2`. Le shader logique réclame Int64 et Int8, avec quatre SSBO FP32 et une taille locale fixe 64×1×1. L’exécution de ces shaders et leur raccordement au moteur restent à mesurer.

Les essais distincts de migration des vraies unités CUDA Kirari couvrent SPAN FP16/FP8, RIFE, TemporalFix, DRBA et GMFSS, dont GMFlow. SYCLomatic a émis du texte pour ces unités. La traduction brute a échoué à la compilation DPC++ et AdaptiveCpp. DPC++ trouve notamment `surf2Dwrite`, `__cvta_generic_to_shared`, des fragments dont les types ont changé et les appels CUTLASS laissés dans le code. AdaptiveCpp s’arrête d’abord sur un en-tête attendu par la bibliothèque de compatibilité DPCT. [Reçus de la campagne](production/portable-options/receipt.json), [unités fusionnées supplémentaires](production/specializations/receipt.json). La référence scalaire n’utilise ni les poids repaquetés des noyaux natifs, ni les fusions, ni la cadence du lecteur.

## ABI Vulkan de la référence

L’entrée logique `main` présente quatre SSBO set 0, dans l’ordre activation, poids, biais, sortie, et un pas de 4 octets par valeur. Les entrées FP16 sont promues en FP32 avant envoi et le shader applique l’arrondi de sortie demandé. Le chemin par descripteurs demande un tampon d’entrée valide. La branche d’entrée procédurale utilisée par le test CPU est éliminée dans le SPIR-V logique.

Les push constants contiennent les 19 entiers du champ `push_constants` du reçu GLSL/Slang, dans le même ordre aux offsets 0–72, puis `start` à 76, `count` à 80 et quatre octets de bourrage à zéro. Le dispatch est `((count + 63) / 64, 1, 1)`. Le shader lit la coordonnée NCHW linéaire `start + lane` et écrit la sortie à `lane` dans la vue de sortie. Au minimum garanti de 65 535 groupes X, 280 profils nécessitent plusieurs dispatches. Le plus grand tenseur d’entrée ou de sortie réclame 566 231 040 octets dans ce format FP32. Un consommateur doit vérifier les limites de son appareil et l’alignement de chaque vue. [Réflexion SPIR-V](reference/convolution.logical-main.reflection.csv), [preuve de renommage](reference/normalize-entry.json).

Le shader physique utilise quatre adresses de tampon 64 bits, suivies du même bloc de paramètres, dans une plage de 120 octets pour l’entrée sans offset. La taille locale est réglée par constantes de spécialisation dans le binaire physique initial. Le shader à descripteurs fixe cette taille à la compilation. L’activation des capacités sur le VkDevice et la gestion des vues, des barrières et de la durée de vie restent nécessaires pour le lecteur.

## Reproduction et premier port natif

`bash reproduce.sh reference` relance la migration, les compilations, les 624 vérifications CPU et l’export hors ligne. `python production/migrate.py --portable-options` relance les essais sur les unités de production, et `--additional` sélectionne les unités fusionnées supplémentaires. Les dépendances sont les outils installés par le chantier. Les isolats ONNX demeurent dans `build/chantier-nvidia/port-convolutions-fixed-v1`.

Le [port manuel d’une tuile du RIFE natif](manual-rife/README.md) réutilise le chargement et l’accumulation du lecteur, avec remplacement explicite des primitives spécifiques CUDA. Il concorde exactement sur 6 144 sorties synthétiques en FP32 sur CPU et compile vers Vulkan logique et physique hors ligne. Les déclinaisons restantes et le raccordement au lecteur sont des tâches distinctes.
