# Couverture des optimisations NVIDIA de RIFE 4.25

Le relevé couvre RIFE 4.25 mouvement 1920 × 1088 avec une fenêtre vidéo de 1920 × 1080. Il vérifie les symboles démanglés, l’ordre, les dimensions de lancement et la couverture de chaque intervalle pour **502 nœuds CUDA sur six captures**. Le module de la capture a pour empreinte `1408bf9c…`. Les fichiers CUDA actuels ont leurs propres empreintes dans le reçu. Les plans TensorRT opaques sont rattachés par leurs graphes source. [Inventaire vérifié](raw-verified.json) · [Partitions et captures d’origine](../../graph-recipe-probe/rife-replay/rife-425-replay-v1.json)

Les graphes 0 et 1 servent de témoins TensorRT, avec 107 nœuds chacun et deux encodages. Le graphe hybride 2 a 76 nœuds et deux encodages. Le graphe 4 en a 68 et garde les deux encodages. Les graphes 5 et 6 en ont 72 et réutilisent B en A pour n’encoder que la nouvelle B. Les six démarrent au bloc 0. Le total décompte les occurrences de lancement et les variantes, avec des opérations communes qui réapparaissent dans plusieurs graphes.

## Convolutions et frontières sur le GPU Kirari

| Frontière | CUDA dans le graphe hybride 2 | Couverture Slang et NCNN |
|---|---|---|
| Entrée de E | RGB FP16 planaire lu par le premier `compact_encoder_kernel<1,true>`. Charge locale du RGB sans canaux inutiles dans les fragments, sommes FP32 | **Fonctionnel NCNN.** Le pont Slang présente une vue FP32 de chaque RGB. La lecture compacte et son premier calcul fusionné restent à porter. |
| E, corps et sortie | Deux Conv 16→16 à pas 1 suivies d’une transposée compacte 16→4. Convolution 3×3 dans les trois premiers opérateurs, transposée 4×4 à pas 2 sans prises nulles. Sortie 4 plans FP16 | **Fonctionnel NCNN.** Poids promus exactement en FP32, même sous-graphe et réutilisation par image. Le pavage compact, les arrondis internes CUDA et le retour direct dans les 4 plans FP16 restent à reproduire. |
| Entrée du bloc 0 | `fused_entry<true>`, réduction des deux RGB et encodages, concaténation de 15 canaux, instant scalaire, format physique CUDA HWC8 | **Équivalent Slang de la frontière.** La sonde entrée a passé ses comparaisons bit à bit. Le rejeu NCNN utilise sa vue FP32 avec le même arrondi de frontière. Le stockage physique du graphe est propre à NCNN. |
| B0 | 15 → 96 → 192, huit résiduels C192, transposée 192→52. 11 nœuds TensorRT FP16 et tactiques GEMM implicites | **Fonctionnel NCNN.** Convolutions et épilogues du sous-graphe actifs sur GPU. Les tactiques, le pavage et la précision interne TensorRT n’ont pas d’équivalent optimisé attesté. |
| B1 | 28 → 64 → 128, huit résiduels C128, transposée 128→52. 11 nœuds TensorRT FP16 | **Fonctionnel NCNN.** Même statut que B0, sur ses propres formes et poids. |
| B2 | 28 → 48 → 96, huit résiduels C96, transposée 96→52. 21 nœuds TensorRT FP16 avec épilogues séparés selon la tactique | **Fonctionnel NCNN.** Graphe exact au niveau opérateurs. Il reste à qualifier une recette portable par forme en FP16 et à comparer fusion et reformats. |
| `glue1`, `glue2` | Un noyau CUDA chacun accumule le flot, remonte masque et caractéristiques, déforme RGB et encodages et remplit X. Variantes planaires et groupées | **Équivalent Slang fonctionnel.** Branche grille en unités pixel et arrondis FP16 repris. La paire réelle est vérifiée contre le moteur CUDA complet. L’équivalence de pavage et de débit reste ouverte. |
| B3 et `glue3` | Nœud 54 `glue_conv_kernel` fusionne le warp d’entrée et la première Conv 3×3 pas 2 (28→32). Conv suivante 32→64, huit résiduels C64, corps mixte et tête transposée FP32 64→52 | **Fonctionnel Slang + NCNN.** La colle prépare X et NCNN le lit dans un autre dispatch. Il faut encore porter la fusion qui évite X et les modes de sommes et de tuilage natifs. |
| B4 et `glue4` | Nœud 65 colle étagée et Conv 28→16, 66 Conv 16→32, 67–74 huit résiduels C32 résidents, 75 transposée 32→20 utiles et sortie flot/masque fusionnées. Sommes FP16 | **Fonctionnel Slang + NCNN dans le lecteur.** En sonde séparée, le nœud 66 et les huit résiduels Slang coopératifs reproduisent exactement le CUDA sur 37 601 280 mots FP16 et alimentent la tête compacte. Flot exact et 30 mots de masque à 1 ULP. La colle et la convolution 28→16 du nœud 65, le chronométrage et le raccord au lecteur restent ouverts. [Rejeu du nœud 66](../../kirari-bake/rife-capture-bridge/b4-native-stride2/README.md) |
| Finition mouvement indépendante | La voie TensorRT calcule Y puis `fused_finish` lit les 20 canaux utiles. La voie hybride l’intègre au nœud 75 | **Équivalent Slang de la finition séparée.** Flot exact et masque à un pas FP16 au plus pour la référence de cette étape sur GPU. La fusion avec la transposée et la suppression du trafic de Y restent à faire. |

Au 1/12, le rejeu Slang + NCNN a tourné sur le périphérique Kirari. Les sorties de cache et de recalcul sont bit à bit égales. À entrée Nia identique, la chaîne complète donne une erreur moyenne de 0,000182 pixel sur le flot et de 0,001159 sur le masque face au témoin CUDA/TensorRT. Ces chiffres qualifient cette paire et la chaîne fonctionnelle. Les optimisations de convolution détaillées ci-dessus ont leur propre qualification. [Frontières, mesures et reçus](../../kirari-bake/rife-capture-bridge/README.md) · [Entrée Slang](../../kirari-bake/rife-entry/README.md)

## Variantes d’exécution et après le réseau

| Optimisation ou variante | État du port Slang et NCNN |
|---|---|
| `Both`, `None`, `Second` et bascule du slot B→A sans copie | **Équivalent fonctionnel vérifié** en rejeu NCNN. Les indices d’encodage sont conservés sans copie de l’encodage B, avec deux, zéro ou un nouveau calcul sur les trois cas. Les clés et invalidations de la session de lecture restent à valider sur le port. |
| Reprise au bloc 2, uniquement sur paire autorisée et même arène intacte | **Absente du rejeu NCNN.** La preuve Vulkan B2 historique utilise un autre moteur et 138 assertions incluant cette reprise. Le graphe CUDA des 502 nœuds n’inclut pas cette variante. |
| Capture du graphe entier et clés du registre | **Fonctionnel au niveau soumission.** Le rejeu exécute les étapes dans un même `VkCompute`. Il reste à réutiliser un command buffer au lieu de réenregistrer le calcul, avec la bonne clé des vues, fenêtre, route, génération de l’arène et encodages. |
| Mode direct en cas de refus, captures TensorRT des seuls blocs et capture à une ou plusieurs voies | **Non reproduit comme stratégie NCNN qualifiée.** Le code actuel garde ces possibilités côté NVIDIA. Le mode TensorRT partitionné exclut la voie native et sépare encodeur et fin de la capture. L’ordre asynchrone Vulkan est vérifié sur sonde indépendante. |
| Arène partagée avec SPAN, fenêtres, anticipation sous contraintes, invalidation scène/seek/repli | **Partiel.** Les dispositions et le réemploi des vues sont exercés sur sonde, avec timelines asynchrones. Le lecteur doit encore montrer la durée de vie du dernier consommateur sur la vraie chaîne RIFE nouvelle. |
| HWC8 CUDA, plans compactés, poids mis en paquet, sommes F16/mixte/F32 | **Frontières couvertes, stratégies internes distinctes.** NCNN utilise un empaquetage et des sommes qualifiés séparément. Un port des optimisations doit mesurer les reformats et garder les arrondis sensibles. |
| `L2 keep`, `warp-l2`, choix du noyau à l’architecture, `split-K`, prélecture des poids et ResConv C64 en flux | **Absence d’équivalent Slang qualifié.** Ce sont des options et familles CUDA de la source actuelle. Leur activation ne peut pas se déduire du seul nombre de nœuds de ces captures. |
| Warp exact bilinéaire à l’instant, matrice flot/masque et sortie FP16 | **Équivalent Slang exécuté.** La sonde obtient les sorties exactes de l’oracle à champs identiques en 1080p et 4K. Sur son chemin direct, les tampons restent sur GPU. |
| Warp Catmull-Rom, modes du milieu et poses, pan, textures, warp avec calques, choix de slot direct | **Pas de couverture exhaustive.** Le port vérifié du warp bilinéaire se limite à l’instant et à ses entrées observées. Les modes d’échantillonnage et d’affichage actifs se qualifient chacun. Le profil de Tatoub demande le warp cubique et la conservation des poses. |

[Reprise Vulkan B2 historique](../../graph-recipe-probe/rife-replay/README.md) · [Warp final couvert](../../kirari-bake/rife-capture-bridge/final-motion-warp/README.md) · [Sélection et clés CUDA](../../../../src/gpu/cuda/backend/rife_fused_engine.cpp#L470)

## Différences entre archive et source actuelle

La famille `glue_staged` existe dans le code actuel, mais ses paramètres de template ont changé depuis le nœud 65 de l’archive. La famille `resident_residual_kernel` des nœuds 67–74 est dans la source figée de la campagne et absente du code actuel. Le code courant conserve la transposée compacte de fin et ajoute une mise en commun des quatre phases pour la forme C32 FP16 admissible. Les verdicts et chronos de la capture doivent rester reliés à leur binaire. [Colle CUDA actuelle](../../../../src/gpu/cuda/backend/rife_native_glue.cu#L377) · [Fin CUDA actuelle](../../../../src/gpu/cuda/backend/rife_native_finish.cu#L48)

## Étape exécutable prioritaire

Porter le nœud 75 séparément, depuis `/block4/lastconv/lastconv.0/ConvTranspose` et ses poids `[32,52,4,4]`. Le corps B4 fournit `[1,32,272,480]`. La transposée à pas 2 donne une grille `544 × 960`. Pour chaque point elle alimente seulement **20 valeurs**, quatre parités de flot et de logit, aussitôt converties en `[1,4,1088,1920]` et `[1,1,1088,1920]`. Le nœud archivé est `finish_conv_kernel<32,2,kF16>`, grille `15 × 34 × 4`, 128 threads, 23 760 octets de mémoire partagée. Il élimine environ 58,5 Mo de Y HWC56 en FP16 par passage, avant de compter sa relecture. Le gain en millisecondes reste à mesurer.

Le test minimal établit l’oracle sur le même résultat de corps et le même X de flot accumulé. D’abord comparer les 20 voies de la transposée tronquée à l’ONNX FP32, puis reproduire l’arrondi de chaque sortie de Y avant la fin. Comparer les flots et masques du vrai nœud CUDA sur la même activation, y compris les quatre parités à la bordure et le masque proche de saturation. Ensuite remplacer le dernier dispatch de NCNN et le dispatch Slang de finition dans le rejeu du lecteur. Mesurer le trafic évité, les temps de B4 et la cadence sans téléchargement intermédiaire. Les matrices coopératives restent une variante à tester sur un périphérique qui les a réellement activées. [Dimensions des poids et lancements](raw-verified.json)

Reproduction CPU de l’inventaire depuis la racine du dépôt.

```bash
python -B reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/rife-coverage/inventory.py
```
