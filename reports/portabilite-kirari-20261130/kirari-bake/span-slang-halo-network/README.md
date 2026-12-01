# HALO Slang C1/C2 dans le graphe Vulkan SPAN

La sonde utilise le moteur `NetEngine` du lecteur et conserve les 36 dispatchs de l'artefact, le plan d'arène, les alias, les blobs de poids, les groupes et les autres noyaux du graphe. Elle passe par `NetEngineOptions::specialize`, qui remplace le SPIR-V de C1/C2 uniquement dans un processus privé. Les descripteurs du shader de substitution gardent les bindings stock 0 (entrée), 1 (poids), 2 (biais) et 5 (sortie). Les bindings factices 3 et 4 restent dans le layout. Les constantes stock sont remplacées par les dimensions et, pour les variantes stridées, les pas de pixels. [Contrat C++](replay.cpp)

## Deux témoins à précision égale

| Bras | Stock de référence | Substitution |
|---|---|---|
| `f32` | `b29b2451673ccf33`, HALO `coopmat 4,8,0,0,1` | Slang FP16 stockage, accumulateurs FP32 |
| `acc16` | `f2a1ce6498adc70f`, HALO `coopmat_acc16 4,8,0,0,1` | Slang FP16 stockage et accumulation, élargissement coopératif FP32, clamp à ±60 000 avant biais et ReLU |

Le plan `acc16` est celui relevé par le journal lecteur du profil référence. Les 32,208 ms désignent la médiane existante du rôle agrandissement dans le lecteur. Le test résident ci-dessous mesure le graphe seul de l'envoi à la fin GPU et fournira un A/B apparié. La preuve GPU précédente, C1 puis C1→C2 en 960×540, concerne le HALO à sommes FP32 et donne +7,5 à +9,3 % de latence sur C1. Elle ne s'applique pas au nouveau module acc16. [Microbanc FP32](../span-slang-halo-direct/results-rtx.json), [mesures du lecteur](../../../../build/kirari-bake/vulkan-shared-models-qualification-v1/host-qualification-metrics-v1.json).

Les deux plans conservent TM4, huit sous-groupes de 32, fenêtre 16×32, groupe de 256 fils, filtre direct par tranches CI16 et grille 60×17×1. Depuis le HALO qualifié, le module acc16 change le type de l'accumulateur et applique l'épilogue stock. L'élargissement garde la fenêtre C FP32 de 8 192 octets. La borne ±60 000 s'applique après le chargement de cette fenêtre, avant le biais. Le résultat bit à bit sur le plan acc16 figure ci-dessous.

Les trois niveaux d'essai sont `b3`, deux convolutions sur vues denses, `dense`, douze, et `all`, les seize. Pour `all`, quatre dispatchs emploient des tranches de 64 canaux dans l'alias Concat de pas 256. B1/C1 et B2/C1 les lisent. B8/C1 écrit dans la tranche au décalage 384 octets et B8/C2 la relit. Le moteur garde le descripteur déjà décalé à l'origine de la tranche. Le shader avance de 256 demi-flottants entre pixels et traite seulement les 64 canaux locaux. Aucun reformat ne s'intercale. Le prévol résout la racine 105 et vérifie, pour chaque tranche stridée, le dernier demi-flottant accessible selon son offset.

## Construction et prévol

```bash
r=reports/portabilite-kirari-20261130/kirari-bake
d="$r/span-slang-halo-network"
b=build/kirari-bake/span-slang-halo-network
py="$HOME/.local/share/kirari-modelopt/venv/bin/python"

python3 -B "$d/prepare_stride.py" build/rd-slang/usr/bin/slangc \
  build/kirari-bake/span-slang-halo-direct/halo-relu.spv "$b"
python3 -B "$d/build.py" build/kirari-bake/vulkan-shared-models-release "$b"
"$py" -B "$d/run_locked.py" --cpu-plan --precision acc16 all "$b/new-cpu-plan"
```

Le backend Vulkan du lecteur active `StorageBuffer16BitAccess`. Les shaders emploient des SSBO et l'assemblage remplace uniquement la déclaration Slang plus large, `UniformAndStorageBuffer16BitAccess`. Le désassemblage du module dense réassemblé confirme la même suite d'instructions et les mêmes identifiants. `spirv-val` valide les trois modules et le C++ compile avec les avertissements fatals du build stock. Le contrôle acc16 confirme les seize MMA statiques à accumulateur FP16 et les seize élargissements matriciels FP32.

Le prévol CPU des deux artefacts refait leurs 36 dispatchs à l'identique, inspecte le catalogue SPIR-V et vérifie les poids, biais, vues et alias des substitutions. Il exécute aussi le callback sur la copie CPU et vérifie 2, 12 et 16 substitutions, sans modification des bindings, groupes, sous-groupes ou des dispatchs hors C1/C2. Le profil de prévol est synthétique. Le rejeu GPU appelle `verify_artifact` avec le vrai profil avant construction du moteur. L'artefact acc16 porte déjà la clé du pilote 620.73.04. L'artefact FP32 historique peut être vérifié contre le profil actuel par un changement en mémoire de la seule clé de pilote, après contrôle de la RTX Ada. Tout écart de shader ou de dispatch est refusé. [Reçus CPU](cpu-evidence.json)

## Qualification RTX et mesure

Sur le créneau du coordinateur, exécuter d'abord la petite substitution dans le réseau complet. Le wrapper tient les deux verrous existants et applique la garde graphique Kirari. Les deux bras emploient le même cache stock en lecture seule et la même entrée NCHW FP16 authentifiée. Chacun fait deux rejeux après poison, vérifie la finitude, l'entrée et la réutilisation de l'enregistrement. Les sorties RGB 4K doivent être exactes entre bras. Le témoin est aussi comparé à l'oracle FP32 indépendant de même provenance.

```bash
"$py" -B "$d/run_locked.py" --local-authorized --precision acc16 b3 "$b/rtx-acc16-b3"
"$py" -B "$d/run_locked.py" --local-authorized --precision acc16 all "$b/rtx-acc16-all"
"$py" -B "$d/run_locked.py" --local-authorized --precision acc16 all "$b/rtx-acc16-all-abba" \
  --timing-after "$b/rtx-acc16-all/qualification.json"
```

L'ABBA exige un reçu exact du même binaire, du même plan, de la même entrée et du même module. Le temps de service résident est mesuré sans les copies. L'admission GPU de la variante acc16 inclut les quatre vues stridées. Une variante future plus rapide doit encore être mesurée en lecture et conserver le seuil de fidélité du backend sur plusieurs images. La production garde sa sélection actuelle.

## Résultat RTX sur le plan acc16 du lecteur

Les deux substitutions B3 et les seize substitutions, dont les quatre accès stridés, produisent 24 883 200 mots FP16 identiques au stock pour l'image 4K. Les sorties répétées sont finies, l'entrée et l'enregistrement réutilisé sont validés. Le SHA-256 commun est `ecc7fed7614bf31d5ab1a3ca09d9f37a72fb9a7c664c101c7e4d352f80de0bfe`. L'oracle FP32 indépendant donne 75,45 / 78,80 / 74,32 dB par canal, une MAE de 0,000101394 et un max absolu de 0,00370526.

| Passage ABBA, résident | P50 du graphe entier |
|---|---:|
| A Vulkan stock | 23,53420 ms |
| B seize C1/C2 Slang | 26,58155 ms |
| B seize C1/C2 Slang | 27,66440 ms |
| A Vulkan stock | 25,65565 ms |

Les deux appariements donnent +12,95 % et +7,83 % en service résident. Le HALO Slang acc16 remplace les seize C1/C2 à sortie identique sur ce cas. Le HALO Vulkan stock reste le meilleur bras sur RTX. Vingt dispatchs de ce rejeu utilisent le code Vulkan de référence. La mesure ne couvre ni les ressources d'un autre GPU ni le rendu et la cadence du lecteur. [Qualifications et ABBA](results-rtx.json).
