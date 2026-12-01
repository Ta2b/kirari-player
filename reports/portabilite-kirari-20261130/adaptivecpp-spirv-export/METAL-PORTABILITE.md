# Portabilité Metal — preuve de génération CPU, aucun GPU Apple

À la demande de Tatoub de distinguer la portée de chaque technologie, nous avons testé les **trois shaders exacts** déjà qualifiés sur RTX, sans modifier Kirari ni installer un runtime système. Ce n'est ni une compilation Metal avec Xcode ni un essai d'exécution sur Apple.

## SPIR-V → MSL

Paquet officiel Arch Linux extra `spirv-cross-1.4.363.0-1-x86_64.pkg.tar.zst`, SHA256 `f551c21362a747d4df34633057a7a75c8205e75d5bf2eefc965133f818978351` comparé au SHA de la base pacman locale ; extrait uniquement le CLI exact dans `build/chantier-nvidia/portable-toolchains-v1/spirv-cross-1.4.363-v1/`. Binaire SHA `10edd080e55afd6d63f383da57bcaed2718d09fb192078a7695413d263d2f656`, liens dynamiques système ordinaires. Aucun package système installé. Commande pour les trois entrées : `spirv-cross SHADER --msl --msl-version 20300 --output OUT.metal`.

| Shader source | Résultat MSL | Interface observée |
|---|---|---|
| SYCL logique main, SHA b57c6dcd… | exit0, 149 lignes, SHA245ba294… | main0, buffers 0/1 + constants 2, `ulong` (Int64), `half` |
| Slang SPIR-V exact ccafc1fc… | exit0, 59 lignes, SHAbb76ef23… | main0, 3 buffers, packed uint |
| MLIR SPIR-V réel 07f7a2eb… | exit0, 34 lignes, SHAdb9b552b… | pool, 2 buffers, forme fixe |

Les trois sorties MSL textuelles sont donc générables à partir des SPIR-V exacts dans cet environnement. Elles demandent leur ABI Metal propre (buffers, constants, threadgroup), un compilateur Apple et la qualification des capacités/arrondis. Aucun temps ni exactitude Metal n'est annoncé. MoltenVK peut faire cette transformation en conservant l'API Vulkan ; un backend Metal **natif** doit encore commander les dispatchs via `MTLCommandBuffer` et gérer ressources/interop/cadence. [SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross), [MoltenVK](https://github.com/KhronosGroup/MoltenVK/blob/main/Docs/MoltenVK_Runtime_UserGuide.md).

## Slang → MSL natif, contre-exemple et adaptation minimale

Le [harnais compiler-only](slang_msl_probe.cpp) utilise la bibliothèque Slang 2026.12 déjà présente, target `SLANG_METAL`, aucun device. Sur la source originale `pool.slang` (SHA `14e028a092e04885b2d1b8917eb27cff81e04ee9e192031e10a30a17432ac106`), génération directe **rouge** : `spirv_asm` avec `UnpackHalf2x16` est une instruction spécifique Vulkan, opcode non implémenté lors de l'émission MSL. Une copie privée avec seulement les deux helpers pack/unpack remplacés par `f16tof32`/`f32tof16` portables émet ensuite 2701 octets MSL, exit0, `main_0` et trois buffers. Pas de preuve de parité ou de performance de cette variante sur Metal, aucune modification source produit. Les traces exactes et fichiers `.metal` sont dans `msl-probe/`.

Cela confirme la raison de garder Slang sans en promettre une universalité absolue : son langage possède une cible MSL directe, mais du code utilisant du SPIR-V inline doit encore passer par une voie de compilation dédiée ou une adaptation. [Cibles Slang](https://shader-slang.org/slang/user-guide/targets), [AdaptiveCpp Metal expérimental](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/develop/doc/install-metal.md). Les trois chaînes Vulkan ne contiennent aucune dépendance GPU NVIDIA dans leur code shader, mais les capacités Vulkan des GPU AMD/Intel et la fidélité réelle restent à vérifier sur matériel et drivers cibles.

## Conditions précises pour AMD/Intel sous Vulkan

Les capacités SPIR-V constatées par `spirv-dis` concernent les **trois shaders exacts** du comparatif, pas toutes les sorties de chaque compilateur :

| Sortie | `OpCapability` | Condition de déploiement |
|---|---|---|
| Slang packed | Shader | Calcul Vulkan cœur, stockage uint32 et pack/unpack ; témoin de repli large |
| SYCL logique | Shader, Float16, Int64, Int16 | `shaderFloat16`, `shaderInt64`, `shaderInt16` activés et ABI descripteurs ; aucune extension NVIDIA ni BDA |
| MLIR | Shader, Float16, StorageBuffer16BitAccess | `shaderFloat16`, `storageBuffer16BitAccess` activés ; forme fixe exacte |

Le fait de posséder un GPU AMD n'implique pas que tous ces bits soient supportés/activés. Le vrai Recorder RC11 a exécuté le SYCL logique sur RTX avec un VkDevice adopté qui active explicitement Int64 ; son contexte de production n'active pas encore ce bit. La garde et le repli packed restent obligatoires. Aucun runtime de traduction à installer chez le lecteur si on distribue les shaders précompilés. Aucun AMD/Intel physique disponible ici, aucune garantie de performance ou fidélité sur ces matériels.
