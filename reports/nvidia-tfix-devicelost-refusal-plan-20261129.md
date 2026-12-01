# TemporalFix : refus d'appareil perdu au chargement (P1 distinct)

Audit statique 29/11, **aucun patch TFix appliqué**. Le défaut de propagation est indépendant des capsules et ne nécessite pas de changer un seuil de qualité : il faut néanmoins fermer les frontières de durée de vie lors de l'intégration TFix.

## Preuve de source

`src/gpu/cuda/backend/tensorrt_tfix_fused.cpp:148–166` : la lambda `try_native` appelle `engine.try_native(...)`, journalise le succès ou un avertissement `TemporalFix natif refusé, TensorRT garde l'étage: ...`, puis rend `void`, sans distinguer `RefusalCode::DeviceLost`. Les deux chemins encodeur et fenêtre rendent ensuite leur moteur au lecteur. La source `src/gpu/cuda/backend/tfix_fused_native.cpp::failed` (vers ligne 123) transforme de plus **tout** `cudaError_t` en `VendorCallFailed` après `cudaGetLastError` ; un code collant explicite comme `cudaErrorIllegalAddress` devrait être `DeviceLost`.

Il s'agit d'un bug démontrable par inspection : si l'essai rend `DeviceLost`, le chargeur réussit toujours (sauf exception non liée). Le runtime CUDA documente qu'un contexte perdu ne peut continuer. Nous n'avons pas provoqué de perte matérielle, aucun résultat GPU n'est revendiqué.

## Correctif minimal séparé à enchaîner (après DRBA, sans seuil ni poids)

1. `failed` doit rendre `cuda_refusal` sur un code collant **avant** de lire l'erreur en attente ; pour noncollant, lire `clear_error` et rendre `lost_refusal` si nécessaire, sinon `cuda_refusal(error, operation)` avec le point précis. Même contrat que RIFE/DRBA.
2. Faire retourner à la lambda chargeur `std::expected<void,Refusal>` ; un échec `!may_fallback(refusal.code, drain_clean)` est remonté, et les deux appels encodeur et fenêtre vérifient le résultat avant de déplacer l'engine. À cette correction isolée, `drain_clean=true` seulement si aucune erreur de drain n'est connue ; la migration TFix introduira `engine.trial_clean()` (ne pas prétendre que ce seul changement prouve la fin du GPU).
3. Les chemins `back_to_trt` ne peuvent écraser un DeviceLost de calcul par un refus ordinaire de nettoyage : fusionner les deux refus avec priorité DeviceLost et diagnostics des deux. Certains retours actuels ignorent un refus de `use_native`/`back_to_trt`. À intégrer avec la garde de Scratch et les frontières arène/réseau du lot TFix, pas une correction cosmétique simultanée de DRBA.

## Test RED→GREEN prévu

Le contrat pur `fused_trial_refusal.h` préparé avec DRBA possède déjà ses tests CPU GREEN 3 cas/18 assertions (initial DeviceLost + refus local de drain, DeviceLost apporté par drain, move-only succès, `may_fallback`). Programmer au niveau du chargeur TFix une couture avec faux résultat de native trial, sans créer de contexte CUDA :

| Résultat essai | Drain | Résultat chargeur attendu |
|---|---|---|
| succès | propre | moteur natif si verdict le garde |
| `FormatUnsupported` (qualité/gain) | propre | avertissement et même moteur TRT |
| `DeviceLost` | propre ou non | **refus DeviceLost**, aucun moteur |
| `VendorCallFailed` ou qualité | non propre avec preuve de fin | refus moteur local, pas de repli sur ce moteur |
| refus ordinaire ou succès | fin GPU non prouvée | **DeviceLost**, backend partagé non réutilisé |

Le cas DeviceLost serait rouge contre le `void`/log actuel (essai accepté comme repli). Ajouter un test CPU `cuda_status_test.cpp` de classification du code collant via le helper réellement utilisé, pas un faux problème de pilote. Après branchement, tester la propagation des résultats sans injection GPU dangereuse ; le banc matériel valide les routes et drains positifs, pas une vraie destruction de l'appareil. Le test de classification n'est pas suffisant pour la conformité globale si les durées de vie restent à corriger.
