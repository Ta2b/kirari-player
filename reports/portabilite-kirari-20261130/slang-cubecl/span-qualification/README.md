# Prévol SPAN Vulkan — ordre, gardes, réservation RTX

Prévol **CPU PASS** au 30/11, aucun dispatch GPU. L'autorisation utilisateur des prototypes ne remplace pas le créneau exclusif du coordinateur (RIFE puis TFix avant SPAN). Le script `full_mix.py` utilise les deux verrous communs `/run/user/1000/kirari-banc-zml-1000.lock` et `build/chantier-nvidia/rtx.lock`, le UUID RTX épinglé `GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31` et le pilote 620.70.06. Pas de reconfiguration écran ou mode grade. Aucune activation produit.

## Provenance et ressources

Le prévol refait les SHA du binaire complet `421fff8b…4a26`, du binaire mix `54ae62ab…c4da`, de la source dérivée, du `mix_run.inc` (`5d1d43df…3cea`, c'est lui et non le wrapper généré `mix.cpp`), du vrai cache lecteur `9964f00d…8574`, de l'ONNX `b308e93c…bd5c`, de l'entrée `8c8b5564…137f`, de l'oracle ORT `197807bc…333c9` et du témoin NVIDIA `cc34d3da…c942`. Toutes sorties quality/service sont initialement absentes. Preflight des probes Wino (4 modules, 2 fixtures odd) et gate (10 modules, 3 odd) également PASS, incluant SHA fichiers et `--help` CPU. Voir `preflight-cpu-20261130.json`.

Le `/dev/shm` **hôte** annonce ~4,8 Gio libres. Attention Edquot antérieur malgré `df` vert. Un vrai `posix_fallocate` de 64 Mio a réussi et a été libéré immédiatement. Ne pas confondre avec une garantie de capacité du quota futur. Chaque cellule full/mix fait un contrôle de 128 Mio et conserve au plus une nouvelle sortie FP16 49 766 400 octets ; quatre sorties qualité totalisent 189,8 Mio, quatre sorties service en ajouteraient autant. Scratch real Wino ≈253 Mio (trois fixtures x/ref + une sortie à la fois), gate real ≈633 Mio (5 entrées, 3 références, 2 sorties préservées jusqu'à comparaison, hors petit poids/cache). Si `--with-cat`, ≈760 Mio : **pas** en première campagne. Ces estimations sont des tailles persistées, pas la RAM CPU temporaire ni la VRAM ; adapter réserve et surveiller pression système. Test du quota `--quota-mib 512`/768 seulement avant créneau réel, libération immédiate. Si quota/empreinte/lock refuse : stop avant dispatch (pas de modification du runner pour masquer l'erreur).

## Ordre et commandes après réservation explicite

```sh
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer
p=reports/portabilite-kirari-20261130/slang-cubecl/span-qualification
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
# CPU seulement (déjà fait) :
"$py" -B "$p/full_mix.py" --quota-mib 64
# GPU, uniquement une fois réservé, qualité seule :
"$py" -B "$p/full_mix.py" --local-authorized --cell full
"$py" -B "$p/full_mix.py" --local-authorized --cell base
"$py" -B "$p/full_mix.py" --local-authorized --cell mix4
"$py" -B "$p/full_mix.py" --local-authorized --cell mix8
```

Chaque cellule est lancée séparément : timeout 180 s GPU, timeout analyse CPU 180 s, snapshots avant/après, sortie neuve, commande SHA attestée, journal brut et reçu `summary.json`. La procédure réutilise exactement les argv des reçus `plan-v1.json` et `mix-prepare-v3.json`. Le vrai cache est lu, jamais réécrit ; chaque cellule possède sa propre cache privée. Full exige deux readbacks avec poison, finitude, entrée intacte, replay exact, 1 recording et garde image existante `max/p99 <=1,1× stock`, PSNR canal `>=max(55,stock−0,25)`. Si full rouge, ne pas poursuivre le mix. Le témoin réel `base` est ensuite soumis à la **garde interne strict=true** (`against_float=1`, fallback vide) et même garde image. Si base rouge, ne pas poursuivre le mix. Mix4 et mix8 sont deux candidats présélectionnés, non monotones ; un échec interdit tout chrono, fallback ou reroll de la cellule. Continuer la seconde cellule indépendante seulement si le coordinateur le souhaite, sans modifier grille/seuil. Les reçus d'image sont `span-full-vulkan/qualified-<cell>-quality-20261130.json` ; une cellule rouge garde son scratch même sans reçu image. L'ordre de GPU est priorité parent. Aucun service automatique dans le wrapper.

Après qualité verte seulement, un service éventuel distinct suit `service_after_guard` du reçu mix, 3 warmups, 10 mesures host enqueue+flush+wait, entrée et poids GPU résidents, readbacks hors chrono. `mix_validate.py --prior-quality <reçu>` impose SHA/identité et registre p50/p95/p99. Full utilise `run ... fixed 10 <quality.f16>` + `analyze.py`; mêmes garde, input/cache et sortie. Ces temps de diagnostic ne constituent ni service lecteur complet ni benchmark ABBA. Si les quatre qualités passent et le coordinateur réserve un chrono, alterner témoin/candidat, mêmes conditions, journaux et desktop observé ; aucun delta de qualité ne justifie une activation.

## Wino / C3→gate indépendants, après full/mix ou tranche autorisée séparément

```sh
d=reports/portabilite-kirari-20261130/slang-cubecl/fp16/vertical-wino
"$py" -B "$d/run_quality.py" --local-authorized --shape odd --out "$d/gpu-odd-20261130"
# Si six bras odd verts, quota RAM >=512 Mio et créneau séparé :
"$py" -B "$d/run_quality.py" --local-authorized --shape real --out "$d/gpu-real-20261130"
g=reports/portabilite-kirari-20261130/slang-cubecl/fp16/gate-cat
"$py" -B "$g/run_quality.py" --local-authorized --shape odd --out "$g/gpu-gate-odd-20261130"
# Si six bras odd verts, quota RAM >=768 Mio et créneau séparé :
"$py" -B "$g/run_quality.py" --local-authorized --shape real --out "$g/gpu-gate-real-20261130"
```

Ces scripts acquièrent **eux-mêmes** les deux verrous et bornent à 90 s/arm ; ne pas les envelopper dans un autre verrou identique. Chaque forme Wino 3 bras (`direct`, N2, N4) × deux fixtures (dyadique exacte puis poids vrais avec tolérances d'implémentation fixées). 0 breach à l'oracle du même calcul, sortie entière finie et attendue ; aucune promesse d'identité du vertical au direct réel. Les écarts transfo FP16 réels CPU sont déjà attestés : besoin d'une garde réseau entière avant performance produit. Gate 2 bras (`split-gate`, `gate-stock`) × trois fixtures (control bitexact oracle, dyadic et vrais poids : split-vs-fused bit-exact intégral, erreur oracle descriptivement). Pas de `--native-like` (arrondi différent) ni de concat dans la première tranche; concat explicite vérification de qualité seulement, jamais témoin chrono pour la concat aliasée. Si un bras rouge : stop immédiat et scratch conservé, aucun reroll ni seuil adapté. Pas de chrono après une sonde locale si la garde réseau complète n'est pas établie.

## Campagne qualité RTX, 30/11 17:27–17:30

Réservation explicite, empreintes/quota 512 et 768 Mio PASS. Full témoin autonome **PASS** (4K, vrai input et ORT), PSNR RGB 84,70/85,27/82,62 dB, max 0,0011065, p99 0,00020373 ; témoin NVIDIA précédent 67,97/70,10/67,17 dB, max 0,0054890, p99 0,0012223. Cette garde indépendante d'image ne suffit pas à certifier tout le lecteur. Reçu `../../span-full-vulkan/qualified-full-quality-20261130.json`. Aucune mesure de service full dans cette tranche.

Base mix **refus d'authentification**, pas une erreur numérique : `FAIL shader net_conv_coopmat_f16 changé depuis la construction`. Aucun mix4/mix8 tenté, aucun chrono. Témoin cache public et preuve rouge conservés, analyse de provenance distincte ci-dessous.

| Sonde | Forme | Résultats | Garde |
|---|---|---:|---|
| Winograd vertical | odd 13×17 | 6/6 PASS | dyadiques exactes 3/3, 0 breach vraie activation synthétique |
| Winograd vertical | 540×960 | 6/6 PASS | idem 3/3 exactes, vrai poids max direct 0,001953 et N2/N4 0,000977 vs oracles propres, 0 breach |
| C3→gate | odd 13×17 | 6/6 PASS | control/dyadic bitexact CPU, les 3 fusions bitexact split |
| C3→gate | 540×960 | 6/6 PASS | control/dyadic bitexact CPU, les 3 fusions bitexact split ; vrai poids 0,001953 max descriptif vs FP32 oracle |

Wino réel 33 177 600 codes/bras ; N2/N4 diffèrent de 19 548 codes de leur propre oracle de transfo FP16 (RMS 1,027e−5, max/error_bound 0,362) ; direct diffère de 54 426 codes de son oracle (RMS 3,39e−5, ratio max 0,336). Ce n'est pas l'identité Wino/direct : les transformées des vrais poids changent le calcul. Gate réel vrai poids : split et fused mêmes 33 177 600 codes, chacun 494 404 codes différents du CPU oracle (max 0,001953, RMS 4,484e−5), descriptif. Toutes les sorties sont finies ; aucun seuil modifié.

## Diagnostic performance résident séparé, 17:32

`prepare_perf.py` dérive mécaniquement les deux probes qualifiés, ne change que l'appel `Network::execute` pour mesure résidente. `run_perf.py` regénère la même fixture 540p avec SHA exact, valide chacune des sorties finales des passes répétées contre la sortie qualité. ABBA et BAAB indépendants par candidat, chaque process 2×12 mesures après 4 warmups à chacune, GPU timestamps du bloc entier (sans profileur externe), et profil par étape séparé avec 2×5 répétitions. Chronologie relative GPU (`relative-gpu-timeline.json`) issue des timestamps par dispatch, pas de trace système absolue. Politique exploratoire fixée avant mesure : ≥5% de gain médian dans **les deux** cycles, p95 agrégé au plus +2%, et fond desktop à relire. Aucun candidat ne satisfait la porte même avant revue desktop. Aucun service réseau ni lecteur mesuré avec ces noyaux.

| Bloc, forme 540p | Témoin p50 (µs) | Candidat p50 (µs) | p95 témoin → candidat (µs) | Gain p50 ABBA / BAAB |
|---|---:|---:|---:|---:|
| Wino N2 vs direct HALO | 805,89 | 862,21 | 1171,72 → 1237,25 | −6,78% / −7,19% |
| Wino N4 vs direct HALO | 805,89 | 833,54 | 1071,10 → 1227,52 | −3,30% / −3,30% |
| Gate fusion vs split HALO+gate | 1332,74 | 1278,98 | 1601,28 → 1710,08 | +4,15% / +4,03% |

Wino 19/19 processus complets (16 whole + 3 profils), gate 10/10 (8 whole + 2 profils), toutes sorties identiques à leurs qualités qualifiées. Profil split C3 803,33 µs + gate 523,26 µs (médianes séparées), fused 1277,95 µs. Les p99 bruts et séries complètes sont archivés dans `perf-wino-20261130/summary.json` et `perf-gate-20261130/summary.json`. La fusion économise bien la frontière V16 sur ce bloc, mais gain médian faible et p95 +6,8%, donc aucune promotion. Wino plus lent malgré diminution MAC théorique : l'implémentation verticale ne démontre pas de gain sous ce pavage. Pas d'extrapolation réseau/AMD.

Fond actif : snapshots Wino 36,75–40,57°C, 27,85–56,93W, util 3–17%, clocks 375–2730 MHz ; gate 37,8–41,26°C, 29,53–62,96W, util 3–67%, clocks 345–2730 MHz. Les snapshots incluent possiblement le travail de notre propre benchmark précédent ; ils ne sont pas une mesure du seul desktop. Les fréquences/histogrammes ne permettent pas un plafond à repos. Le signal Wino négatif se reproduit aux deux cycles, le petit gain gate reste en dessous du seuil prévu et ne justifie pas d'optimisation production. Conserver le GLSL stock.

## Mismatch mix : cause attestée, relink public CPU seulement

Le premier échec n'était pas une divergence du noyau : `net::deserialize` lit deux hashes shader du vrai cache public `9964f00d…`. Le module CMake local RC11 (`47829cb4…`), le témoin full et l'ancien mix embarquent tous exactement les mêmes mots SPIR-V locaux, mais ils sont différents de ceux du **paquet effectivement distribué et employé par le lecteur qui a construit ce cache** (`/dev/shm/kirari-rc11-published.mxqODU/app/kirari-linux-x64/kirari_backend_vulkan.so`, SHA `bf4072fd7d61005b0076dcdb933db5c1de586bdc16f3bdeccbd386d942ddc995`). Extraction ELF en lecture seule : noms/pointeurs/longueur du vrai tableau `SpirvShader`, corroborés par relocations, entêtes SPIR-V et FNV de l'artefact. Ce n'est pas un changement de seuil et le cache reste strictement intact.

| Module | FNV cache/public | FNV local | SHA256 public |
|---|---|---|---|
| `net_conv_coopmat_f16` | `8c8cf3192d2515b2` | `9bf4540427f633fa` | `7482c0095fdff7aac9ad43800bd8ff4b63a665681112414dd71819704c3522b6` |
| `net_depth_space_f16` | `cb362535b8e44304` | `19f69840a6cfabae` | `9e78a4f6a888c2a07d607f78064dda67adecd83e71f2d998e8473b3bbc23b6ce` |
| `net_conv_coopmat_acc16` | non référencé stock, entrée table réelle candidate | — | `09a2bf4698f57bec172d4e0262c05823b39a329b5f5248927eeaee5cbb1c0ba8` |

Public 35 entrées contiguës de 32 o, local 36 (FP8 optionnel absent du paquet). `public_mix_prepare.py` extrait toutes les 35 entrées publiques, garde leur ordre, et remplace **seulement** l'objet de table dans une copie locale de l'archive `libkirari_vk_backend.a`. Le même `mix.o` que l'ancien banc est relié contre cette copie, sans changement de code algorithme ni d'artefact source. Validation des octets après lien par symboles ELF : 35/35 égaux à la table publique. Le désérialiseur RC11 relié à cette archive donne **MATCH/MATCH** sur les deux hashes stock, et contrôle les 35 entrées.

Limite conservée : quatre shaders publics `net_copy`, `net_pad`, `net_copy_f16`, `net_pad_f16` échouent `spirv-val` 2026.4 (VUID `None-10684`, ArrayStride sur variable Function) ; ils ne sont pas patchés ni déclarés valides. Une première préparation a échoué au catalogue FP8 absent, la deuxième à ce refus ; aucune n'a exécuté GPU. Le troisième prépare uniquement après preuve CPU de la fermeture des dispatches réels sur tous les alignements reproduisant l'artefact. `artifact_shaders --plan` lower base, mix4/mix8, reference, full-precision et jumeau float. **Six shaders seulement** dans toute cette fermeture : `net_conv_coopmat_f16`, `net_conv_coopmat_acc16`, `net_conv_f16`, `net_conv`, `net_depth_space_f16`, `net_depth_space` ; tous six passent le validateur installé, aucun copy/pad. Référence float et référence FP16 ont 35 conv + 1 D2S chacune. Si le matériel emploie un autre programme/refus, ne pas forcer. Aucun support FP8 ni chemin copy/pad n'est qualifié par ce travail.

Reçu final CPU `mix-public-cpu-v3/mix-public-prepare-v1.json`, binaire `/dev/shm/kirari-span-mix-public-v3/mix-vkgraph` SHA `cbca12a5b6813d00b12be1366298df1d084f1098e1683fab7656f721fb501494`. Les logs de validation et d'abaissement ainsi que les 35 modules exacts sont archivés. `full_mix.py --public-mix --quota-mib 64` CPU préflight PASS. La reprise qualité **distincte** du base, après nouvelle réservation seulement, est `full_mix.py --local-authorized --public-mix --cell base` ; puis mix4/mix8 si la garde strict+image du base passe. Aucun reroll d'une cellule ayant évalué sa qualité. Ce correctif d'identité ne justifie à lui seul aucun résultat de performance ni un changement production.

## Mix public, qualité RTX qualifiée 17:44

Nouvelle réservation exclusive après fermeture CPU 6/6 requise validée ; base (cache exact public), mix4 et mix8 prédéfinis une fois, sans modification des seuils. Le relink corrige effectivement la provenance : le base traverse la garde `verify_artifact` et donne une image complète. Dans les deux variantes, la garde interne originale **refuse la précision réduite**, revient à précision pleine et le harnais s'arrête sans enregistrer l'image candidate. Ces refus sont numériques et non liés au premier mismatch shader.

| Cellule | Garde jumeau float dB (floor) | dB candidate | Delta au floor | Verdict |
|---|---:|---:|---:|---|
| base public | 75,5711 | 75,6937 | +0,1226 | PASS, aucun fallback |
| mix4 | 75,5711 | 74,2084 | −1,3627 | REFUS, fallback précision pleine |
| mix8 | 75,5711 | 71,6824 | −3,8887 | REFUS, fallback précision pleine |

Base image PASS, PSNR RGB 84,7032/85,2770/82,6239 dB, max 0,00091803 et p99 0,00020351 ; référence ORT et stock inchangés. Reçus `../../span-full-vulkan/qualified-public-base-quality-20261130.json`, `public-{base,mix4,mix8}-quality-20261130/quality.log` et `summary.json`. Les quatre modules publics refusés hors fermeture n'ont eu aucun rôle dans cette garde. Aucun chrono mix4/mix8, aucun fallback compté comme gain, aucune exploration supplémentaire. Avec Wino négatif et gate sous la porte micro, conserver la voie stock GLSL FP32 accumulation. Le vrai portage Vulkan reste possible, mais pas par ces trois variantes proposées.
