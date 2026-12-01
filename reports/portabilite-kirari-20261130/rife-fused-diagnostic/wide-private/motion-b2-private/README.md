# Unique candidat RIFE4.25 motion B2 FP32 (privé)

Le stress motion strict initial 2× est rouge, 54,589 dB sous garde55 malgré finish/warp teacher exacts. L'unique ablation CPU du B2 supplémentaire FP32 donne 70,191 dB sur le même stress/whole, +17,041 dB vs la proxy CPU initiale. Voir [preuves précédentes](../motion-private/README.md). Ni poids ni seuils modifiés.

Le binaire n'accepte que `rife_v4.25`, 1088×1920, plan 8,8,4,2,1, **sortie motion**, bilinear. B2 devient un vrai réseau FP32 tout comme E/B0/B1 ; 798,724 poids F16 promus exactement en F32, source SHA `8781803968bd7c047b8506ca37ec13cf9ea7438ef4f968852203858ed0e18600`, lift SHA `2eef05fde2efc12c984a396e2ba9b652a822de8f9a691f4c19ffb7249c390c8e` (ONNX checker, sortie [1,52,136,240]). B3/B4 réutilisent le graph et cache strict F16 byte exact, aucun reformat caché de poids. X2/Y2 ajoutent 10,705,920 octets d'arène de colle. Les données finales flow/masque restent F16.

ABI66/layout/exports complets inchangés, application stock byte exacte, `-Werror` et `spirv-val` verts ; module SHA `2c0aa66c82018fa4cefb1644b34e2c967c9ba17374a6e899453a925c713903fc`. Seul shader late modifié Y2 F16 → F32 ; les quatre autres SPIR-V restent byte-identiques, le glue FP32 déjà existant traite B2 (`q` identité). Glue tardif lit Y0/Y1/Y2 F32, Y3 F16. Liaison des absents du glue précoce sur le dernier buffer produit F32, jamais lecture avant production. Namespaces de pipeline et composite `rife-fused-vk-mixed-motion-b2-v1:` distincts, opt-in `KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE=1`. **Pas de modification production.**

`stage-build-v1.json` : 2 TU tests consommateurs compilées et relink avec l'archive privée, binaire SHA `16cab804f368a4cb64c86d30b51d7e63db245aeea549d8ab5d0450c165dcfd2f`. Le seul artefact neuf attendu est `rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-bloc2.fp32-127d80e724877a1e.ajpvk`. Cinq autres artefacts stricts exacts et autotune seed ; le half B2 d'origine est absent du nouveau cache, intact dans son cache témoin. Prévol CPU stress PASS, 60,850,889 octets init, 183,244,800 octets/capture, cap 600 Mio workspace. Seul B2 est autorisé à se construire ; aucun nouvel artefact sur Nia warm si stress vert.

Commandes (racine dépôt, autorisations GPU explicites et deux verrous nécessaires pour la phase capture seulement) :

```bash
PY=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
D=reports/portabilite-kirari-20261130/rife-fused-diagnostic
S=build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-stage-v1
$PY -B "$D/mixed_motion_compare.py" --before --case 425-1080 --fixture stress1080 --b2-fp32
# Sous les deux verrous, uniquement durant un créneau réservé :
timeout 300 "$S/motion-b2-stage-probe" '[.rife_motion_b2_425_stress]'
$PY -B "$D/mixed_motion_compare.py" --after --case 425-1080 --fixture stress1080 --b2-fp32 --capture-log LOG_DISTINCT
```

Nia warm éventuel (tag `[.rife_motion_b2_425_nia]`, `--fixture nia1080`, timeout90) exige stress vert, six clés et SHA/inode/mtime intacts. Comparaison flow/mask indépendants, teacher finish, crop/ring, reconstruction RGB normalisée (y compris garde historique face à image-only), consumers warp1/warp2 (teacher puis champs whole FP32), 55 dB inchangés ; arrêt premier vrai rouge.

## Qualification matérielle réelle 2/2 (30/11, 19:37)

Le propriétaire a réservé les deux cellules. `mixed_motion_b2_run.py --fixture stress1080|nia1080 --local-authorized`, deux verrous, pré/post GPU, aucun reroll. Les deux tests réels ont réussi 122 assertions puis le comparateur CPU indépendant exit0. Le cold n'a ajouté que `B2.fp32-127d80e724877a1e.ajpvk`, les cinq autres stricts SHA/inode/mtime intacts ; warm Nia conserve les six et autotune. Aucun changement de garde.

| Cas | RGB normalisé whole / crop dB | Warp physique 1× vs champs indépendants | Warp physique 2× vs champs indépendants |
|---|---:|---:|---:|
| Stress 1080 | 69,104 / 69,075 | 69,673 | **67,147** |
| Nia 1080 | 81,647 / 81,615 | 86,415 | **86,407** |

Stress warp2 max .0938365, RMS .000439207, +12,558 dB vis-à-vis du candidat précédent réellement rouge (54,589), garde55 inchangée. Nia warp2 max .00034976. Teacher finish flow bit-exact (masque 125,90/119,65 dB), warp1/warp2 teacher bit-exacts, ring1 exact. Nia diagnostic B réel 56,3009 dB, champs whole56,3081 : l'écart à B retenu repose ici sur la géométrie physique et n'est pas la même mesure que RGB normalisé/image-only.

`gpu-425-1080-{stress1080,nia1080}-v1.json` preuves. Ce résultat qualifie le noyau de mouvement et son warp tensor 1×/2× (extrémités nearest, pas SPAN), pas encore le consommateur direct `warp_blend_ring` ou le lecteur. La voie publique reste image-only ; prochaine étape privée CPU-only : direct ring avec vrais champs gelés puis lecteur 1080p natif sans SPAN, un opt-in précis, aucune activation par défaut.

## Direct ring et vrai lecteur natif 1× — verts

RC11 `rife_fused_choice.cpp:7–8` force d'ordinaire l'image entière sur Vulkan, même lorsque l'utilisateur demande mouvement. Une seule TU app privée `reader-private/chain_rife.cpp` est relinkée (app SHA `bac00782216afbbabeb99e8dbdc814571a57ec999c23c6a47226489bef92f1d5`), même module B2 GPU SHA `2c0aa66c…`. Le test n'ouvre la voie que pour `KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE=1`, modèle 4.25, 1920×1088, bilinear, backend Vulkan avec cap fusionnée, réglage compatible, `--rife-image` prioritaire. Si fusion refusée, image entière (pas passage vers motion entière Vulkan déjà non qualifiée). Aucune édition de `src`, aucun ABI public modifié. `reader-private/prepare-v2.json` : commandes et SHA exacts, six artefacts warm clonés, profil privé, clip identique au banc précédent (192 images, 8,008 s, coupe incluse) ; no-SPAN, grade/TemporalFix off, poses/pan/cubic/720p off pour correspondre au consommateur simple qualifié.

Le `warp_blend_ring` réel (pas le couple `warp_blend`/`write_ring`) a été qualifié séparément : rechargement exact des vrais champs B2 gelés, **aucun réseau rejoué**, 1×/2×, slots et sémaphores distincts et vivants (sonde v2 SHA `077ba83ff917583cb49d75181faf90801d26626a88611a05e7f0f25170b3e94e`), `warp_blend_ring_f16` byte exact dans sonde et module lecteur. 57 assertions et exit0 pour chacun des deux cas stress/Nia ; RGBA16 entier **bit-identique** aux sorties tensor déjà qualifiées aux deux échelles (16,588,800 +66,355,200 octets/cas), ring1 SHA exact de la capture initiale. Journaux `reader-private/{ring-stress,ring-nia}/result.json`. Cela qualifie le consommateur direct sur ces deux vrais champs, pas tout le contenu temporel du lecteur.

Première vraie lecture warm (sortie Wayland confirmée) native1080×24, RIFE×2, sans SPAN : `reader-private/reader-1x/result.json` exit0. Route journal « flot et masque » exacte, sans repli/rebuild ; les six caches et autotune restent SHA/inode/mtime intacts. 185 paires/172 interpolées, 2 coupes et 11 dessins tenus, EOF 7,966 s. 361 images fraîches, 360 confirmées **45,271 Hz**, visibilité p50/p95/p99 18,196/30,324/44,972 ms ; 9 manques, 2 sautées. Moteur p50/p95 **26,74/29,71 ms**, warp 0,16/0,33 ms (172 échantillons chacun). Un seul passage fonctionnel, pas ABBA ; comparaison avec l'image-only 19,905 ms descriptivement non équivalente (B2 supplémentaire, géométrie physique et mode poses différents). La qualité indépendante vient des fixtures stress/Nia et ring direct, pas de capture comparative de chaque frame lue. Aucun passage SPAN réel dans ce reçu.
