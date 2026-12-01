# RIFE Vulkan fusionné strict — sortie mouvement 1080p, arrêt sur la garde

Le moteur privé wide image utilise E/B0/B1 FP32 et le reste F16. Ce prototype mouvement réemploie exactement ses six artefacts RIFE4.25 ; il écrit le flot complet en pixels et le masque, ensuite le vrai `warp_blend` Vulkan consomme le même champ à échelle 1× puis 2× (extrémités répétées nearest, test de géométrie, **pas** SPAN). Lecture ring 1× exacte. Même grille ONNX normalisée, même poids, même source stress1080. La garde 55 dB RGB n'a pas changé entre image, mouvement normalisé et consommateurs physiques.

Le premier GPU a arrêté avant enqueue sur EDQUOT de capture : `gpu-425-1080-stress1080-v1.json`. Le début du fichier 38,486,016 octets sur 45,957,120 est conservé. Le reçu `capture-recovery-v2.json` déplace uniquement la destination des dumps vers le scratch workspace, plafond de 768 Mio, avec mêmes binaire et cache, sans changement de modèle ni de calcul. Une seule reprise mécanique a été autorisée.

Le vrai GPU v2 a réussi 122 assertions ; l'analyse CPU indépendante **échoue** en revanche sur la sortie 2× (`gpu-425-1080-stress1080-v2.json`, garde inchangée). Aucun nouveau cas Nia, ni Lite motion exécuté après ce rouge.

| Frontière stress 425 1080 | Résultat |
|---|---:|
| Finish, teacher sur vrais X/Y GPU | Flot bit exact ; masque 129,43 dB |
| RGB normalisé vs whole FP32 indépendant | 57,644 / crop 57,619 dB |
| RGB normalisé vs image-only GPU déjà qualifiée | 75,264 dB |
| `warp_blend` 1× et 2× teacher sur vrais champs | Bit exacts |
| `warp_blend` 1× vs champs whole indépendants | 57,450 dB |
| `warp_blend` 2× vs champs whole indépendants | **54,589 dB, rouge**, max .4761, RMS .0018645 |

Flot vs whole : RMS .002652 px, max .4453 px, EPE p99 .0101/.0107 px sur A/B. Masque RMS .003205, max .29936. Le `warp_blend` stock et le finish n'expliquent pas l'écart : le champ amont amplifie localement l'erreur à 2×, malgré le RGB 1× acceptable. Aucune réactivation du chemin public et pas de conclusion tirée du seul PSNR 1×.

## Une ablation CPU, préfixe B2 FP32 supplémentaire

Une seule variante sur le même stress et le même oracle whole indépendant : E/B0/B1/**B2** calculés en FP32, B3/B4 inchangés F16. `cpu-425-1080-stress1080-b2-fp32-v1.json` : warp physique 1× 71,650 dB, 2× **70,191 dB** (+17,041 dB vs ancienne proxy CPU 53,150, marge 15,19 dB sur garde55), max 2× .03331, RGB normalisé whole 70,667/crop70,639. Flot RMS .0005694 px/max .02316 ; masque RMS .001997/max .04441. Proxy CPU, **pas mesure GPU**. Surcoût scratch X2/Y2 exactement 10,705,920 octets, poids relevés ~1,6 Mo ; arène intermédiaire et coût GPU non mesurés.

Le propriétaire autorise un seul candidat matériel distinct. Voir [motion-b2-private](../motion-b2-private/README.md), sans diminution de garde, sans autre variante ni promotion produit.
