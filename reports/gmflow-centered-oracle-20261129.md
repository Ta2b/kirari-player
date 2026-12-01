# GMFlow : espérance locale centrée — décision négative

Périmètre : graphe full-control M3, ONNX Runtime CPU, quatre entrées identiques du banc M3 (deux paires réelles, translation et occlusion), sans GPU. Le contrôleur indépendant FP32 et ses seuils précédemment fixés restent inchangés. Le script et les résultats détaillés sont dans `gmflow-centered-oracle-20261129/`.

La réécriture remplace `E[q + delta] - q` par `E[delta]`, à la seule frontière de la correspondance locale ; les coordonnées absolues continuent d'alimenter le masque existant. Dimensions observées : probabilités `[2,8640,1,81]`, position `[2,8640,1,2]`, offsets `[2,1,81,2]` (diffusion valide), coordonnées `[2,8640,81,2]`. Aucune masse de probabilité sur les positions invalides. Contre une espérance de référence FP64 normalisée, l'erreur quadratique locale baisse d'environ 88 à 89 000 fois selon l'entrée.

Mais le résultat complet ne satisfait pas le garde-fou relatif indépendant : 36/36 sorties conformes pour le contrôle, 21/36 pour la variante ; 36/36 aux seuls seuils absolus pour les deux. Pire canal, translation masque 13 : 50,44 → 47,88 dB, équivalent 5→9 écarts binaires. Les résultats du contrôle sans instrumentation sont identiques aux résultats instrumentés, ce qui exclut ce biais. SHA candidat dérivé `805776b5aa5682ff47c8f298112d7e968b90b89a8045fd5d181fcdc500069307`.

**Verdict : ne pas qualifier sur GPU ni modifier la recette produit.** L'algèbre améliore l'erreur de l'opération locale, mais change le résultat du réseau par rapport à l'oracle FP32 fixé. Ce n'est pas une preuve d'amélioration de la qualité globale. Aucun chrono ni gain de vitesse n'est revendiqué ; ne pas relâcher les seuils.
