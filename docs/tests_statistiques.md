# Tests statistiques et généralisation

## 1. Protocole

Quatre modèles sont comparés : Naive Bayes, arbre de décision, régression logistique et forêt aléatoire.
La comparaison utilise deux protocoles complémentaires, sur deux cibles : `bin` (normal / attaque) et
`cls` (normal, DoS, Probe, R2L, U2R).

- **Validation croisée à 10 plis** sur KDDTrain+ (après suppression des doublons), mesure : F1 macro.
  Test de Friedman sur l'ensemble des modèles, puis tests de Wilcoxon par paires avec correction de Holm.
  Avec 10 plis, la p-valeur exacte minimale d'un Wilcoxon est 0,002 : c'est la valeur observée quand un
  modèle est meilleur sur tous les plis.
- **Test de McNemar** sur KDDTest+ (22 544 observations) : pour chaque paire de modèles, on compte les
  exemples bien classés par un seul des deux, avec correction de continuité et correction de Holm.
  Les p-valeurs affichées 0,0000 sont notées p < 0,001.

## 2. Cible `cls` (5 familles)

Validation croisée, F1 macro (moyenne sur 10 plis) :

| Modèle | F1 macro | Écart-type |
|---|---|---|
| Forêt aléatoire | 0,948 | 0,026 |
| Arbre de décision | 0,829 | 0,027 |
| Régression logistique | 0,698 | 0,009 |
| Naive Bayes | 0,418 | 0,019 |

Le test de Friedman est significatif (statistique = 30,0, p = 1,4·10⁻⁶). Les 6 comparaisons de Wilcoxon
sont significatives (p brut = 0,002, p Holm = 0,012) : le classement est identique sur les 10 plis.

McNemar sur KDDTest+ (exemples bien classés par un seul modèle) :

| Paire | A seul correct | B seul correct | p Holm |
|---|---|---|---|
| Naive Bayes / Arbre | 1680 | 7923 | < 0,001 |
| Naive Bayes / Rég. logistique | 1123 | 8291 | < 0,001 |
| Naive Bayes / Forêt | 1291 | 7445 | < 0,001 |
| Arbre / Rég. logistique | 930 | 1855 | < 0,001 |
| Arbre / Forêt | 740 | 651 | 0,018 |
| Rég. logistique / Forêt | 1685 | 671 | < 0,001 |

Sur KDDTest+, la régression logistique est meilleure que l'arbre et que la forêt, l'arbre est
légèrement meilleur que la forêt (écart faible : 740 contre 651), et Naive Bayes est nettement dernier.

## 3. Cible `bin` (normal / attaque)

En validation croisée, la forêt (0,998) devance l'arbre (0,996), la régression logistique (0,971) et
Naive Bayes (0,860). Sur KDDTest+, le test de McNemar donne un autre ordre : l'arbre est meilleur que la
forêt (1631 contre 109 exemples corrects seul) et que la régression logistique (2245 contre 364), la forêt
est meilleure que la régression logistique (1337 contre 978), et Naive Bayes est nettement dernier.

## 4. Lecture des résultats

Les deux protocoles ne donnent pas le même classement. La validation croisée mesure la performance sur
des données de même distribution que l'entraînement. KDDTest+ contient des attaques absentes de
KDDTrain+, ce qui mesure la généralisation. Une hypothèse, non testée ici, est que les modèles les plus
ajustés au train (forêt) généralisent moins bien que des modèles plus simples. Les deux mesures sont aussi
différentes (F1 macro d'un côté, exemples bien classés de l'autre), ce qui limite la comparaison directe.

Avec plus de 22 000 observations, la plupart des écarts sont significatifs : il faut lire les effectifs
(colonnes « seul correct ») et non seulement la p-valeur.

## 5. Attaques inconnues (hypothèse H3)

Une forêt aléatoire binaire est entraînée sans une famille d'attaques, puis testée sur cette famille :

| Famille retirée | Exemples de test | Taux de détection |
|---|---|---|
| DoS | 7460 | 57,2 % |
| Probe | 2421 | 36,6 % |
| R2L | 2885 | 0,1 % |
| U2R | 67 | 6,0 % |

Un modèle entraîné sans une famille la détecte mal, surtout pour R2L et U2R. Pour U2R, l'effectif de test
est faible (67), le taux est donc peu précis.

## 6. Reproduire

```
python -m src.stats_tests --target bin --sample 0
python -m src.stats_tests --target cls --sample 0
```

Les carnets `notebooks/02_comparaison_modeles.ipynb` et `notebooks/03_attaques_inconnues.ipynb` contiennent
les résultats exécutés. Vérifier les données avec `python scripts/check_data.py` (voir `docs/DONNEES.md`).
