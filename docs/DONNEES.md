# Données NSL-KDD : version à utiliser

Les expériences par famille d'attaques (DoS, Probe, R2L, U2R) ont besoin que `KDDTest+.txt`
indique le **nom précis de chaque attaque** (`neptune`, `smurf`, `guess_passwd`...).

## Deux versions circulent

| Version | Dernières colonnes d'une ligne | Utilisable pour |
|---|---|---|
| Noms d'attaques (originale) | `...,neptune,21` | binaire **et** multiclasse, attaques inconnues |
| Étiquettes binaires | `...<tab>Attack` ou `Normal` | binaire seulement |

Une copie séparée par des tabulations et étiquetée `Attack`/`Normal` existe sur Zenodo.
Avec ce fichier, toutes les lignes de test tombent dans la classe « Other » : le test McNemar
multiclasse ne trouve aucune divergence et l'expérience sur les attaques inconnues renvoie un
tableau vide.

## Vérifier ses fichiers

```
python scripts/check_data.py
```

Le script affiche la répartition des classes et signale les familles absentes ou les lignes
sans famille connue.

## Obtenir le bon fichier

Copie avec noms d'attaques, séparée par des virgules (22 544 lignes avant dédoublonnage) :
dépôt `defcom17/NSL_KDD` sur GitHub, fichier `KDDTest+.txt`. Source officielle : page
NSL-KDD du Canadian Institute for Cybersecurity (University of New Brunswick), qui peut être
indisponible.

```
curl -L -o data\KDDTest_named.txt "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"
powershell -command "Get-Content data\KDDTest_named.txt -TotalCount 2"
move /Y data\KDDTest_named.txt "data\KDDTest+.txt"
```

Les deux lignes affichées doivent se terminer par un nom d'attaque et un nombre.

## Résultats à refaire après un changement de fichier

Les chiffres calculés sur KDDTest+ avec l'ancienne version ne sont pas valides : tests
statistiques (`python -m src.stats_tests`), carnets Jupyter et résultats du rapport.
Les résultats de validation croisée sur KDDTrain+ ne changent pas.
