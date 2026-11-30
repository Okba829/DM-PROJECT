"""Tests statistiques formels pour comparer les classifieurs.

Une seule exécution sur KDDTest+ ne permet pas de dire si l'écart entre deux modèles est réel
ou dû au hasard. Ce module apporte trois outils :

- ``mcnemar_test`` : deux modèles évalués sur le MÊME jeu de test (prédictions appariées) ;
- ``cross_validate_scores`` : F1 macro par pli (validation croisée stratifiée) pour chaque modèle ;
- ``compare_scores`` : test de Friedman (tous les modèles) puis Wilcoxon par paires,
  avec correction de Holm pour les comparaisons multiples.

Avec 10 plis, le test de Wilcoxon exact peut atteindre p = 0,002 ; avec 5 plis il ne descend
jamais sous 0,0625, d'où la valeur par défaut de 10 plis.

Exemples :
    python -m src.stats_tests --target cls
    python -m src.stats_tests --target bin --models DecisionTree RandomForest --folds 10
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, friedmanchisquare, wilcoxon
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from .config import FEATURE_COLS, RANDOM_STATE, RESULTS_DIR, TEST_FILE, TRAIN_FILE
from .data_loader import load_nsl_kdd
from .models import build_pipeline, get_classifiers

DEFAULT_MODELS = ["NaiveBayes", "DecisionTree", "LogisticRegression", "RandomForest"]
ALPHA = 0.05


def holm_correction(p_values):
    """Correction de Holm (contrôle du risque d'erreur sur l'ensemble des comparaisons)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def mcnemar_test(y_true, pred_a, pred_b, exact_below=25):
    """Test de McNemar sur les prédictions de deux modèles pour les mêmes exemples.

    Seuls comptent les exemples où les modèles divergent : ``a_seul_correct`` (A juste, B faux)
    et ``b_seul_correct`` (B juste, A faux). Test binomial exact si moins de ``exact_below``
    divergences, sinon chi-deux avec correction de continuité.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    ok_a, ok_b = pred_a == y_true, pred_b == y_true
    a_seul = int((ok_a & ~ok_b).sum())
    b_seul = int((~ok_a & ok_b).sum())
    divergences = a_seul + b_seul
    if divergences == 0:
        statistic, p_value, method = 0.0, 1.0, "aucune divergence"
    elif divergences < exact_below:
        statistic = float("nan")
        p_value = float(binomtest(min(a_seul, b_seul), divergences, 0.5).pvalue)
        method = "binomial exact"
    else:
        statistic = (abs(a_seul - b_seul) - 1) ** 2 / divergences
        p_value = float(chi2.sf(statistic, df=1))
        method = "chi2 (correction de continuité)"
    return {"a_seul_correct": a_seul, "b_seul_correct": b_seul,
            "statistic": statistic, "p_value": p_value, "method": method}


def cross_validate_scores(df, model_names, target="cls", n_splits=10, select_k=None,
                          use_smote=False, random_state=RANDOM_STATE):
    """F1 macro de chaque modèle sur chaque pli. Retourne un tableau (plis x modèles)."""
    X, y = df[FEATURE_COLS], df[target]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = {name: [] for name in model_names}
    for train_idx, val_idx in skf.split(X, y):
        for name in model_names:
            pipe = build_pipeline(get_classifiers()[name], select_k=select_k,
                                  use_smote=use_smote)
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = pipe.predict(X.iloc[val_idx])
            scores[name].append(f1_score(y.iloc[val_idx], pred, average="macro",
                                         zero_division=0))
    out = pd.DataFrame(scores)
    out.index = range(1, len(out) + 1)
    out.index.name = "pli"
    return out


def compare_scores(scores):
    """Friedman global puis Wilcoxon par paires (Holm). ``scores`` : plis x modèles."""
    models = list(scores.columns)
    if len(models) >= 3:
        stat, p = friedmanchisquare(*[scores[m] for m in models])
        friedman = {"statistic": float(stat), "p_value": float(p)}
    else:
        friedman = {"statistic": float("nan"), "p_value": float("nan")}
    rows = []
    for a, b in combinations(models, 2):
        diff = scores[a] - scores[b]
        p = 1.0 if (diff == 0).all() else float(wilcoxon(scores[a], scores[b]).pvalue)
        rows.append({"modele_a": a, "modele_b": b, "ecart_moyen_f1": float(diff.mean()),
                     "p_value": p})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = holm_correction(table["p_value"])
        table["significatif"] = table["p_holm"] < ALPHA
    return friedman, table


def mcnemar_pairs(y_true, predictions):
    """McNemar pour chaque paire de modèles (``predictions`` : dict nom -> prédictions)."""
    rows = []
    for a, b in combinations(predictions, 2):
        r = mcnemar_test(y_true, predictions[a], predictions[b])
        rows.append({"modele_a": a, "modele_b": b, **r})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = holm_correction(table["p_value"])
        table["significatif"] = table["p_holm"] < ALPHA
    return table


def run(train_path=TRAIN_FILE, test_path=TEST_FILE, target="cls", model_names=None,
        n_splits=10, sample=20000, select_k=None, results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    names = model_names or DEFAULT_MODELS
    train, test = load_nsl_kdd(train_path), load_nsl_kdd(test_path)
    if sample and sample < len(train):
        train = train.sample(sample, random_state=RANDOM_STATE)

    # 1) validation croisée + Friedman + Wilcoxon (Holm)
    scores = cross_validate_scores(train, names, target, n_splits, select_k)
    summary = scores.agg(["mean", "std"]).T
    summary.to_csv(results_dir / f"stats_cv_resume_{target}.csv", float_format="%.4f")
    scores.to_csv(results_dir / f"stats_cv_scores_{target}.csv", float_format="%.4f")
    friedman, wilcoxon_table = compare_scores(scores)
    wilcoxon_table.to_csv(results_dir / f"stats_wilcoxon_{target}.csv", index=False,
                          float_format="%.4g")

    # 2) McNemar sur le jeu de test (prédictions appariées)
    predictions = {}
    for name in names:
        pipe = build_pipeline(get_classifiers()[name], select_k=select_k)
        pipe.fit(train[FEATURE_COLS], train[target])
        predictions[name] = pipe.predict(test[FEATURE_COLS])
    mcnemar_table = mcnemar_pairs(test[target], predictions)
    mcnemar_table.to_csv(results_dir / f"stats_mcnemar_{target}.csv", index=False,
                         float_format="%.4g")

    print(f"\nF1 macro en validation croisée ({n_splits} plis), cible '{target}' :")
    print(summary.round(4).to_string())
    print(f"\nFriedman : statistique = {friedman['statistic']:.3f}, p = {friedman['p_value']:.4g}")
    print("\nWilcoxon par paires (p corrigé de Holm) :")
    print(wilcoxon_table.round(4).to_string(index=False))
    print("\nMcNemar sur KDDTest+ (p corrigé de Holm) :")
    print(mcnemar_table.round(4).to_string(index=False))
    return {"scores": scores, "summary": summary, "friedman": friedman,
            "wilcoxon": wilcoxon_table, "mcnemar": mcnemar_table}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default=TRAIN_FILE)
    p.add_argument("--test", default=TEST_FILE)
    p.add_argument("--target", choices=["cls", "bin"], default="cls")
    p.add_argument("--models", nargs="+", choices=list(get_classifiers()), default=None)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--sample", type=int, default=20000,
                   help="taille de l'échantillon d'entraînement (0 = tout)")
    p.add_argument("--select-k", type=int, default=None)
    a = p.parse_args()
    run(a.train, a.test, a.target, a.models, a.folds, a.sample or None, a.select_k)


if __name__ == "__main__":
    main()
