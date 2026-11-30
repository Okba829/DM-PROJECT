"""Tests des tests statistiques (src/stats_tests.py) : valeurs de reference calculees a la main."""
import math

import numpy as np
import pandas as pd
from scipy.stats import chi2

from src import stats_tests as st
from src.data_loader import load_nsl_kdd


def _cas(n_both_ok, a_seul, b_seul, n_both_ko):
    """Construit (y_true, pred_a, pred_b) avec les effectifs de la table de contingence voulus."""
    y = np.zeros(n_both_ok + a_seul + b_seul + n_both_ko, dtype=int)
    a, b = y.copy(), y.copy()
    i = n_both_ok
    a[i:i + a_seul] = 0
    b[i:i + a_seul] = 1               # A juste, B faux
    i += a_seul
    a[i:i + b_seul] = 1
    b[i:i + b_seul] = 0               # B juste, A faux
    i += b_seul
    a[i:] = 1
    b[i:] = 1                          # les deux faux
    return y, a, b


def test_mcnemar_exact_petit_effectif():
    # 10 divergences en faveur de A, 2 en faveur de B : p exact = 2 * (1 + 12 + 66) / 4096
    y, a, b = _cas(80, 10, 2, 8)
    r = st.mcnemar_test(y, a, b)
    assert (r["a_seul_correct"], r["b_seul_correct"]) == (10, 2)
    assert r["method"] == "binomial exact"
    assert abs(r["p_value"] - 158 / 4096) < 1e-9


def test_mcnemar_chi2_grand_effectif():
    # 40 contre 20 : statistique = (|40-20| - 1)^2 / 60
    y, a, b = _cas(100, 40, 20, 10)
    r = st.mcnemar_test(y, a, b)
    attendu = (20 - 1) ** 2 / 60
    assert r["method"].startswith("chi2")
    assert abs(r["statistic"] - attendu) < 1e-9
    assert abs(r["p_value"] - chi2.sf(attendu, 1)) < 1e-9


def test_mcnemar_predictions_identiques():
    y, a, _ = _cas(50, 0, 0, 5)
    r = st.mcnemar_test(y, a, a)
    assert r["p_value"] == 1.0 and r["a_seul_correct"] == 0


def test_correction_de_holm():
    assert np.allclose(st.holm_correction([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert max(st.holm_correction([0.9, 0.8])) <= 1.0


def _scores_separes():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"A": 0.90 + rng.uniform(0, 0.01, 10),
                         "B": 0.80 + rng.uniform(0, 0.01, 10),
                         "C": 0.70 + rng.uniform(0, 0.01, 10)})


def test_comparaison_detecte_des_modeles_clairement_differents():
    friedman, table = st.compare_scores(_scores_separes())
    assert friedman["p_value"] < 0.01
    assert len(table) == 3                                  # 3 paires pour 3 modeles
    assert set(table.columns) >= {"modele_a", "modele_b", "p_value", "p_holm", "significatif"}
    ligne = table[(table["modele_a"] == "A") & (table["modele_b"] == "C")].iloc[0]
    assert ligne["ecart_moyen_f1"] > 0.15 and ligne["significatif"]


def test_comparaison_modeles_identiques_non_significative():
    scores = pd.DataFrame({"A": [0.8] * 10, "B": [0.8] * 10})
    friedman, table = st.compare_scores(scores)
    assert math.isnan(friedman["p_value"])                  # Friedman exige au moins 3 modeles
    assert table.loc[0, "p_value"] == 1.0
    assert not table.loc[0, "significatif"]


def test_validation_croisee_forme_et_bornes(donnees_nsl_kdd_synthetiques):
    train, _ = donnees_nsl_kdd_synthetiques
    scores = st.cross_validate_scores(load_nsl_kdd(train), ["NaiveBayes", "DecisionTree"],
                                      target="bin", n_splits=3)
    assert scores.shape == (3, 2)
    assert list(scores.columns) == ["NaiveBayes", "DecisionTree"]
    assert scores.stack().between(0.0, 1.0).all()


def test_run_ecrit_les_fichiers(donnees_nsl_kdd_synthetiques, tmp_path):
    train, test = donnees_nsl_kdd_synthetiques
    out = st.run(train, test, target="bin",
                 model_names=["NaiveBayes", "DecisionTree", "LogisticRegression"],
                 n_splits=3, sample=None, results_dir=tmp_path)
    for nom in ("stats_cv_scores_bin.csv", "stats_cv_resume_bin.csv",
                "stats_wilcoxon_bin.csv", "stats_mcnemar_bin.csv"):
        assert (tmp_path / nom).exists(), nom
    assert len(out["wilcoxon"]) == 3 and len(out["mcnemar"]) == 3
