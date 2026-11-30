"""Tests de l'étiquetage : familles d'attaques (cls) et cible binaire (bin)."""
import pandas as pd

from src.config import ATTACK_TO_CLASS, COLS
from src.data_loader import load_nsl_kdd


def _ligne(label, duration=0):
    """Une ligne NSL-KDD valide : 41 attributs, étiquette, niveau de difficulté."""
    valeurs = [duration, "tcp", "http", "SF"] + [0] * 37 + [label, 21]
    assert len(valeurs) == len(COLS)
    return valeurs


def _fichier(tmp_path, labels):
    # La durée varie pour que drop_duplicates ne supprime aucune ligne.
    lignes = [_ligne(label, i) for i, label in enumerate(labels)]
    chemin = tmp_path / "KDDTest+.txt"
    pd.DataFrame(lignes).to_csv(chemin, header=False, index=False)
    return chemin


def test_noms_d_attaques_vers_familles(tmp_path):
    labels = ["normal", "neptune", "satan", "guess_passwd", "rootkit"]
    df = load_nsl_kdd(_fichier(tmp_path, labels))
    assert df["cls"].tolist() == ["normal", "DoS", "Probe", "R2L", "U2R"]
    assert df["bin"].tolist() == [0, 1, 1, 1, 1]


def test_casse_et_espaces_ignores(tmp_path):
    df = load_nsl_kdd(_fichier(tmp_path, ["Normal", "NORMAL", " normal"]))
    assert df["cls"].tolist() == ["normal"] * 3
    assert df["bin"].tolist() == [0, 0, 0]


def test_etiquette_generique_donne_other_mais_bin_correct(tmp_path):
    """Fichier à étiquettes binaires (Attack/Normal) : bin reste correct, cls non."""
    df = load_nsl_kdd(_fichier(tmp_path, ["Attack", "Normal"]))
    assert df["bin"].tolist() == [1, 0]
    assert df["cls"].tolist() == ["Other", "normal"]


def test_taxonomie_ne_contient_que_les_quatre_familles():
    assert set(ATTACK_TO_CLASS.values()) == {"normal", "DoS", "Probe", "R2L", "U2R"}
