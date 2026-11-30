"""Chargement et étiquetage des fichiers NSL-KDD."""
import os

import pandas as pd

from .config import ATTACK_TO_CLASS, COLS


def _detect_separator(path):
    """Séparateur du fichier : virgule (fichiers d'origine) ou tabulation (certaines copies).

    La décision se fait sur la première ligne ; un objet fichier (non un chemin) est lu
    comme du CSV à virgules.
    """
    if not isinstance(path, (str, os.PathLike)):
        return ","
    with open(path, encoding="utf-8", errors="replace") as f:
        first_line = f.readline()
    return "\t" if first_line.count("\t") > first_line.count(",") else ","


def load_nsl_kdd(path, drop_duplicates=True):
    """Lit un fichier NSL-KDD (sans en-tête, séparé par des virgules ou des tabulations)
    et ajoute deux cibles :
    - ``cls`` : normal / DoS / Probe / R2L / U2R (multiclasse)
    - ``bin`` : 0 = normal, 1 = attaque (binaire)
    """
    df = pd.read_csv(path, names=COLS, header=None, sep=_detect_separator(path))
    df = df.drop(columns="difficulty")
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    lab = df["label"].astype(str).str.strip().str.lower()
    df["cls"] = lab.map(ATTACK_TO_CLASS).fillna("Other")
    df.loc[lab == "normal", "cls"] = "normal"
    df["bin"] = (lab != "normal").astype(int)
    return df


def class_distribution(df, target="cls"):
    """Effectifs et pourcentages par classe."""
    counts = df[target].value_counts()
    return pd.DataFrame({"effectif": counts, "pourcentage": (100 * counts / len(df)).round(2)})
