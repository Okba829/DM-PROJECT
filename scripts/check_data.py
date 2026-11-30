"""Vérifie que les fichiers NSL-KDD de data/ sont utilisables avant de lancer les expériences.

Usage : python scripts/check_data.py

Contrôle que KDDTest+.txt contient de vrais noms d'attaques (neptune, smurf...) et non
seulement « Attack/Normal ». Avec une étiquette générique, les cibles multiclasses (cls) et
l'expérience sur les attaques inconnues ne sont pas calculables.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import TEST_FILE, TRAIN_FILE  # noqa: E402
from src.data_loader import load_nsl_kdd  # noqa: E402

FAMILLES = {"normal", "DoS", "Probe", "R2L", "U2R"}


def verifier(chemin, nom):
    """Retourne la liste des problèmes détectés pour un fichier (liste vide = OK)."""
    if not Path(chemin).exists():
        return [f"{nom} : fichier introuvable ({chemin})"]
    df = load_nsl_kdd(chemin)
    problemes = []
    repartition = df["cls"].value_counts()
    print(f"\n{nom} : {len(df)} lignes")
    print(repartition.to_string())
    manquantes = FAMILLES - set(repartition.index)
    if manquantes:
        problemes.append(f"{nom} : familles absentes {sorted(manquantes)}")
    if "Other" in repartition.index:
        part = repartition["Other"] / len(df)
        problemes.append(f"{nom} : {part:.1%} des lignes sans famille connue (« Other »)")
    return problemes


def main():
    problemes = verifier(TRAIN_FILE, "KDDTrain+") + verifier(TEST_FILE, "KDDTest+")
    print()
    if problemes:
        print("PROBLÈMES :")
        for p in problemes:
            print(" -", p)
        print("\nSi KDDTest+ se termine par « Attack » ou « Normal », remplacez-le par la "
              "version avec noms d'attaques (voir docs/DONNEES.md).")
        return 1
    print("Données OK : les cinq classes sont présentes dans les deux fichiers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
