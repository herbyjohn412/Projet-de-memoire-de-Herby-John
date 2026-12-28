"""Coût asymétrique des erreurs (section 5.8, tableau 5.7).

SVM linéaire (C = 0,1) avec un poids omega sur la classe maligne : prédictions croisées des 569 observations, sur vingt
partitions en cinq plis. Le coût moyen vaut theta FN(omega) + FP(omega), où theta est le coût relatif d'un faux négatif.
"""
from fractions import Fraction

import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from commun.donnees import charger_wdbc
from commun.sorties import RESULTATS, ecrire_macros, ecrire_tableau, nombre

POIDS = [1, 2, 5, 10]
PARTITIONS = 20


def domaine(omega, fn, fp):
    """Bornes des theta >= 0 pour lesquels omega minimise le coût (None : borne infinie), ou None s'il n'y en a pas."""
    bas, haut = Fraction(0), None
    for autre in fn:
        # omega fait au moins aussi bien que l'autre poids si theta * a <= c
        a, c = fn[omega] - fn[autre], fp[autre] - fp[omega]
        if a > 0:
            haut = c / a if haut is None else min(haut, c / a)
        elif a < 0:
            bas = max(bas, c / a)
        elif c < 0:
            return None
    return None if haut is not None and bas > haut else (bas, haut)


if __name__ == "__main__":
    X, y = charger_wdbc()
    lignes = []
    for omega in POIDS:
        modele = make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1, class_weight={1: omega, -1: 1}))
        for graine in range(PARTITIONS):
            plis = StratifiedKFold(5, shuffle=True, random_state=graine)
            vn, fp, fn, vp = confusion_matrix(y, cross_val_predict(modele, X, y, cv=plis, n_jobs=-1), labels=[-1, 1]).ravel()
            lignes.append({"poids": omega, "graine": graine, "fn": fn, "fp": fp, "exactitude": 100 * (vn + vp) / len(y),
                           "rappel": 100 * vp / (vp + fn), "specificite": 100 * vn / (vn + fp)})
    ponderation = pd.DataFrame(lignes)
    ponderation.to_csv(RESULTATS / "ponderation.csv", index=False)
    moyennes = ponderation.groupby("poids")[["fn", "fp", "exactitude", "rappel", "specificite"]].mean()
    print(moyennes.round(2).to_string())
    ecrire_tableau("ch5_ponderation", "cccccc",
                   r"$\omega$ & Faux négatifs & Faux positifs & Exactitude (\%) & Rappel (\%) & Spécificité (\%)",
                   [[f"${omega}$"] + [f"${nombre(v)}$" for v in ligne] for omega, ligne in moyennes.iterrows()])

    # Les moyennes sont des multiples de 1/20 : les seuils sont calculés en fractions
    sommes = ponderation.groupby("poids")[["fn", "fp"]].sum()
    fn, fp = ({omega: Fraction(int(v), PARTITIONS) for omega, v in sommes[c].items()} for c in ("fn", "fp"))
    domaines = {omega: domaine(omega, fn, fp) for omega in POIDS}
    for omega, d in domaines.items():
        print(f"omega = {omega} :", "jamais préféré" if d is None else f"theta de {d[0]} à {d[1] or 'l’infini'}")

    fn_par_partition = ponderation.pivot(index="graine", columns="poids", values="fn")
    sans_gain = (fn_par_partition[5] >= fn_par_partition[2]).sum()
    print(f"partitions où passer de 2 à 5 n'évite aucun faux négatif : {sans_gain}")
    ecrire_macros("cout_asymetrique", {"seuilUn": nombre(float(domaines[1][1])), "seuilDeux": nombre(float(domaines[2][1])),
                                       "echangeSansGain": sans_gain})
