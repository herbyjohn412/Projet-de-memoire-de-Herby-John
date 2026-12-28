"""Stabilité des coefficients du SVM linéaire par bootstrap (section 5.7.3).

1000 tirages avec remise des 455 observations d'apprentissage. Sur chacun, les coefficients sont calculés avec C = 0,1,
puis avec C resélectionné par validation croisée. La standardisation est refaite à chaque ajustement.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from commun.donnees import VARIABLES, charger_wdbc, decouper_wdbc
from commun.sorties import RESULTATS, ecrire_macros, pourcent

TIRAGES = 1000
C_RETENU = 0.1
GRILLE = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def coefficients(X, y, C):
    return SVC(kernel="linear", C=C).fit(StandardScaler().fit_transform(X), y).coef_[0]


def choisir_C(X, y, origine, graine):
    """Les copies d'une même observation restent dans le même pli : elles ne servent pas à la fois à ajuster et à valider."""
    scores = np.zeros(len(GRILLE))
    for app, val in StratifiedGroupKFold(5, shuffle=True, random_state=graine).split(X, y, groups=origine):
        standardiseur = StandardScaler().fit(X[app])
        Z_app, Z_val = standardiseur.transform(X[app]), standardiseur.transform(X[val])
        scores += [SVC(kernel="linear", C=C).fit(Z_app, y[app]).score(Z_val, y[val]) for C in GRILLE]
    return GRILLE[np.argmax(scores.round(10))]      # à égalité, le plus petit C


def tirage(X, y, indices, graine):
    X, y = X[indices], y[indices]
    C = choisir_C(X, y, indices, graine)
    return coefficients(X, y, C_RETENU), C, coefficients(X, y, C)


def rangs(W):
    """Rang des coefficients par valeur absolue décroissante, sur chaque ligne."""
    return (-np.abs(W)).argsort(axis=-1).argsort(axis=-1) + 1


def resumer(W, reference):
    return pd.DataFrame({"coefficient": reference, "rang": rangs(reference),
                         "meme_signe": (np.sign(W) == np.sign(reference)).mean(axis=0),
                         "coef_2.5": np.percentile(W, 2.5, axis=0), "coef_97.5": np.percentile(W, 97.5, axis=0),
                         "rang_2.5": np.percentile(rangs(W), 2.5, axis=0),
                         "rang_97.5": np.percentile(rangs(W), 97.5, axis=0)},
                        index=VARIABLES).sort_values("rang")


if __name__ == "__main__":
    X_app, _, y_app, _ = decouper_wdbc(*charger_wdbc())
    n = len(y_app)
    rng = np.random.default_rng(0)
    echantillons = [rng.integers(0, n, n) for _ in range(TIRAGES)]
    sorties = Parallel(n_jobs=-1)(delayed(tirage)(X_app, y_app, indices, k) for k, indices in enumerate(echantillons))
    W_fixe, C_choisis, W_choisi = (np.array(s) for s in zip(*sorties))

    reference = coefficients(X_app, y_app, C_RETENU)
    fixe, choisi = resumer(W_fixe, reference), resumer(W_choisi, reference)
    fixe.to_csv(RESULTATS / "bootstrap_C_fixe.csv", index_label="variable")
    choisi.to_csv(RESULTATS / "bootstrap_C_reselectionne.csv", index_label="variable")
    choix = pd.Series(C_choisis, name="C").value_counts().sort_index().rename("tirages")
    choix.to_csv(RESULTATS / "bootstrap_C_choisis.csv")
    print(fixe.round(3).to_string(), choisi.round(3).to_string(), choix.to_string(), sep="\n\n")

    def intervalle_rang(variable):
        return rf"[{fixe.loc[variable, 'rang_2.5']:.0f}\,;\,{fixe.loc[variable, 'rang_97.5']:.0f}]"

    premiers = choisi.meme_signe.head(12)
    ecrire_macros("bootstrap", {
        "bootInstables": (fixe.meme_signe < 0.95).sum(),
        "bootTexture": intervalle_rang("texture_max"),
        "bootSymetrie": intervalle_rang("symetrie_max"),
        "bootConcavite": intervalle_rang("concavite_moy"),
        "rebootStables": (premiers > 0.99).sum(),
        "rebootMin": pourcent(premiers.min(), 1),
        "rebootMinVar": premiers.idxmin().replace("_", r"\_"),
        "rebootMaxAutres": pourcent(premiers[premiers <= 0.99].max(), 1),
        "rebootPartC": pourcent((C_choisis == C_RETENU).mean(), 0)})
