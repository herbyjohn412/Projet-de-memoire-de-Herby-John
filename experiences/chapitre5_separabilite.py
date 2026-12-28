"""Séparabilité linéaire et marge dure sur Breast Cancer Wisconsin (section 5.7.2).

Échantillons : les 569 observations, puis les 455 d'apprentissage, chacun standardisé avec ses propres moyennes et
écarts-types. La solution à marge dure, contrôlée en arithmétique exacte, établit aussi la séparabilité.
Cette étude ne sert à choisir aucun modèle.
"""
from fractions import Fraction

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from commun.donnees import GRAINE, charger_wdbc, decouper_wdbc
from commun.exact import colonnes_gram, en_rationnels, solution_kkt
from commun.solveurs import est_separable
from commun.sorties import RESULTATS, ecrire_macros, nombre


def largeur(svm):
    return 2 / np.linalg.norm(svm.coef_[0])


def marge_dure_exacte(Z, y):
    """SVC propose l'ensemble des vecteurs supports ; le système KKT est résolu et contrôlé en rationnels."""
    supports = SVC(kernel="linear", C=1e8, tol=1e-8).fit(Z, y).support_.tolist()
    K = colonnes_gram([en_rationnels(z) for z in Z], supports)
    alpha, _, _, _ = solution_kkt(K, [int(s) for s in y], supports)
    norme2 = sum(alpha, Fraction(0))        # à l'optimum de la marge dure, ||w||² est la somme des alpha_i
    return 2 / float(norme2) ** 0.5, len(supports), float(max(alpha))


if __name__ == "__main__":
    X, y = charger_wdbc()
    X_app, _, y_app, _ = decouper_wdbc(X, y)

    lignes = []
    for A, etiquettes in ((X, y), (X_app, y_app)):
        Z = StandardScaler().fit_transform(A)
        largeur_dure, nb_supports, alpha_max = marge_dure_exacte(Z, etiquettes)
        souple = SVC(kernel="linear", C=0.1).fit(Z, etiquettes)
        lignes.append({"effectif": len(etiquettes), "separable": est_separable(Z, etiquettes), "largeur_dure": largeur_dure,
                       "supports": nb_supports, "alpha_max": alpha_max, "largeur_C_0.1": largeur(souple),
                       "erreurs_C_0.1": (souple.predict(Z) != etiquettes).sum()})
    resultats = pd.DataFrame(lignes).set_index("effectif")
    resultats.to_csv(RESULTATS / "separabilite_wdbc.csv")
    print(resultats.T.to_string())

    # C = 1000 donne la marge dure si aucun alpha_i n'atteint C et si toutes les marges fonctionnelles valent au moins 1
    plis = StratifiedKFold(5, shuffle=True, random_state=GRAINE)
    ensembles = [np.arange(len(y_app))] + [app for app, _ in plis.split(X_app, y_app)]
    for numero, i in enumerate(ensembles):
        Z = StandardScaler().fit_transform(X_app[i])
        svm = SVC(kernel="linear", C=1000).fit(Z, y_app[i])
        print("C = 1000,", f"pli {numero}" if numero else "455 observations",
              f": alpha maximal {np.abs(svm.dual_coef_).max():.1f}, marge fonctionnelle minimale "
              f"{(y_app[i] * svm.decision_function(Z)).min():.4f}, largeur {largeur(svm):.4f}")

    toutes, app = resultats.loc[569], resultats.loc[455]
    ecrire_macros("separabilite", {
        "sepDure": nombre(toutes.largeur_dure, 4), "sepSouple": nombre(toutes["largeur_C_0.1"], 4),
        "sepRapport": f"{round(toutes['largeur_C_0.1'] / toutes.largeur_dure, -1):.0f}",
        "sepDureApp": nombre(app.largeur_dure, 4), "sepChute": f"{app.largeur_dure / toutes.largeur_dure:.0f}"})
