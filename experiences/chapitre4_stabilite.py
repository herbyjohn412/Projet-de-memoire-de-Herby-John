"""Stabilité de f* sur DS3 (tableau 4.9), en regard du théorème 3.4.1.

Les observations standardisées x_i sont remplacées par x_i + eps z_i, z_i gaussien centré réduit, à étiquettes, noyau
et C fixés. Les cinquante tirages de z sont les mêmes pour les quatre valeurs de eps.
"""
import numpy as np
import pandas as pd
from sklearn.svm import SVC

from commun.donnees import donnees_simulees, separer_et_standardiser
from commun.solveurs import noyau_polynomial
from commun.sorties import RESULTATS, ecrire_macros, ecrire_tableau, nombre, scientifique

X, _, y, _ = separer_et_standardiser(*donnees_simulees()["DS3"])
K = noyau_polynomial(d=2, r=0)


def coefficients(X):
    """c_i = alpha_i y_i, solution du dual pour les observations X."""
    svc = SVC(kernel="poly", degree=2, gamma=1, coef0=0, C=1, tol=1e-10).fit(X, y)
    c = np.zeros(len(y))
    c[svc.support_] = svc.dual_coef_[0]
    return c


c = coefficients(X)
norme2 = c @ K(X, X) @ c
rng = np.random.default_rng(0)
tirages = [rng.standard_normal(X.shape) for _ in range(50)]

lignes = []
for eps in (1e-1, 1e-2, 1e-3, 1e-4):
    for numero, Z in enumerate(tirages):
        X_eps = X + eps * Z
        c_eps = coefficients(X_eps)
        ecart2 = c_eps @ K(X_eps, X_eps) @ c_eps - 2 * c_eps @ K(X_eps, X) @ c + norme2
        lignes.append({"eps": eps, "tirage": numero, "ecart": np.sqrt(max(0.0, ecart2))})
ecarts = pd.DataFrame(lignes)
ecarts.to_csv(RESULTATS / "ds3_stabilite.csv", index=False)

resume = ecarts.groupby("eps").ecart.agg(["mean", "max"]).sort_index(ascending=False)
print(f"norme de f* : {np.sqrt(norme2):.4f}")
print(resume.to_string())

ecrire_tableau("ch4_stabilite", "ccc", r"$\varepsilon$ & Moyenne & Maximum",
               [[f"$10^{{{round(np.log10(eps))}}}$", f"${scientifique(ligne['mean'])}$", f"${scientifique(ligne['max'])}$"]
                for eps, ligne in resume.iterrows()])
ecrire_macros("stabilite", {"stabNorme": nombre(np.sqrt(norme2))})
