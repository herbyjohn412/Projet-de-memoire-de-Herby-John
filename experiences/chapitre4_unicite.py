"""Unicité de la solution duale pour DS3 (proposition 4.4.1), en arithmétique exacte.

SVC propose les ensembles d'indices libres et saturés. Le système KKT est ensuite résolu en rationnels ;
la complémentarité stricte et la régularité du système donnent l'unicité, indépendamment du solveur.
"""
import math

import numpy as np
import pandas as pd
from sklearn.svm import SVC

from commun.donnees import donnees_simulees, separer_et_standardiser
from commun.exact import colonnes_gram, en_rationnels, produit_scalaire, solution_kkt
from commun.sorties import RESULTATS, ecrire_macros, nombre

D, R, C = 2, 0, 1       # réglage retenu au chapitre 4, avec gamma = 1

X, _, y, _ = separer_et_standardiser(*donnees_simulees()["DS3"])
svc = SVC(kernel="poly", degree=D, gamma=1, coef0=R, C=C, tol=1e-10).fit(X, y)
multiplicateurs = np.abs(svc.dual_coef_[0])
eps = 1e-5 * multiplicateurs.max()
libres = svc.support_[(multiplicateurs > eps) & (multiplicateurs < C - eps)].tolist()
satures = svc.support_[multiplicateurs >= C - eps].tolist()

X, y = [en_rationnels(x) for x in X], [int(s) for s in y]
K = colonnes_gram(X, libres + satures, lambda u, v: (produit_scalaire(u, v) + R) ** D)
alpha, b, m, determinant = solution_kkt(K, y, libres, satures, C)       # erreur si le système est singulier

nuls = [i for i, a in enumerate(alpha) if a == 0]
stricte = (all(0 < alpha[i] < C and m[i] == 1 for i in libres)
           and all(m[i] > 1 for i in nuls) and all(m[i] < 1 for i in satures))
if not stricte:
    raise SystemExit("La complémentarité n'est pas stricte : l'unicité n'est pas établie.")

resultat = {"libres": len(libres), "satures": len(satures), "nuls": len(nuls), "determinant": float(determinant),
            "b": float(b), "ecart_min_a_1": float(min(abs(m[i] - 1) for i in nuls + satures))}
pd.DataFrame([resultat]).to_csv(RESULTATS / "ds3_unicite.csv", index=False)
print(pd.Series(resultat).to_string())

minorant = math.floor(resultat["ecart_min_a_1"] * 1e4) / 1e4
ecrire_macros("unicite", {"uniLibres": len(libres), "uniSatures": len(satures), "uniNuls": len(nuls),
                          "uniEcart": nombre(minorant, 4)})
