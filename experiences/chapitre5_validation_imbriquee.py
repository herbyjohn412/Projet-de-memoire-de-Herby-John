"""Validation croisée imbriquée des cinq méthodes sur les 569 observations (section 5.5).

Cinq répétitions. La boucle externe évalue ; la boucle interne choisit les hyperparamètres par l'exactitude.
La standardisation est réajustée dans chaque pli, interne comme externe.
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from commun.donnees import charger_wdbc
from commun.sorties import RESULTATS, ecrire_macros, nombre

C_NOYAU = [0.01, 0.1, 1, 10, 100]
METHODES = {
    "logit": (LogisticRegression(max_iter=5000), {"C": [0.001, 0.01, 0.1, 1, 10, 100]}),
    "lineaire": (SVC(kernel="linear"), {"C": [0.001, 0.01, 0.1, 1, 10, 100, 1000]}),
    "gaussien": (SVC(kernel="rbf"), {"C": C_NOYAU, "gamma": [0.001, 0.01, 0.1, 1, 10]}),
    "polynomial": (SVC(kernel="poly", gamma="scale"), {"C": C_NOYAU, "degree": [2, 3, 4, 5, 6], "coef0": [0, 0.1, 1]}),
    "knn": (KNeighborsClassifier(), {"n_neighbors": list(range(1, 16, 2))}),
}


def evaluer(estimateur, grille, X, y, repetition):
    """Résultats des cinq plis externes d'une répétition."""
    externe = StratifiedKFold(5, shuffle=True, random_state=100 + repetition)
    interne = StratifiedKFold(5, shuffle=True, random_state=repetition)
    lignes = []
    for pli, (app, val) in enumerate(externe.split(X, y)):
        modele = Pipeline([("std", StandardScaler()), ("clf", estimateur)])
        recherche = GridSearchCV(modele, {f"clf__{nom}": valeurs for nom, valeurs in grille.items()},
                                 cv=interne, scoring="accuracy", n_jobs=-1).fit(X[app], y[app])
        vn, fp, fn, vp = confusion_matrix(y[val], recherche.predict(X[val]), labels=[-1, 1]).ravel()
        reglage = {nom.removeprefix("clf__"): valeur for nom, valeur in recherche.best_params_.items()}
        lignes.append({"repetition": repetition, "pli": pli, "exactitude": (vn + vp) / len(val), "rappel": vp / (vp + fn),
                       "vn": vn, "fp": fp, "fn": fn, "vp": vp, **reglage})
    return lignes


if __name__ == "__main__":
    X, y = charger_wdbc()
    lignes = [{"modele": nom, **ligne} for nom, (estimateur, grille) in METHODES.items()
              for repetition in range(5) for ligne in evaluer(estimateur, grille, X, y, repetition)]
    plis = pd.DataFrame(lignes)
    plis.to_csv(RESULTATS / "validation_imbriquee.csv", index=False)

    moyennes = 100 * plis.groupby("modele")[["exactitude", "rappel"]].mean()
    print(moyennes.round(2).to_string())

    macros = {}
    for nom, commande in (("logit", "imbLogit"), ("lineaire", "imbLin"), ("gaussien", "imbRbf"), ("polynomial", "imbPoly")):
        macros[f"{commande}Ex"] = nombre(moyennes.exactitude[nom])
        macros[f"{commande}ExEn"] = f"{moyennes.exactitude[nom]:.2f}"       # point décimal, pour le résumé en anglais
        if nom in ("logit", "lineaire"):
            macros[f"{commande}Ra"] = nombre(moyennes.rappel[nom])
            macros[f"{commande}RaEn"] = f"{moyennes.rappel[nom]:.2f}"
    macros["imbPolyRun"] = (plis[plis.modele == "polynomial"].coef0 == 1).sum()
    ecrire_macros("imbriquee", macros)
