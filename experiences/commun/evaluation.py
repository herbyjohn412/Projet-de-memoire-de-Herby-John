"""Mesures de classification et validation croisée. La classe positive est +1."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from commun.donnees import GRAINE


def mesures(modele, X_app, y_app, X_test, y_test):
    """Mesures d'un modèle déjà entraîné. Le score est la fonction de décision ou, à défaut, une probabilité."""
    prediction = modele.predict(X_test)
    if hasattr(modele, "decision_function"):
        score = modele.decision_function(X_test)
    else:
        score = modele.predict_proba(X_test)[:, 1]
    vn, fp, fn, vp = confusion_matrix(y_test, prediction, labels=[-1, 1]).ravel()
    return {"app": accuracy_score(y_app, modele.predict(X_app)), "exactitude": accuracy_score(y_test, prediction),
            "precision": precision_score(y_test, prediction, zero_division=np.nan),
            "rappel": recall_score(y_test, prediction),
            "f1": f1_score(y_test, prediction), "auc": float(roc_auc_score(y_test, score)),
            "vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp)}


def validation_croisee(creer_modele, X, y):
    """Exactitude sur cinq plis : moyenne et écart-type. La standardisation est réajustée dans chaque pli."""
    scores = []
    for app, val in StratifiedKFold(5, shuffle=True, random_state=GRAINE).split(X, y):
        standardiseur = StandardScaler().fit(X[app])
        modele = creer_modele().fit(standardiseur.transform(X[app]), y[app])
        scores.append(accuracy_score(y[val], modele.predict(standardiseur.transform(X[val]))))
    return np.mean(scores), np.std(scores)
