"""Jeux de données : DS1, DS2, DS3 (chapitre 4) et Breast Cancer Wisconsin (chapitre 5)."""
import numpy as np
from sklearn.datasets import load_breast_cancer, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

GRAINE = 42

MESURES = ["rayon", "texture", "perimetre", "aire", "lissage", "compacite", "concavite",
           "points_concaves", "symetrie", "dimension_fractale"]
VARIABLES = [f"{mesure}_{statistique}" for statistique in ("moy", "es", "max") for mesure in MESURES]
LIBELLES = ["rayon", "texture", "périmètre", "aire", "lissage", "compacité", "concavité",
            "points concaves", "symétrie", "dimension fractale"]


def deux_gaussiennes(rng, n, mu, sigma):
    """n/2 points de N((-mu, 0), sigma² I), classe -1, puis n/2 points de N((mu, 0), sigma² I), classe +1."""
    negatifs = rng.randn(n // 2, 2) * sigma + np.array([-mu, 0.0])
    positifs = rng.randn(n // 2, 2) * sigma + np.array([mu, 0.0])
    X = np.vstack([negatifs, positifs])
    y = np.repeat([-1.0, 1.0], n // 2)
    return X, y


def donnees_simulees():
    """DS1 et DS2 sont tirés dans cet ordre par un même générateur ; DS3 est tiré séparément."""
    rng = np.random.RandomState(GRAINE)
    ds1 = deux_gaussiennes(rng, 120, 4.0, 1.0)
    ds2 = deux_gaussiennes(rng, 200, 1.2, 0.8)
    X, y = make_circles(n_samples=200, noise=0.12, factor=0.4, random_state=GRAINE)
    ds3 = X, 2.0 * y - 1.0          # disque central : +1 ; couronne : -1
    return {"DS1": ds1, "DS2": ds2, "DS3": ds3}


def separer_et_standardiser(X, y):
    """Découpage stratifié 75/25, puis standardisation ajustée sur l'apprentissage seul."""
    X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=GRAINE, stratify=y)
    standardiseur = StandardScaler().fit(X_app)
    return standardiseur.transform(X_app), standardiseur.transform(X_test), y_app, y_test


def charger_wdbc():
    """569 observations, 30 variables ; +1 : tumeur maligne, -1 : tumeur bénigne."""
    base = load_breast_cancer()
    return base.data, np.where(base.target == 0, 1, -1)


def decouper_wdbc(X, y):
    """Découpage stratifié 80/20 : 455 observations d'apprentissage et 114 de test, non standardisées."""
    return train_test_split(X, y, test_size=0.2, random_state=GRAINE, stratify=y)
