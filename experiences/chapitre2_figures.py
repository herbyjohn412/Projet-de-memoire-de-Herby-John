"""Figures 2.1 à 2.5 : hyperplans séparateurs, marge et vecteurs supports."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import SVC

from commun.donnees import GRAINE
from commun.graphiques import (ENCRE, GRIS, HYPERPLAN, MARGE, VERT, appliquer_charte, axes_a_virgule, enregistrer,
                               entourer, nuage)
from commun.sorties import DONNEES

BORDS = np.array([0.0, 5.0])


def donnees_separables():
    """Points uniformes sur [0, 5]², étiquetés par la droite x2 = x1 + 1, sans ceux qui en sont trop proches."""
    rng = np.random.RandomState(GRAINE)
    x1, x2 = rng.rand(150) * 5, rng.rand(150) * 5
    ecart = x2 - x1 - 1
    y = np.where(ecart > 0, 1, -1)
    # Huit étiquettes inversées, pour la figure 2.5 seulement
    y_bruite = y.copy()
    y_bruite[[30, 43, 61, 67, 72, 125, 129, 130]] *= -1
    gardes = np.abs(ecart) > 0.2
    return np.column_stack([x1, x2])[gardes], y[gardes], y_bruite[gardes]


def cadre(ax):
    ax.set(xlim=(-0.08, 5.08), ylim=(-0.08, 5.08), xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    ax.grid(True)


def legende_a_droite(ax):
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=2.6, labelspacing=0.7)


def tracer_svm(ax, svm, x1, nom_frontiere, nom_marges):
    """Droites w.x + b = k pour k = 0, 1 et -1."""
    w, b = svm.coef_[0], svm.intercept_[0]
    ax.plot(x1, (-b - w[0] * x1) / w[1], **HYPERPLAN, label=nom_frontiere)
    ax.plot(x1, (1 - b - w[0] * x1) / w[1], **MARGE, label=nom_marges)
    ax.plot(x1, (-1 - b - w[0] * x1) / w[1], **MARGE)


def figures_2_1_et_2_2(X, y):
    for nom, avec_droite in (("ch2_donnees", False), ("ch2_separateur", True)):
        figure, ax = plt.subplots(figsize=(2.85, 3.2))
        figure.subplots_adjust(left=0.13, right=0.985, bottom=0.21, top=0.985)
        nuage(ax, X, y, 15)
        if avec_droite:
            ax.plot(BORDS, BORDS + 1, **HYPERPLAN, label="$x_2=x_1+1$")
        cadre(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, columnspacing=1, handletextpad=0.3,
                  handlelength=1.6)
        enregistrer(figure, nom, rogner=False)      # les deux figures sont placées côte à côte


def figure_2_3(X, y):
    droites = [(1, 1, ENCRE, "-", "$x_2=x_1+1$"),
               (0.88, 1.28, VERT, (0, (6, 2)), r"$x_2=0{,}88\,x_1+1{,}28$"),
               (1.08, 0.70, "#7A3E9D", (0, (6, 1.5, 1, 1.5)), r"$x_2=1{,}08\,x_1+0{,}70$"),
               (1.16, 0.53, GRIS, (0, (1, 1.2)), r"$x_2=1{,}16\,x_1+0{,}53$")]
    figure, ax = plt.subplots(figsize=(4.9, 3.3))
    nuage(ax, X, y, 17)
    for pente, ordonnee, couleur, trait, nom in droites:
        if (y * (X[:, 1] - pente * X[:, 0] - ordonnee)).min() <= 0:
            raise ValueError(f"La droite {nom} ne sépare pas les données.")
        ax.plot(BORDS, pente * BORDS + ordonnee, color=couleur, ls=trait, lw=1.5, label=nom)
    cadre(ax)
    legende_a_droite(ax)
    enregistrer(figure, "ch2_plusieurs_separateurs")


def figure_2_4():
    """Points relevés au pixel sur donnees/figure_2_4.png ; l'hyperplan est le SVM à marge dure de ces points."""
    releve = pd.read_csv(DONNEES / "figure_2_4.csv")
    # Repères des axes : x1 = 1,5 et 3,5 aux colonnes 179 et 1148 ; x2 = 4,5 et 1 aux lignes 45 et 514
    X = np.column_stack([1.5 + (releve.colonne - 179) * 2 / 969, 4.5 - (releve.ligne - 45) * 3.5 / 469])
    y = releve.classe.to_numpy()
    svm = SVC(kernel="linear", C=1e8, tol=1e-8).fit(X, y)
    w = svm.coef_[0]
    largeur = 2 / np.linalg.norm(w)
    print(f"figure 2.4 : {len(svm.support_)} vecteurs supports, largeur de bande {largeur:.4f}")

    figure, ax = plt.subplots(figsize=(4.9, 3.9))
    nuage(ax, X, y, 20)
    entourer(ax, X[svm.support_], "vecteurs supports", 70)
    bords = np.array([1.22, 3.71])
    tracer_svm(ax, svm, bords, "$H(w,b)$", "$H^+$ et $H^-$")
    bas = np.array([1.62, (-1 - svm.intercept_[0] - w[0] * 1.62) / w[1]])
    haut = bas + 2 * w / (w @ w)                    # segment normal aux hyperplans, de longueur M
    ax.annotate("", haut, bas, zorder=5,
                arrowprops={"arrowstyle": "<->", "color": ENCRE, "lw": 0.9, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})
    ax.text(haut[0] - 0.03, haut[1] + 0.06, "$M$", ha="center", va="bottom")
    ax.set(xlim=bords, ylim=(0.5, 4.55), xlabel="$x_1$", ylabel="$x_2$", aspect="equal", xticks=[1.5, 2, 2.5, 3, 3.5])
    axes_a_virgule(ax)
    ax.grid(True)
    legende_a_droite(ax)
    enregistrer(figure, "ch2_marge")


def figure_2_5(X, y):
    svm = SVC(kernel="linear", C=1.0, tol=1e-6).fit(X, y)
    print(f"figure 2.5 : {len(svm.support_)} vecteurs supports, {(svm.predict(X) != y).sum()} points mal classés")
    figure, ax = plt.subplots(figsize=(4.9, 3.3))
    nuage(ax, X, y, 17)
    entourer(ax, X[svm.support_], "vecteurs supports", 52)
    tracer_svm(ax, svm, BORDS, "$g(x)=0$", r"$g(x)=\pm1$")
    cadre(ax)
    legende_a_droite(ax)
    enregistrer(figure, "ch2_marge_souple")


if __name__ == "__main__":
    appliquer_charte()
    X, y, y_bruite = donnees_separables()
    figures_2_1_et_2_2(X, y)
    figure_2_3(X, y)
    figure_2_4()
    figure_2_5(X, y_bruite)
