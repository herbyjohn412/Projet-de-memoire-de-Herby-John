"""Figures 5.1 à 5.4 : histogrammes et corrélations des 30 variables, sur les 569 observations."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from commun.donnees import LIBELLES, VARIABLES, charger_wdbc
from commun.graphiques import (BLEU, DIVERGENTE, ENCRE, LARGEUR_TEXTE, appliquer_charte, axes_a_virgule, enregistrer)
from commun.sorties import RESULTATS


def histogrammes(X, suffixe):
    figure, axes = plt.subplots(4, 3, figsize=(LARGEUR_TEXTE, 4.2))
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.06, top=0.95, hspace=0.85, wspace=0.24)
    for ax, x, titre in zip(axes.flat, X.T, LIBELLES):
        ax.hist(x, bins=30, color=BLEU, edgecolor="white", linewidth=0.3)
        ax.set_title(titre, pad=3)
        ax.locator_params(axis="x", nbins=5)
        ax.locator_params(axis="y", nbins=3)
        axes_a_virgule(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Effectif")
    for ax in axes.flat[len(LIBELLES):]:
        ax.set_visible(False)
    enregistrer(figure, f"ch5_histogrammes_{suffixe}", rogner=False)


def matrice_correlation(R):
    """Triangle inférieur ; les corrélations d'au moins 0,90 en valeur absolue sont écrites en centièmes."""
    p = len(R)
    figure, ax = plt.subplots(figsize=(LARGEUR_TEXTE, 5.7))
    figure.subplots_adjust(left=0.2, right=0.99, bottom=0.175, top=0.995)
    image = ax.imshow(np.ma.masked_where(np.triu(np.ones((p, p), dtype=bool)), R), cmap=DIVERGENTE, vmin=-1, vmax=1)
    for i in range(p):
        for j in range(i):
            if abs(R[i, j]) >= 0.9:
                ax.text(j, i, f"{100 * R[i, j]:.0f}", ha="center", va="center", fontsize=6.3, color="white")
            elif R[i, j] < 0:       # tiret : signe négatif lisible en niveaux de gris
                ax.plot([j - 0.16, j + 0.16], [i, i], color=ENCRE, lw=0.6)

    noms = [libelle.replace("dimension", "dim.") for libelle in LIBELLES] * 3
    ax.set_xticks(range(p), noms, rotation=90, fontsize=7.6)
    ax.set_yticks(range(p), noms, fontsize=7.6)
    ax.tick_params(length=0, pad=2)
    ax.spines[:].set_visible(False)
    for limite in (9.5, 19.5):
        ax.plot([-0.5, limite], [limite, limite], color=ENCRE, lw=0.7)
        ax.plot([limite, limite], [limite, p - 0.5], color=ENCRE, lw=0.7)
    for k, groupe in enumerate(("Moyenne", "Erreur standard", "Valeur extrême")):
        ax.text(-8.3, 4.5 + 10 * k, groupe, rotation=90, ha="center", va="center", fontsize=9.5, fontweight="bold")
        ax.text(4.5 + 10 * k, 36.6, groupe, ha="center", va="center", fontsize=9.5, fontweight="bold")

    barre = figure.colorbar(image, cax=ax.inset_axes([0.60, 0.90, 0.36, 0.022]), orientation="horizontal",
                            ticks=[-1, -0.5, 0, 0.5, 1])
    barre.ax.set_xticklabels(["−1", "−0,5", "0", "0,5", "1"])
    barre.outline.set_visible(False)
    barre.set_label("Corrélation linéaire", labelpad=3)
    barre.ax.xaxis.set_label_position("top")
    enregistrer(figure, "ch5_correlations", rogner=False)


if __name__ == "__main__":
    appliquer_charte()
    X, _ = charger_wdbc()
    for groupe, suffixe in enumerate(("moy", "es", "max")):
        histogrammes(X[:, 10 * groupe:10 * (groupe + 1)], suffixe)

    R = np.corrcoef(X.T)
    pd.DataFrame(R, VARIABLES, VARIABLES).to_csv(RESULTATS / "correlations.csv", index_label="variable")
    print("couples de corrélation supérieure ou égale à 0,90 en valeur absolue :",
          (np.abs(R[np.tril_indices(30, -1)]) >= 0.9).sum())
    matrice_correlation(R)
