"""Charte graphique commune. Les figures sont dessinées à leur taille d'impression."""
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from commun.sorties import FIGURES

BLEU, ORANGE, VERT = "#2B5DA8", "#C8691C", "#2F8F6B"
ENCRE, GRIS, GRILLE = "#1A1A1A", "#6B6B6B", "#E3E3E3"
BLEUS = LinearSegmentedColormap.from_list("bleus", ["#FFFFFF", "#C9D7EC", "#7A9ACB", "#2B5DA8", "#163264"])
DIVERGENTE = LinearSegmentedColormap.from_list("divergente", ["#1F4E99", "#8FB0DA", "#F4F4F4", "#E3A08C", "#A8321F"])
LARGEUR_TEXTE = 6.1     # pouces

HYPERPLAN = {"color": ENCRE, "ls": "-", "lw": 1.5}
MARGE = {"color": GRIS, "ls": (0, (5, 2.5)), "lw": 1}

LIBERTINUS = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/libertinus-fonts")


def appliquer_charte():
    """Police du mémoire si TeX Live est installé à son emplacement habituel, DejaVu Serif sinon."""
    police = "DejaVu Serif"
    for style in ("Regular", "Italic", "Bold"):
        fichier = LIBERTINUS / f"LibertinusSerif-{style}.otf"
        if fichier.exists():
            font_manager.fontManager.addfont(fichier)
            police = "Libertinus Serif"
    matplotlib.rcParams.update({
        "font.family": [police, "STIXGeneral"], "font.size": 10,
        "mathtext.fontset": "custom", "mathtext.rm": police, "mathtext.it": f"{police}:italic",
        "mathtext.bf": f"{police}:bold", "mathtext.cal": police, "mathtext.fallback": "stix",
        "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "text.color": ENCRE, "axes.labelcolor": ENCRE, "axes.edgecolor": GRIS, "xtick.color": GRIS,
        "ytick.color": GRIS, "xtick.labelcolor": ENCRE, "ytick.labelcolor": ENCRE,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "axes.unicode_minus": False,
        "grid.color": GRILLE, "grid.linewidth": 0.5, "lines.linewidth": 1.4, "legend.frameon": False,
        "figure.facecolor": "white", "pdf.fonttype": 3, "savefig.pad_inches": 0.02})


def enregistrer(figure, nom, rogner=True):
    """PDF sans date de création : deux exécutions donnent le même fichier."""
    figure.savefig(FIGURES / f"{nom}.pdf", bbox_inches="tight" if rogner else None, metadata={"CreationDate": None})


def virgule(texte):
    return str(texte).replace(".", ",").replace("-", "−")


def axes_a_virgule(ax, axes="xy"):
    for nom in axes:
        getattr(ax, f"{nom}axis").set_major_formatter(lambda valeur, _: virgule(f"{valeur:g}"))


def nuage(ax, X, y, taille, noms=("$y_i=+1$", "$y_i=-1$")):
    """Classe +1 : disques bleus ; classe -1 : carrés orange."""
    for classe, couleur, marque, nom in ((1, BLEU, "o", noms[0]), (-1, ORANGE, "s", noms[1])):
        ax.scatter(*X[y == classe].T, c=couleur, marker=marque, s=taille, edgecolor="white", linewidth=0.4, label=nom,
                   zorder=3)


def entourer(ax, points, nom, taille):
    ax.scatter(*points.T, s=taille, facecolors="none", edgecolors=ENCRE, linewidths=0.8, label=nom, zorder=4)
