"""Figures 3.1 et 3.2 : onze tailles fictives, en centimètres, et leur image par Phi(x) = (u, u²), u = (x - 150) / 10."""
import matplotlib.pyplot as plt
import numpy as np

from commun.graphiques import BLEU, GRIS, ORANGE, appliquer_charte, axes_a_virgule, enregistrer

GROUPES = [("autres âges", np.array([120, 125, 135, 138, 170, 172, 178]), ORANGE, "s"),
           ("12-16 ans", np.array([145, 150, 155, 160]), BLEU, "o")]

appliquer_charte()

figure, ax = plt.subplots(figsize=(5.6, 1.3))
ax.axhline(0, color=GRIS, lw=0.8)
for nom, tailles, couleur, marque in GROUPES:
    ax.scatter(tailles, np.zeros(len(tailles)), s=38, c=couleur, marker=marque, zorder=3, label=nom)
ax.set(xlim=(115, 183), ylim=(-1, 1), yticks=[], xlabel="Taille (cm)")
ax.spines["left"].set_visible(False)
ax.legend(ncol=2, loc="upper left")
enregistrer(figure, "ch3_tailles")

figure, ax = plt.subplots(figsize=(4.1, 2.9))
for nom, tailles, couleur, marque in GROUPES:
    u = (tailles - 150) / 10
    ax.scatter(u, u ** 2, s=38, c=couleur, marker=marque, zorder=3, label=nom)
ax.set(xlim=(-3.5, 3.5), ylim=(-0.5, 10), xlabel=r"$(x-150)/10$", ylabel=r"$((x-150)/10)^2$")
ax.grid(True)
axes_a_virgule(ax)
ax.legend(loc="upper center")
enregistrer(figure, "ch3_projection")
