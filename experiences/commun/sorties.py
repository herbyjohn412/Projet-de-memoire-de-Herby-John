"""Emplacement des sorties, format des nombres, écriture des tableaux et des macros LaTeX."""
import re
from pathlib import Path

import numpy as np

EXPERIENCES = Path(__file__).resolve().parent.parent
DONNEES = EXPERIENCES / "donnees"
RESULTATS = EXPERIENCES / "resultats"                   # valeurs numériques, en CSV
FIGURES = EXPERIENCES / "figures"
TABLEAUX = EXPERIENCES / "tableaux"                     # tableaux et macros LaTeX lus par le mémoire


def nombre(x, decimales=2):
    """96.7033 -> 96{,}70"""
    texte = f"{x:.{decimales}f}"
    if float(texte) == 0:
        texte = texte.replace("-", "")
    return texte.replace(".", "{,}").replace("-", "{-}")


def parametre(x):
    """Écriture la plus courte : 0.01 -> 0{,}01 ; 10.0 -> 10"""
    return f"{x:g}".replace(".", "{,}")


def pourcent(x, decimales=2):
    return nombre(100 * x, decimales)


def signe(x, decimales=2):
    return ("+" if x > 0 else "") + nombre(x, decimales)


def scientifique(x):
    """Notation scientifique à deux chiffres significatifs."""
    if x == 0:
        return "0"
    mantisse, exposant = f"{x:.1e}".split("e")
    return mantisse.replace(".", "{,}").replace("-", "{-}") + rf"\times10^{{{int(exposant)}}}"


def scientifique_par_exces(x):
    """Même format, arrondi vers le haut : pour écrire un majorant."""
    if x == 0:
        return "0"
    exposant = int(np.floor(np.log10(x)))
    mantisse = np.ceil(x / 10.0 ** exposant * 10) / 10
    if mantisse >= 10:
        mantisse, exposant = mantisse / 10, exposant + 1
    return nombre(mantisse, 1) + rf"\times10^{{{exposant}}}"


# Signe, partie entière, décimales, puis éventuellement ± écart-type
NOMBRE = re.compile(r"\$(\{-\}|\+)?(\d+)(?:\{,\}(\d+))?(?:\\pm(\d+)(\{,\}\d+))?\$")


def fantome(texte):
    """Espace de la largeur du texte."""
    return rf"\phantom{{{texte}}}" if texte else ""


def aligner_colonne(cellules):
    """Complète les nombres d'une colonne par des espaces, pour aligner les virgules."""
    lus = [NOMBRE.fullmatch(cellule) for cellule in cellules]
    trouves = [lu for lu in lus if lu]
    if len(trouves) < 2:
        return cellules
    a_un_signe = any(lu[1] for lu in trouves)
    entiers = max(len(lu[2]) for lu in trouves)
    decimales = max(len(lu[3] or "") for lu in trouves)
    entiers_ecart = max(len(lu[4] or "") for lu in trouves)

    alignees = []
    for cellule, lu in zip(cellules, lus):
        if lu:
            texte = fantome("+") if a_un_signe and not lu[1] else ""
            texte += fantome("0" * (entiers - len(lu[2])))
            texte += (lu[1] or "") + lu[2] + ("{,}" + lu[3] if lu[3] else "")
            manquantes = "0" * (decimales - len(lu[3] or ""))
            texte += fantome(manquantes if lu[3] or not manquantes else "{,}" + manquantes)
            if lu[4]:
                texte += r"\pm" + fantome("0" * (entiers_ecart - len(lu[4]))) + lu[4] + lu[5]
            cellule = f"${texte}$"
        alignees.append(cellule)
    return alignees


def ecrire_tableau(nom, colonnes, entete, lignes):
    """lignes : listes de cellules, ou commande LaTeX (filet, espace) donnée comme chaîne."""
    rangees = [i for i, ligne in enumerate(lignes) if not isinstance(ligne, str)]
    alignees = zip(*[aligner_colonne(colonne) for colonne in zip(*[lignes[i] for i in rangees])])
    corps = list(lignes)
    for i, cellules in zip(rangees, alignees):
        corps[i] = " & ".join(cellules) + r" \\"
    texte = [rf"\begin{{tabular}}{{@{{}}{colonnes}@{{}}}}", r"\toprule", entete + r" \\", r"\midrule", *corps,
             r"\bottomrule", r"\end{tabular}"]
    (TABLEAUX / f"{nom}.tex").write_text("\n".join(texte) + "\n", encoding="utf-8")


def ecrire_macros(nom, macros):
    """Une commande LaTeX par valeur citée dans le texte."""
    lignes = [rf"\newcommand{{\{commande}}}{{{valeur}}}" for commande, valeur in macros.items()]
    (TABLEAUX / f"macros_{nom}.tex").write_text("\n".join(lignes) + "\n", encoding="utf-8")
