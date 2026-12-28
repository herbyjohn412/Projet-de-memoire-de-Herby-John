"""Comparaison des méthodes avec le SVM linéaire (tableaux 5.3, 5.4, A.7 et A.8).

Entrées : resultats/validation_imbriquee.csv et resultats/mesures_test.csv.

Les 25 plis externes ne sont pas indépendants, car leurs ensembles d'apprentissage se recouvrent. Dans la correction de
Nadeau et Bengio, la variance de la différence moyenne est (1/25 + 1/4) S², où 1/4 est le rapport des effectifs
test/apprentissage, et la statistique est comparée à une loi de Student à 24 degrés de liberté.
"""
import numpy as np
import pandas as pd
from scipy.stats import t

from commun.sorties import RESULTATS, ecrire_macros, ecrire_tableau, nombre, signe

NOMS = {"lineaire": "SVM linéaire", "gaussien": "SVM gaussien", "polynomial": "SVM polynomial",
        "logit": "Régression logistique", "knn": "$k$ plus proches voisins"}

plis = pd.read_csv(RESULTATS / "validation_imbriquee.csv")
test = pd.read_csv(RESULTATS / "mesures_test.csv", index_col="modele")
repetitions = plis.groupby(["repetition", "modele"])


def intervalles_corriges(mesure):
    """Différence moyenne avec le SVM linéaire, en points, et intervalle à 95 %."""
    valeurs = 100 * plis.pivot(index=["repetition", "pli"], columns="modele", values=mesure)
    differences = valeurs.sub(valeurs["lineaire"], axis=0).drop(columns="lineaire")
    moyenne = differences.mean()
    erreur_type = np.sqrt((1 / 25 + 1 / 4) * differences.var(ddof=1))
    demi_largeur = t.ppf(0.975, 24) * erreur_type
    return pd.DataFrame({"difference": moyenne, "erreur_type": erreur_type, "ic_bas": moyenne - demi_largeur,
                         "ic_haut": moyenne + demi_largeur, "p": 2 * t.sf(np.abs(moyenne / erreur_type), 24)})


def differences_par_repetition(mesure):
    """Différences appariées des moyennes sur cinq plis ; une ligne par répétition."""
    moyennes = 100 * repetitions[mesure].mean().unstack()
    # L'arrondi élimine les erreurs flottantes, qui fausseraient le compte des égalités
    return moyennes.sub(moyennes["lineaire"], axis=0).drop(columns="lineaire").round(10)


def intervalle(ligne):
    return rf"[{nombre(ligne.ic_bas)}\,;\,{nombre(ligne.ic_haut)}]"


def comptes(d):
    return [f"${(d > 0).sum()}$", f"${(d < 0).sum()}$", f"${(d == 0).sum()}$"]


exactitude, rappel = intervalles_corriges("exactitude"), intervalles_corriges("rappel")
exactitude.to_csv(RESULTATS / "nadeau_bengio_exactitude.csv")
rappel.to_csv(RESULTATS / "nadeau_bengio_rappel.csv")
print(exactitude.round(4).to_string(), rappel.round(4).to_string(), sep="\n")

# Tableau 5.3 : moyenne et écart-type des cinq répétitions
par_repetition = 100 * repetitions[["exactitude", "rappel"]].mean()
moyennes = par_repetition.groupby("modele").mean()
ecarts_types = par_repetition.groupby("modele").std(ddof=0)
lignes = []
for cle, nom in NOMS.items():
    cellules = [rf"${nombre(moyennes.loc[cle, m])}\pm{nombre(ecarts_types.loc[cle, m])}$" for m in ("exactitude", "rappel")]
    if cle == "lineaire":
        cellules += ["référence", ""]
    else:
        cellules += [f"${signe(exactitude.difference[cle])}$", f"${intervalle(exactitude.loc[cle])}$"]
    lignes.append([nom] + cellules)
ecrire_tableau("ch5_imbriquee_complet", "lcccc",
               r"Modèle & Exactitude (\%) & Rappel malin (\%) & Différence & Intervalle à $95\,\%$", lignes)

ecrire_tableau("ch5_nadeau_bengio_rappel", "lcc", r"Modèle & Différence & Intervalle à $95\,\%$",
               [[NOMS[cle], f"${signe(rappel.difference[cle])}$", f"${intervalle(rappel.loc[cle])}$"]
                for cle in ("gaussien", "polynomial", "logit", "knn")])

# Tableaux A.7 et A.8. Les plis comptent 42 ou 43 tumeurs malignes : à nombre égal de faux négatifs, deux rappels
# moyens peuvent différer légèrement, d'où le compte séparé des faux négatifs.
faux_negatifs = repetitions.fn.sum().unstack()
diff_fn = faux_negatifs.sub(faux_negatifs["lineaire"], axis=0)
for mesure in ("exactitude", "rappel"):
    differences = differences_par_repetition(mesure)
    differences.to_csv(RESULTATS / f"differences_{mesure}.csv")
    print(mesure, differences.round(4).to_string(), sep="\n")
    lignes = []
    for cle in ("logit", "gaussien", "polynomial", "knn"):
        d = differences[cle]
        ligne = [NOMS[cle]] + [f"${signe(v)}$" for v in (d.mean(), d.min(), d.max())] + comptes(d)
        lignes.append(ligne + comptes(-diff_fn[cle]) if mesure == "rappel" else ligne)
    if mesure == "exactitude":
        ecrire_tableau("ch5_appariement", "lcccccc",
                       r"& \multicolumn{3}{c}{Différence (points)} & \multicolumn{3}{c}{Nombre de répétitions} \\ "
                       r"\cmidrule(lr){2-4}\cmidrule(l){5-7} Modèle & Moyenne & Minimum & Maximum & "
                       r"favorables & défavorables & égalités", lignes)
    else:
        ecrire_tableau("ch5_appariement_rappel", "lccccccccc",
                       r"& \multicolumn{3}{c}{Différence de rappel} & \multicolumn{3}{c}{Rappel} & "
                       r"\multicolumn{3}{c}{Faux négatifs} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10} "
                       r"Modèle & Moy. & Min. & Max. & $+$ & $-$ & $=$ & moins & plus & autant", lignes)

# Rappel global (prédictions des cinq plis réunies) comparé à la moyenne des rappels des plis
rappel_global = 100 * (1 - faux_negatifs / 212)
ecart_global = (rappel_global - par_repetition.rappel.unstack()).abs().to_numpy().max()

# Écarts entre le test et la validation imbriquée, pour le SVM linéaire retenu
ecart_test = 100 * test.loc["lin", ["exactitude", "rappel"]] - moyennes.loc["lineaire"]
print(f"écarts test - validation imbriquée : {ecart_test.exactitude:.3f} et {ecart_test.rappel:.3f} point ; "
      f"rappel global - moyenne des plis : {ecart_global:.4f} point au plus")

ecrire_macros("comparaison", {"nbLogitIC": intervalle(exactitude.loc["logit"]), "ecartRappelGlobal": nombre(ecart_global),
                              "ecartTestEx": nombre(ecart_test.exactitude, 1), "ecartTestRa": nombre(ecart_test.rappel, 1)})
