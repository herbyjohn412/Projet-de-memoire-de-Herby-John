# Optimisation des machines à vecteurs de support (SVM)

Programmes du mémoire de licence en mathématiques de Herby-John Jean Louis
(École Normale Supérieure, Université d'État d'Haïti).

## Organisation

Un programme ou notebook par groupe d'expériences, dans l'ordre des chapitres, dans `experiences/` :

- `commun/` : données et prétraitement (`donnees.py`), solveurs SLSQP (`solveurs.py`), calculs rationnels exacts
  (`exact.py`), mesures et validation croisée (`evaluation.py`), charte des figures (`graphiques.py`),
  écriture des tableaux (`sorties.py`)
- `donnees/` : graphique et relevé des points de la figure 2.4
- `resultats/` : valeurs numériques, en CSV
- `figures/` et `tableaux/` : figures en PDF, tableaux et valeurs en LaTeX

## Données

- DS1, DS2 et DS3 sont simulés (graine 42).
- Breast Cancer Wisconsin (Diagnostic), dépôt UCI : 569 observations, 30 variables. La copie fournie par
  `sklearn.datasets.load_breast_cancer` est utilisée ; aucun téléchargement n'est nécessaire.

## Reproduction

Python 3.13. Les versions des bibliothèques sont fixées dans `requirements.txt`.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd experiences
python chapitre2_figures.py
python chapitre3_figures.py
jupyter nbconvert --to notebook --execute --inplace chapitre4_simulations.ipynb
python chapitre4_unicite.py
python chapitre4_stabilite.py
python chapitre5_exploration.py
jupyter nbconvert --to notebook --execute --inplace chapitre5_wdbc.ipynb
python chapitre5_validation_imbriquee.py
python chapitre5_comparaison.py
python chapitre5_separabilite.py
python chapitre5_bootstrap.py
python chapitre5_cout_asymetrique.py
```

`chapitre5_comparaison.py` lit les résultats de `chapitre5_wdbc.ipynb` et de `chapitre5_validation_imbriquee.py` ;
les autres programmes sont indépendants. L'ensemble prend quelques minutes. Les figures utilisent la police du mémoire
(Libertinus) si TeX Live est installé dans `/usr/share/texlive`, et DejaVu Serif sinon.

Dans Google Colab, ouvrir l'un des deux notebooks et l'exécuter de haut en bas : la première cellule récupère le dépôt et
installe les dépendances.

## Correspondance avec le mémoire

| Programme | Résultats |
|---|---|
| `chapitre2_figures.py` | figures 2.1 à 2.5 |
| `chapitre3_figures.py` | figures 3.1 et 3.2 |
| `chapitre4_simulations.ipynb` | tableaux 4.3 à 4.8, figures 4.1 à 4.3 |
| `chapitre4_unicite.py` | proposition 4.4.1 |
| `chapitre4_stabilite.py` | tableau 4.9 |
| `chapitre5_exploration.py` | figures 5.1 à 5.4 |
| `chapitre5_wdbc.ipynb` | tableaux 5.1, 5.2, 5.5 et A.1 à A.6, figures 5.5 à 5.8, intervalles de Wilson |
| `chapitre5_validation_imbriquee.py` | données des tableaux 5.3, 5.4, A.7 et A.8 |
| `chapitre5_comparaison.py` | tableaux 5.3, 5.4, A.7 et A.8 |
| `chapitre5_separabilite.py` | section 5.7.2 |
| `chapitre5_bootstrap.py` | section 5.7.3 |
| `chapitre5_cout_asymetrique.py` | tableau 5.7 et section 5.8 |
