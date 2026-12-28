"""Conditions KKT et écart de dualité calculés en arithmétique rationnelle exacte.

Un nombre flottant est un rationnel : les résultats sont exacts pour les données telles qu'elles sont stockées.
"""
from fractions import Fraction


def en_rationnels(vecteur):
    return [Fraction(float(v)) for v in vecteur]


def produit_scalaire(u, v):
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def colonnes_gram(X, indices, noyau=produit_scalaire):
    """{j : [K(x_j, x_i) pour tout i]} pour j dans indices ; X est une liste de vecteurs rationnels."""
    return {j: [noyau(X[j], x) for x in X] for j in indices}


def valeurs_f(alpha, y, K):
    """f(x_i) = somme_j alpha_j y_j K(x_j, x_i) pour tout i, et ||f||²."""
    supports = [j for j in range(len(y)) if alpha[j] != 0]
    f = [sum((alpha[j] * y[j] * K[j][i] for j in supports), Fraction(0)) for i in range(len(y))]
    return f, sum((alpha[j] * y[j] * f[j] for j in supports), Fraction(0))


def resoudre(A, d):
    """Élimination de Gauss. Renvoie la solution de A x = d et le déterminant de A."""
    n = len(d)
    M = [ligne + [second_membre] for ligne, second_membre in zip(A, d)]
    determinant = Fraction(1)
    for k in range(n):
        pivot = next((i for i in range(k, n) if M[i][k] != 0), None)
        if pivot is None:
            raise ArithmeticError("Système singulier.")
        if pivot != k:
            M[k], M[pivot] = M[pivot], M[k]
            determinant = -determinant
        determinant *= M[k][k]
        for i in range(k + 1, n):
            quotient = M[i][k] / M[k][k]
            M[i] = [u - quotient * v for u, v in zip(M[i], M[k])]
    x = [Fraction(0)] * n
    for k in reversed(range(n)):
        x[k] = (M[k][n] - produit_scalaire(M[k][k + 1:n], x[k + 1:])) / M[k][k]
    return x, determinant


def solution_kkt(K, y, libres, satures=(), C=None):
    """Solution exacte, connaissant les indices tels que 0 < alpha_i < C (libres) et alpha_i = C (saturés).

    Les inconnues alpha_i, i libre, et b vérifient y_i (f(x_i) + b) = 1 pour i libre et somme_i alpha_i y_i = 0.
    Toutes les conditions KKT sont ensuite contrôlées sans tolérance.
    Renvoie alpha, b, les marges m_i = y_i (f(x_i) + b) et le déterminant du système.
    """
    A = [[y[j] * K[j][i] for j in libres] + [Fraction(1)] for i in libres]
    A.append([Fraction(y[j]) for j in libres] + [Fraction(0)])
    d = [y[i] - sum((C * y[j] * K[j][i] for j in satures), Fraction(0)) for i in libres]
    d.append(-sum((C * y[j] for j in satures), Fraction(0)))
    solution, determinant = resoudre(A, d)

    alpha, b = [Fraction(0)] * len(y), solution[-1]
    for j, valeur in zip(libres, solution):
        alpha[j] = valeur
    for j in satures:
        alpha[j] = Fraction(C)
    f, _ = valeurs_f(alpha, y, K)
    m = [s * (v + b) for s, v in zip(y, f)]

    for a, marge in zip(alpha, m):
        sous_C = C is None or a < C
        if a < 0 or (C is not None and a > C) or (sous_C and marge < 1) or (a > 0 and marge > 1):
            raise ArithmeticError("Conditions KKT non satisfaites : l'ensemble actif proposé n'est pas optimal.")
    if produit_scalaire(alpha, y) != 0:
        raise ArithmeticError("Contrainte d'égalité non satisfaite.")
    return alpha, b, m, determinant


def certifier(X, y, dual, C=None, noyau=produit_scalaire, primal=None):
    """Encadrement W(alpha~) <= p* <= J_P par deux points exactement admissibles, puis valeur exacte de p*.

    dual : SVMDual ajusté ; primal : SVMPrimal ajusté, ou None si le point primal est reconstruit à partir du dual.
    """
    X, y = [en_rationnels(x) for x in X], [int(s) for s in y]
    C = None if C is None else Fraction(C)
    K = colonnes_gram(X, range(len(y)), noyau)

    # Point dual : on réduit les multiplicateurs de la classe dont la somme est la plus grande
    alpha = en_rationnels(dual.alpha)
    somme = {c: sum(a for a, s in zip(alpha, y) if s == c) for c in (1, -1)}
    residu = somme[1] - somme[-1]
    alpha = [a * min(somme.values()) / somme[s] for a, s in zip(alpha, y)]
    f, norme2 = valeurs_f(alpha, y, K)
    W = sum(alpha) - norme2 / 2

    # Point primal : (w, b) divisé par la plus petite marge en marge dure, xi_i = max(0, 1 - m_i) en marge souple
    b = Fraction(float(dual.b if primal is None else primal.b))
    if primal is not None:
        w = en_rationnels(primal.w)
        f, norme2 = [produit_scalaire(w, x) for x in X], produit_scalaire(w, w)
    m = [s * (v + b) for s, v in zip(y, f)]
    if C is None:
        if min(m) <= 0:
            raise ArithmeticError("Le point primal ne sépare pas les données.")
        J = norme2 / (2 * min(m) ** 2)
    else:
        J = norme2 / 2 + C * sum(max(Fraction(0), 1 - v) for v in m)

    # Majoration a priori du biais optimal (proposition 4.1.1)
    rayon = max(float(K[i][i]) for i in range(len(y))) ** 0.5
    borne_b = rayon * float(2 * J) ** 0.5 - 1 + (0 if C is None else float(J / C))

    libres = [i for i, est_libre in enumerate(dual.libres) if est_libre]
    satures = [i for i, est_support in enumerate(dual.supports) if est_support and not dual.libres[i]]
    alpha_exact, _, _, _ = solution_kkt(K, y, libres, satures, C)
    _, norme2 = valeurs_f(alpha_exact, y, K)
    optimum = sum(alpha_exact) - norme2 / 2
    if not W <= optimum <= J:
        raise ArithmeticError("L'optimum exact n'est pas dans l'encadrement.")

    return {"residu_y_alpha": float(residu), "violation_primale": float(1 - min(m)) if C is None else None,
            "J": float(J), "W": float(W), "G": float(J - W), "erreur_f": float(2 * (J - W)) ** 0.5,
            "optimum": float(optimum), "erreur_primale": float(J - optimum), "erreur_duale": float(optimum - W),
            "borne_b": borne_b}
