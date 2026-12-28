"""SVM résolus par SLSQP : primal linéaire (algorithmes 1 et 2) et dual à noyau (algorithme 3)."""
import numpy as np
from scipy.optimize import linprog, minimize

TOL_KKT = 1e-4


def noyau_lineaire(X, Z):
    return X @ Z.T


def noyau_polynomial(d, r, gamma=1.0):
    return lambda X, Z: (gamma * X @ Z.T + r) ** d


def est_separable(X, y):
    """Cherche (w, b) tel que y_i (w.x_i + b) >= 1 pour tout i, par un programme linéaire d'objectif nul."""
    p = X.shape[1]
    A = -y[:, None] * np.column_stack([X, np.ones(len(y))])
    resultat = linprog(np.zeros(p + 1), A_ub=A, b_ub=-np.ones(len(y)), bounds=[(None, None)] * (p + 1))
    if resultat.status not in (0, 2):       # 0 : optimum trouvé ; 2 : contraintes incompatibles
        raise RuntimeError(resultat.message)
    return resultat.status == 0


def ecart_relatif(primal, dual):
    """Écart relatif de dualité ; au-delà de TOL_KKT, le calcul est interrompu."""
    ecart = abs(primal - dual) / max(1.0, abs(primal), abs(dual))
    if ecart > TOL_KKT:
        raise RuntimeError(f"Écart relatif de dualité trop grand : {ecart:.1e}.")
    return ecart


def calculer_biais(alpha, y, f, C, eps, tol=1e-4):
    """Biais à partir des multiplicateurs et des valeurs f(x_i) sans biais (proposition 2.2.3).

    Les tests alpha_i = 0 et alpha_i = C sont faits à eps près. C = None : marge dure.
    Renvoie (b, borne inférieure, borne supérieure) de l'intervalle des biais optimaux.
    """
    if C is not None and 2 * eps >= C:
        raise ValueError(f"Seuil eps = {eps:.1e} trop grand devant C = {C:.1e}.")
    positif = alpha > eps
    sous_C = np.ones(len(y), dtype=bool) if C is None else alpha < C - eps
    I_inf = ((y > 0) & sous_C) | ((y < 0) & positif)
    I_sup = ((y < 0) & sous_C) | ((y > 0) & positif)
    if not I_inf.any() or not I_sup.any():
        raise RuntimeError("Intervalle du biais non borné : une seule classe, ou solution duale invalide.")
    u = y - f
    b_inf, b_sup = u[I_inf].max(), u[I_sup].min()
    if b_inf - b_sup > tol * max(1.0, abs(b_inf), abs(b_sup)):
        raise RuntimeError(f"Bornes du biais incohérentes : [{b_inf:.3g} ; {b_sup:.3g}].")
    libres = positif & sous_C
    b = u[libres].mean() if libres.any() else (b_inf + b_sup) / 2
    return b, b_inf, b_sup


class SVMPrimal:
    """SVM linéaire, variables z = (w, b) en marge dure (C = None) ou z = (w, b, xi) en marge souple.

    En marge souple, l'objectif est divisé par C n : même minimiseur, problème mieux conditionné.
    """
    FTOL = 1e-12
    ITERATIONS_MAX = 1000
    LANCEMENTS_MAX = 10
    TOL_ADMISSIBILITE = 1e-6
    EPS = 1e-4

    def __init__(self, C=None):
        self.C = C

    def fit(self, X, y):
        n, p = X.shape
        souple = self.C is not None
        echelle = self.C * n if souple else 1.0

        # Contraintes de marge écrites A z >= 1
        A = np.column_stack([y[:, None] * X, y])
        bornes = [(None, None)] * (p + 1)
        if souple:
            A = np.column_stack([A, np.eye(n)])
            bornes += [(0.0, None)] * n

        def objectif(z):
            penalite = self.C * z[p + 1:].sum() if souple else 0.0
            return (0.5 * z[:p] @ z[:p] + penalite) / echelle

        def gradient(z):
            g = np.zeros_like(z)
            g[:p] = z[:p]
            if souple:
                g[p + 1:] = self.C
            return g / echelle

        marge = {"type": "ineq", "fun": lambda z: A @ z - 1.0, "jac": lambda z: A}
        z = np.zeros(A.shape[1])
        self.iterations = 0
        for lancement in range(1, self.LANCEMENTS_MAX + 1):
            resultat = minimize(objectif, z, jac=gradient, method="SLSQP", bounds=bornes, constraints=marge,
                                options={"ftol": self.FTOL, "maxiter": self.ITERATIONS_MAX})
            z = resultat.x
            self.iterations += resultat.nit
            if resultat.success:
                break
        else:
            raise RuntimeError(f"SLSQP n'a pas convergé : {resultat.message}")

        self.lancements = lancement
        self.w, self.b, self.xi = z[:p], z[p], z[p + 1:]
        self.violation = max(0.0, -(A @ z - 1.0).min(), -self.xi.min() if souple else 0.0)
        if self.violation > self.TOL_ADMISSIBILITE:
            raise RuntimeError(f"Point primal non admissible (violation {self.violation:.1e}).")
        self.primal = objectif(z) * echelle
        # SLSQP renvoie les multiplicateurs des contraintes explicites, pour l'objectif divisé par l'échelle
        self.multiplicateurs = resultat.multipliers * echelle
        self.norme = np.linalg.norm(self.w)
        self.m = y * self.decision_function(X)
        self.actives = self.m <= 1 + self.EPS
        return self

    def largeur_bande(self):
        if self.norme <= self.EPS:
            raise ValueError("Solution dégénérée : w* = 0, la largeur de bande n'est pas définie.")
        return 2 / self.norme

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return np.where(self.decision_function(X) > 0, 1.0, -1.0)


class SVMDual:
    """SVM à noyau, variable alpha. C = None : marge dure."""
    FTOL = 1e-10
    ITERATIONS_MAX = 1000
    EPS_RELATIF = 1e-5

    def __init__(self, noyau=noyau_lineaire, C=None):
        self.noyau, self.C = noyau, C

    def fit(self, X, y):
        n = len(y)
        K = self.noyau(X, X)
        self._verifier_gram(K)
        Q = np.outer(y, y) * K
        resultat = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(n), jac=lambda a: Q @ a - 1.0,
                            method="SLSQP", bounds=[(0.0, self.C)] * n,
                            constraints={"type": "eq", "fun": lambda a: a @ y, "jac": lambda a: y},
                            options={"ftol": self.FTOL, "maxiter": self.ITERATIONS_MAX})
        if not resultat.success:
            raise RuntimeError(f"SLSQP n'a pas convergé : {resultat.message}")

        self.X, self.y = X, y
        self.iterations = resultat.nit
        self.alpha = np.clip(resultat.x, 0.0, self.C)
        self.eps = self.EPS_RELATIF * self.alpha.max()
        self.supports = self.alpha > self.eps
        self.libres = self.supports if self.C is None else self.supports & (self.alpha < self.C - self.eps)

        f = K @ (self.alpha * y)
        self.b, self.b_inf, self.b_sup = calculer_biais(self.alpha, y, f, self.C, self.eps)
        self.norme = np.sqrt(max(0.0, (self.alpha * y) @ f))
        self.m = y * (f + self.b)
        self._verifier_kkt()
        return self

    def _verifier_gram(self, K):
        if not np.allclose(K, K.T):
            raise ValueError("Matrice de Gram non symétrique.")
        self.vp_min = np.linalg.eigvalsh(K).min()
        if self.vp_min < -1e-8 * np.abs(K).max():
            raise ValueError("Matrice de Gram non semi-définie positive.")

    def _verifier_kkt(self):
        """Résidus des conditions KKT ; la complémentarité est rapportée à max(1, |J_P|, |J_D|)."""
        a, m = self.alpha, self.m
        xi = np.maximum(0.0, 1.0 - m)
        self.dual = a.sum() - 0.5 * self.norme ** 2
        if self.C is None:
            self.primal = 0.5 * self.norme ** 2
            admissibilite = xi.max()
            complementarite = np.max(a * np.abs(m - 1.0))
        else:
            self.primal = 0.5 * self.norme ** 2 + self.C * xi.sum()
            admissibilite = 0.0             # xi est défini comme la plus petite valeur admissible
            complementarite = max(np.max(a * np.abs(m - 1.0 + xi)), np.max((self.C - a) * xi))
        self.egalite = abs(a @ self.y)
        self.complementarite = complementarite / max(1.0, abs(self.primal), abs(self.dual))
        residus = (admissibilite, self.egalite, self.complementarite)
        if max(residus) > TOL_KKT:
            raise RuntimeError(f"Conditions KKT non satisfaites : {residus}")
        ecart_relatif(self.primal, self.dual)

    def largeur_bande(self):
        return 2 / self.norme

    def decision_function(self, X):
        s = self.supports
        return self.noyau(X, self.X[s]) @ (self.alpha[s] * self.y[s]) + self.b

    def predict(self, X):
        return np.where(self.decision_function(X) > 0, 1.0, -1.0)
