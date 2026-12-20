"""
STEEPEST DESCENT per A x = b, con A simmetrica definita positiva.

Script dedicato soltanto alla discesa ripida. Riferimento: PDF, capitolo 11,
pp. 119-126, in particolare il Listing 11.1 a p. 124.

Idea del metodo:
  1. F(x) = 1/2 x^T A x - b^T x e grad F(x) = A x - b;
  2. r = b - A x = -grad F(x) e' la direzione di massima discesa;
  3. alpha = (r^T r)/(r^T A r) minimizza F lungo r;
  4. x_new = x + alpha r e r_new = r - alpha A r.

Proprieta' controllate dal programma:
  - F deve decrescere a ogni iterazione;
  - residui consecutivi sono ortogonali: r_k^T r_(k+1) = 0;
  - l'errore in norma A rispetta il limite legato a cond(A).

Convenzione: r = b-Ax serve all'algoritmo, mentre il criterio di arresto usa
il residuo vero A x-b. La soluzione diretta e' soltanto un riferimento per
misurare l'errore, non partecipa alle iterazioni.

Esempio:
  python steepest_descent.py --N 16 --tol 1e-9
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np


def steepest_descent(matvec, b, x0=None, tol=1e-9, max_iter=50000,
                     riferimento=None):
    """Applica la discesa ripida e restituisce soluzione e diagnostica."""
    b = np.asarray(b, dtype=float)
    x = (np.zeros_like(b) if x0 is None
         else np.array(x0, dtype=float, copy=True))
    r = b - matvec(x)
    scala = max(1.0, float(np.linalg.norm(b, 2)))
    norma_iniziale_r = float(np.linalg.norm(r, 2))

    storia = {nome: [] for nome in (
        "residuo_vero", "residuo_ricorsivo", "F",
        "errore_inf", "errore_A", "gap_F")}
    alphas = []
    ortogonalita_consecutiva = []
    max_ortogonalita = 0.0

    def registra(x_corrente, r_corrente):
        """Misure diagnostiche, separate dall'avanzamento dell'algoritmo."""
        Ax = matvec(x_corrente)
        residuo_vero = Ax - b
        F = 0.5 * float(x_corrente @ Ax) - float(b @ x_corrente)
        storia["residuo_vero"].append(float(np.linalg.norm(residuo_vero, 2)))
        storia["residuo_ricorsivo"].append(float(np.linalg.norm(r_corrente, 2)))
        storia["F"].append(F)

        if riferimento is not None:
            errore = riferimento - x_corrente
            A_errore = matvec(errore)
            norma_A2 = float(errore @ A_errore)
            storia["errore_inf"].append(float(np.max(np.abs(errore))))
            storia["errore_A"].append(float(np.sqrt(max(0.0, norma_A2))))
            storia["gap_F"].append(0.5 * max(0.0, norma_A2))

        return storia["residuo_vero"][-1]

    residuo = registra(x, r)
    convergente = residuo <= tol * scala
    iterazioni = 0

    for k in range(1, max_iter + 1):
        if convergente:
            break

        r_old = r
        Ar = matvec(r_old)
        denominatore = float(r_old @ Ar)
        if denominatore <= 0.0 or not np.isfinite(denominatore):
            raise np.linalg.LinAlgError(
                "r^T A r non positivo: A non sembra definita positiva.")

        # Passo di minimo esatto lungo la direzione di massima discesa.
        alpha = float(r_old @ r_old) / denominatore
        x = x + alpha * r_old
        r = r_old - alpha * Ar
        alphas.append(alpha)

        # Controllo della proprieta' r_old^T r_new = 0. Vicino al roundoff
        # evitiamo di normalizzare rispetto a vettori numericamente nulli.
        norma_old = float(np.linalg.norm(r_old, 2))
        norma_new = float(np.linalg.norm(r, 2))
        soglia = 1e-12 * max(1.0, norma_iniziale_r)
        if min(norma_old, norma_new) > soglia:
            ortho = abs(float(r_old @ r)) / (norma_old * norma_new)
            max_ortogonalita = max(max_ortogonalita, ortho)
            ortogonalita_consecutiva.append(ortho)
        else:
            ortogonalita_consecutiva.append(np.nan)

        residuo = registra(x, r)
        iterazioni = k
        convergente = residuo <= tol * scala

    for nome, valori in storia.items():
        storia[nome] = np.asarray(valori)

    return {
        "x": x,
        "iterazioni": iterazioni,
        "convergente": convergente,
        "storia": storia,
        "alpha": np.asarray(alphas),
        "ortogonalita": np.asarray(ortogonalita_consecutiva),
        "max_ortogonalita": max_ortogonalita,
    }


# ---------------------------------------------------------------------------
# Banco di prova: diffusione 2D matrix-free con condizioni di Dirichlet.
# ---------------------------------------------------------------------------

def operatore_diffusione(N, D, Sigma_a):
    """Restituisce matvec(v) = A*v senza costruire A e il passo h."""
    h = 1.0 / (N + 1)
    c = D / h**2

    def matvec(v):
        u = np.asarray(v, dtype=float).reshape(N, N)
        U = np.pad(u, 1, mode="constant")
        Au = ((4.0 * c + Sigma_a) * u
              - c * (U[1:-1, :-2] + U[1:-1, 2:])
              - c * (U[:-2, 1:-1] + U[2:, 1:-1]))
        return Au.reshape(-1)

    return matvec, h


def matrice_densa(N, D, Sigma_a, h):
    """Matrice densa solo per soluzione di riferimento e controllo stencil."""
    c = D / h**2
    T = (np.diag(2.0 * c * np.ones(N))
         + np.diag(-c * np.ones(N - 1), 1)
         + np.diag(-c * np.ones(N - 1), -1))
    return (np.kron(np.eye(N), T) + np.kron(T, np.eye(N))
            + Sigma_a * np.eye(N * N))


def sorgente_generica(N, h):
    """Sorgente liscia che eccita molti autovettori, non un solo modo."""
    coordinata = np.arange(1, N + 1) * h
    X, Y = np.meshgrid(coordinata, coordinata)
    f = (1.0 + X * Y
         + np.exp(-((X - 0.3)**2 + (Y - 0.65)**2) / 0.02)
         + 0.1 * np.cos(5.0 * X - 3.0 * Y))
    return f.reshape(-1)


def condizionamento_analitico(N, D, Sigma_a, h):
    c = D / h**2
    theta = np.pi / (2.0 * (N + 1))
    lambda_min = 8.0 * c * np.sin(theta)**2 + Sigma_a
    lambda_max = 8.0 * c * np.cos(theta)**2 + Sigma_a
    return float(lambda_min), float(lambda_max), float(lambda_max / lambda_min)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=16)
    parser.add_argument("--D", type=float, default=1.0)
    parser.add_argument("--Sigma-a", type=float, default=0.5)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--max-iter", type=int, default=50000)
    args = parser.parse_args()

    if args.N < 1 or args.D <= 0.0 or args.Sigma_a < 0.0:
        raise ValueError("Servono N >= 1, D > 0 e Sigma_a >= 0.")

    N = args.N
    matvec, h = operatore_diffusione(N, args.D, args.Sigma_a)
    b = sorgente_generica(N, h)
    A = matrice_densa(N, args.D, args.Sigma_a, h)

    v_test = np.linspace(-1.0, 1.0, N * N)
    errore_stencil = float(np.max(np.abs(matvec(v_test) - A @ v_test)))
    if errore_stencil > 1e-10:
        raise RuntimeError("Lo stencil matrix-free non coincide con A.")

    riferimento = np.linalg.solve(A, b)
    lambda_min, lambda_max, kond = condizionamento_analitico(
        N, args.D, args.Sigma_a, h)

    risultato = steepest_descent(
        matvec, b, tol=args.tol, max_iter=args.max_iter,
        riferimento=riferimento)
    storia = risultato["storia"]

    print("STEEPEST DESCENT")
    print(f"Griglia: {N} x {N}; lambda min/max: {lambda_min:.6g}, "
          f"{lambda_max:.6g}; cond(A): {kond:.6f}")
    print(f"Controllo stencil: {errore_stencil:.3e}")
    print(f"Convergente: {risultato['convergente']}")
    print(f"Iterazioni: {risultato['iterazioni']}")
    print(f"Residuo vero finale: {storia['residuo_vero'][-1]:.3e}")
    print(f"Errore infinito finale: {storia['errore_inf'][-1]:.3e}")
    print(f"Errore in norma A finale: {storia['errore_A'][-1]:.3e}")
    print(f"Gap funzionale finale: {storia['gap_F'][-1]:.3e}")
    print(f"Max ortogonalita' residui consecutivi: "
          f"{risultato['max_ortogonalita']:.3e}")
    incrementi_F = np.diff(storia["F"])
    max_incremento = float(np.max(incrementi_F)) if incrementi_F.size else 0.0
    print(f"Massimo incremento di F: {max_incremento:.3e}")
    print(f"Alpha min/max: {np.min(risultato['alpha']):.6e}, "
          f"{np.max(risultato['alpha']):.6e}")

    fig, assi = plt.subplots(2, 2, figsize=(11, 8))
    k = np.arange(len(storia["residuo_vero"]))

    assi[0, 0].semilogy(k, storia["residuo_vero"], label="residuo vero")
    assi[0, 0].semilogy(k, storia["residuo_ricorsivo"], "--",
                        label="residuo ricorsivo")
    assi[0, 0].set_title("Residuo $\\|Ax-b\\|_2$")

    assi[0, 1].semilogy(k, storia["errore_A"], label="errore misurato")
    fattore = (kond - 1.0) / (kond + 1.0)
    limite = storia["errore_A"][0] * fattore**k
    assi[0, 1].semilogy(k, limite, "k--", label="limite teorico")
    assi[0, 1].set_title("Errore in norma $A$")

    assi[1, 0].semilogy(k, np.maximum(storia["gap_F"], 1e-300))
    assi[1, 0].set_title("Decrescita del funzionale $F(x)-F(x^*)$")

    k_ortho = np.arange(1, len(risultato["ortogonalita"]) + 1)
    ortho = np.asarray(risultato["ortogonalita"])
    validi = np.isfinite(ortho) & (ortho > 0.0)
    assi[1, 1].semilogy(k_ortho[validi], ortho[validi])
    assi[1, 1].set_title("$|r_k^T r_{k+1}|$ normalizzato")

    for ax in assi.flat:
        ax.set_xlabel("iterazione k")
        ax.grid(True, which="both")
    for ax in (assi[0, 0], assi[0, 1]):
        ax.legend()
    fig.tight_layout()
    fig.savefig("steepest_descent_convergenza.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()